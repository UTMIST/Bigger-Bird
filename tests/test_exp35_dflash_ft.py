"""Exp 35 unit tests (CPU): shapes, DFlash reference loss & gradient parity, data/eval disjointness,
checkpoint round-trip, resumable training, and end-to-end smoke + offline eval CLI."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from experiments.exp_33_long_drafter.dflash_sim import DFLASH_ENTER, DFlashDrafter
from experiments.exp_35_dflash_ft import disjoint, eval_dflash, gen_dflash_data, train_dflash
from experiments.exp_35_dflash_ft.dflash_loss import (
    create_dflash_attention_mask,
    dflash_loss,
    forward_blocks,
    position_weights,
    reference_dflash_loss,
    sample_anchors,
    save_dflash_checkpoint,
)

V, H, B = 64, 64, 5


def _tiny_cfg(n_ctx: int = 5) -> dict:
    return {
        "hidden_size": H,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "block_size": B,
        "dflash_config": {"mask_token_id": 5, "target_layer_ids": [1, 8, 15, 22, 29][:n_ctx]},
        "vocab_size": V,
        "layer_types": ["full_attention"] * 2,
        "num_target_layers": 32,
        "max_position_embeddings": 4096,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "hidden_act": "silu",
        "sliding_window": None,
    }


def _make_model(seed: int = 0, n_ctx: int = 5):
    torch.manual_seed(seed)
    emb = nn.Embedding(V, H)
    lm = nn.Linear(H, V, bias=False)
    for p in list(emb.parameters()) + list(lm.parameters()):
        p.requires_grad_(False)
    m = DFlashDrafter(_tiny_cfg(n_ctx), emb, lm).float()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.15)
            else:
                p.uniform_(0.8, 1.2)
    return m, emb, lm


def _make_target_dir(tmp_path: Path, emb: nn.Embedding, lm: nn.Linear) -> Path:
    tgt = tmp_path / "target"
    tgt.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "model.embed_tokens.weight": emb.weight.detach().cpu().float(),
            "lm_head.weight": lm.weight.detach().cpu().float(),
        },
        str(tgt / "m.safetensors"),
    )
    (tgt / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "m.safetensors",
                    "lm_head.weight": "m.safetensors",
                }
            }
        )
    )
    return tgt


def _make_periodic_traj(
    idx: int,
    *,
    n_prompt: int = 24,
    n_gen: int = 36,
    source: str = "pg19",
    L: int = 131072,
    n_layers: int = 5,
    split: str = "train",
) -> dict:
    g = torch.Generator().manual_seed(100 + idx)
    # Deterministic periodic sequence avoiding mask_token_id=5 so a tiny drafter can learn it in a few steps.
    cycle = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], dtype=torch.long)
    ph = idx % len(cycle)
    seq = cycle.roll(-ph).repeat((n_prompt + n_gen + 2) // len(cycle) + 2)[: n_prompt + n_gen + 1]
    fed, pred = seq[:-1].clone(), seq[1:].clone()
    S = len(fed)
    # Informative taps correlated with the current token so the drafter can learn quickly.
    taps = torch.randn(S, n_layers, H, generator=g) * 0.2
    for row in range(S):
        taps[row, :, int(fed[row]) % H] += 1.5
    tap_layers = list(DFLASH_ENTER) if n_layers == 5 else [2, 16, 29, 9, 23, 30]
    return {
        "fed": fed.int(),
        "pred": pred.int(),
        "taps": taps.bfloat16(),
        "tap_layers": tap_layers,
        "segs": [(n_prompt, n_prompt + n_gen - 1)],
        "pos0": 1000,
        "prompt_ids": seq[:n_prompt].int(),
        "meta": {"source": source, "L": L, "names": [f"{source}:{split}:{idx}"]},
    }


def test_shapes_and_attention_mask():
    w = position_weights(B, gamma=7.0)
    assert w.shape == (B - 1,)
    assert torch.isclose(w[0], torch.tensor(1.0))
    assert all(w[i] > w[i + 1] for i in range(B - 2))
    assert torch.equal(position_weights(B, gamma=0.0), torch.ones(B - 1))

    anchors = torch.tensor([4, 8, 12])
    lo, hi, W = 0, 12, 6
    mask = create_dflash_attention_mask(anchors, lo, hi, B, W)
    nS = hi - lo
    R = len(anchors)
    assert mask.shape == (1, 1, R * B, nS + R * B)
    m2d = mask[0, 0]
    for r, p in enumerate(anchors.tolist()):
        for k in range(B):
            q = r * B + k
            # Context keys: [p - W, p - 1] intersect [lo, hi - 1]
            for j in range(nS):
                pos = lo + j
                want = (pos <= p - 1) and (pos >= p - W)
                assert bool(m2d[q, j]) == want, (r, p, pos)
            # Block keys: bidirectional within block r, strictly False for other blocks
            for r2 in range(R):
                for k2 in range(B):
                    assert bool(m2d[q, nS + r2 * B + k2]) == (r2 == r)

    m, _, _ = _make_model(seed=1)
    taps = torch.randn(20, 5, H)
    root_tok = torch.tensor([10, 11, 12])
    hN = forward_blocks(m, taps, anchors, root_tok, window=W)
    assert hN.shape == (R, B - 1, H)
    empty = forward_blocks(m, taps, torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long), window=W)
    assert empty.shape == (0, B - 1, H)

    # Anchor sampling respects gen_only, p >= 1, and -100 masking past segment end.
    traj = _make_periodic_traj(0, n_prompt=10, n_gen=12)
    a, rt, tg = sample_anchors(traj, n_anchors=6, block_size=B, rng=random.Random(0), gen_only=True)
    assert a.shape == (6,) and rt.shape == (6,) and tg.shape == (6, B - 1)
    assert int(a.min()) >= 10 and int(a.max()) <= 21
    # Test boundary masking on the final row of the segment (row 21): only slot 0 (pred[21]) is valid.
    a_all, _, tg_all = sample_anchors(traj, n_anchors=100, block_size=B, rng=random.Random(0), gen_only=True)
    assert int(a_all[-1]) == 21
    assert int(tg_all[-1, 0]) == int(traj["pred"][21])
    assert (tg_all[-1, 1:] == -100).all()


def test_forward_matches_vendored_ref_and_dflash_sim():
    ref = pytest.importorskip("experiments.exp_33_long_drafter.third_party.dflash_ref")
    from transformers import Qwen3Config

    m, emb, lm = _make_model(seed=2)
    m.eval()
    c = Qwen3Config(**_tiny_cfg(5))
    c._attn_implementation = "eager"
    r_mod = ref.DFlashDraftModel(c).float().eval()
    r_mod.load_state_dict(m.state_dict(), strict=False)

    S = 24
    g = torch.Generator().manual_seed(3)
    taps = torch.randn(S, 5, H, generator=g)
    anchors = torch.tensor([4, 10, 19])
    root_tok = torch.tensor([7, 13, 21])

    for W in (0, 8):
        with torch.no_grad():
            hN = forward_blocks(m, taps, anchors, root_tok, window=W)
            got_logits = lm(hN)
            # Compare against vendored DFlashDraftModel one anchor at a time
            ref_logits = []
            for i, p in enumerate(anchors.tolist()):
                lo = 0 if W == 0 else max(0, p - W)
                toks = torch.full((1, B), 5, dtype=torch.long)
                toks[0, 0] = int(root_tok[i])
                pos = torch.cat([torch.arange(lo, p), torch.arange(p, p + B)])[None]
                th = taps[lo:p].reshape(1, p - lo, -1)
                h = r_mod(position_ids=pos, noise_embedding=emb(toks), target_hidden=th, is_causal=False)
                ref_logits.append(lm(h[:, 1:])[0])
            want_logits = torch.stack(ref_logits, dim=0)
            assert torch.allclose(got_logits, want_logits, atol=1e-4, rtol=1e-4), (
                W,
                (got_logits - want_logits).abs().max().item(),
            )
            # Also match exp33 dflash_sim.DFlashDrafter.draft argmax
            ctx = m.context(taps)
            sim_drafts = m.draft(ctx, anchors, root_tok, W)
            assert torch.equal(got_logits.argmax(-1), sim_drafts)


def test_loss_and_gradients_match_reference():
    m, _, _ = _make_model(seed=4)
    g = torch.Generator().manual_seed(5)
    S = 28
    taps = torch.randn(S, 5, H, generator=g)
    anchors = torch.tensor([3, 11, 18, 25])
    root_tok = torch.tensor([1, 2, 3, 4])
    targets = torch.randint(0, V, (len(anchors), B - 1), generator=g)
    # Include boundary -100 ignore positions (like end-of-segment truncation).
    targets[-1, 2:] = -100
    targets[0, 3:] = -100

    for W in (0, 10):
        for gamma in (7.0, 3.0, 0.0, "auto"):
            m.zero_grad(set_to_none=True)
            loss_fast, st = dflash_loss(m, taps, anchors, root_tok, targets, window=W, gamma=gamma, lm_chunk=5)
            loss_fast.backward()
            grads_fast = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.requires_grad}

            m.zero_grad(set_to_none=True)
            loss_ref = reference_dflash_loss(m, taps, anchors, root_tok, targets, window=W, gamma=gamma)
            loss_ref.backward()
            grads_ref = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.requires_grad}

            assert torch.allclose(loss_fast, loss_ref, atol=1e-5, rtol=1e-5), (
                W,
                gamma,
                float(loss_fast),
                float(loss_ref),
            )
            assert sum(st["cnt_pos"]) == int((targets != -100).sum())
            for k in grads_fast:
                assert torch.allclose(grads_fast[k], grads_ref[k], atol=1e-4, rtol=1e-4), (
                    k,
                    (grads_fast[k] - grads_ref[k]).abs().max().item(),
                )


def test_data_eval_disjointness():
    # 1. Every eval_facts.py template/question and every RULER filler must be blocked.
    assert disjoint.check_facts_and_ruler_blocked() == []
    assert len(disjoint.load_facts_templates()) == 4
    assert len(disjoint.load_ruler_fillers()) == 14

    # 2. Real evalv2_log.json document names load cleanly.
    eval_names = disjoint.load_evalv2_doc_names()
    assert len(eval_names) > 20
    sample_eval_name = sorted(eval_names)[0]

    # 3. Clean train trajectories pass.
    clean_trajs = [_make_periodic_traj(i, source="pg19", split="train") for i in range(4)]
    res = disjoint.check_trajectories(clean_trajs, eval_names)
    assert res["ok"] and res["n_checked"] == 4

    # 4. Colliding evalv2 doc name is rejected.
    bad_name = _make_periodic_traj(0, source="pg19", split="train")
    bad_name["meta"]["names"] = [sample_eval_name]
    assert not disjoint.check_trajectories([bad_name], eval_names)["ok"]

    # 5. Eval split name, CODE_EVAL package, niah_doc, and eval_facts question are all rejected.
    bad_eval = _make_periodic_traj(1, source="arxiv", split="eval")
    assert not disjoint.check_trajectories([bad_eval], eval_names)["ok"]

    bad_code = _make_periodic_traj(2, source="code", split="train")
    bad_code["meta"]["names"] = ["code:networkx/algorithms/shortest_paths.py"]
    assert not disjoint.check_trajectories([bad_code], eval_names)["ok"]

    bad_niah = _make_periodic_traj(3, source="niah_doc", split="train")
    assert not disjoint.check_trajectories([bad_niah], eval_names)["ok"]

    bad_facts = _make_periodic_traj(4, source="pg19", split="train")
    bad_facts["meta"]["questions"] = ["What is the access code for the blue locker?"]
    assert not disjoint.check_trajectories([bad_facts], eval_names)["ok"]

    # 6. Decoded fed token check catches hidden RULER/facts text inside token stream.
    bad_decoded = _make_periodic_traj(5, source="pg19", split="train")
    res_dec = disjoint.check_trajectories(
        [bad_decoded],
        eval_names,
        decode_fn=lambda _ids: "Prefix text. The serial number of the otter printer is 987654.",
    )
    assert not res_dec["ok"]

    # 7. Training loader rejects exp33's 3-layer taps with a clear error.
    t3 = _make_periodic_traj(0)
    t3["taps"] = t3["taps"][:, :3]
    t3["tap_layers"] = [2, 16, 29]
    with pytest.raises(ValueError, match="missing DFlash entering layers"):
        train_dflash._verify_dflash_taps(t3, "train0_0000.pt")


def test_checkpoint_round_trip_and_resume(tmp_path):
    m, emb, lm = _make_model(seed=6)
    ckpt = tmp_path / "ckpt_rt"
    save_dflash_checkpoint(m, ckpt, dtype=torch.float32)
    m2 = DFlashDrafter.load(ckpt, emb, lm, device="cpu", dtype=torch.float32)

    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    taps = torch.randn(16, 5, H)
    anchors = torch.tensor([5, 11])
    rt = torch.tensor([2, 8])
    assert torch.equal(m.draft(m.context(taps), anchors, rt, 8), m2.draft(m2.context(taps), anchors, rt, 8))

    # Resumable shard writer + 6-to-5 tap slicing
    t6 = _make_periodic_traj(0, n_layers=6)
    t5, tl5 = gen_dflash_data.slice_dflash_taps(t6["taps"], t6["tap_layers"], keep_all=False)
    assert tl5 == list(DFLASH_ENTER) and t5.shape[1] == 5
    assert torch.equal(t5, t6["taps"][:, [0, 3, 1, 4, 5]])

    w1 = gen_dflash_data.ResumableShardWriter(tmp_path / "shards", "dflash_train0", per_shard=2, resume=False)
    for i in range(3):
        w1.add(_make_periodic_traj(i))
        w1.commit_item(i + 1, i + 1, {"i": i})
    w1.flush()
    w1.save_state()
    assert w1.k == 2 and w1.n_traj == 3

    w2 = gen_dflash_data.ResumableShardWriter(tmp_path / "shards", "dflash_train0", per_shard=2, resume=True)
    assert w2.k == 2 and w2.items_done == 3 and w2.n_traj == 3
    w2.add(_make_periodic_traj(3))
    w2.commit_item(4, 4, {"i": 3})
    w2.flush()
    w2.save_state()
    loaded = [t for f in sorted((tmp_path / "shards").glob("dflash_train0_*.pt")) for t in torch.load(f, weights_only=False)]
    assert len(loaded) == 4


def test_smoke_train_resume_and_eval_cli(tmp_path):
    m, emb, lm = _make_model(seed=7)
    tgt_dir = _make_target_dir(tmp_path, emb, lm)
    init_dir = tmp_path / "init_dflash"
    save_dflash_checkpoint(m, init_dir, dtype=torch.float32)

    data_dir = tmp_path / "train_data"
    data_dir.mkdir()
    torch.save([_make_periodic_traj(i) for i in range(10)], data_dir / "dflash_train0_0000.pt")
    torch.save([_make_periodic_traj(10 + i) for i in range(10)], data_dir / "dflash_train0_0001.pt")

    out_dir = tmp_path / "out_ckpt"
    # Phase 1: run 4 steps, checkpoint (simulates Slurm deadline mid-run)
    hist1 = train_dflash.main(
        [
            "--data", str(data_dir),
            "--init", str(init_dir),
            "--target", str(tgt_dir),
            "--out", str(out_dir),
            "--epochs", "4",
            "--max-steps", "4",
            "--accum", "2",
            "--anchors-per-traj", "12",
            "--val-anchors-per-traj", "8",
            "--window", "16",
            "--lr", "5e-3",
            "--warmup", "2",
            "--val-frac", "0.2",
            "--log-every", "1",
            "--save-every", "2",
            "--device", "cpu",
            "--no-amp",
        ]
    )
    assert hist1["step"] == 4
    assert (out_dir / "last/model.safetensors").exists()
    assert (out_dir / "train_state.pt").exists()
    loss_step0 = hist1["val"][0]["val_loss"]

    # Phase 2: resume to 20 steps and confirm loss drops and val tpv improves
    hist2 = train_dflash.main(
        [
            "--data", str(data_dir),
            "--init", str(init_dir),
            "--target", str(tgt_dir),
            "--out", str(out_dir),
            "--epochs", "6",
            "--max-steps", "20",
            "--accum", "2",
            "--anchors-per-traj", "12",
            "--val-anchors-per-traj", "8",
            "--window", "16",
            "--lr", "5e-3",
            "--warmup", "2",
            "--val-frac", "0.2",
            "--log-every", "4",
            "--save-every", "8",
            "--device", "cpu",
            "--no-amp",
            "--resume",
        ]
    )
    assert hist2["step"] == 20
    assert hist2["val"][-1]["val_loss"] < loss_step0 * 0.65, (loss_step0, hist2["val"][-1]["val_loss"])
    assert hist2["val"][-1]["tpv_dflash"] > hist1["val"][0]["tpv_dflash"]
    assert hist2["train"][-1]["loss"] < hist2["train"][0]["loss"]
    assert (out_dir / "final/model.safetensors").exists()

    # Phase 3: run eval_dflash CLI on synthetic 6-doc-per-length evalv2 shards (held-out odd half)
    ev_dir = tmp_path / "evalv2"
    ev_dir.mkdir()
    sources = ("pg19", "arxiv", "govreport", "wiki", "code", "pg19")
    ev_trajs = []
    idx = 0
    for L in (131072, 524288, 1048576):
        for s in sources:
            ev_trajs.append(_make_periodic_traj(idx, source=s, L=L, n_layers=6, split="eval"))
            idx += 1
    torch.save(ev_trajs, ev_dir / "evalv2_0000.pt")

    eval_out = tmp_path / "eval_out.json"
    res = eval_dflash.main(
        [
            "--ckpt", str(out_dir / "final"),
            "--eval", str(ev_dir),
            "--target", str(tgt_dir),
            "--half", "test",
            "--window", "16",
            "--lookups", "3,5",
            "--device", "cpu",
            "--out", str(eval_out),
        ]
    )
    assert eval_out.exists()
    # Held-out odd half has 3 docs per length: arxiv, wiki, pg19
    assert len(res["docs"]) == 9
    assert [d["source"] for d in res["docs"][:3]] == ["arxiv", "wiki", "pg19"]
    for L_str in ("131072", "524288", "1048576"):
        row = res["pooled"]["0"][L_str]
        assert f"dflash_W16_B{B}" in row
        assert f"dflash_W16_B{B}+lookup_n5" in row
        assert row[f"dflash_W16_B{B}"]["ms_per_token_bf16"] > 0
        assert row[f"dflash_W16_B{B}"]["ms_per_token_fp8_proj"] > 0
        assert "ref_eagle3_fixed_k8_D6_T15" in row


def test_gamma_defaults_to_dflash_value_for_block_size():
    from experiments.exp_35_dflash_ft.dflash_loss import default_gamma, resolve_gamma

    # DFlash (arXiv 2602.06036, as used by NeMo AutoModel): 7 / 5 / 4 for block sizes 16 / 10 / 8.
    assert (default_gamma(16), default_gamma(10), default_gamma(8)) == (7.0, 5.0, 4.0)
    assert resolve_gamma("auto", 10) == 5.0 and resolve_gamma("3.5", 10) == 3.5 and resolve_gamma(None, 10) is None
    assert train_dflash.parse_args(["--data", "d", "--out", "o"]).gamma == "auto"
    m, _, _ = _make_model(seed=11)
    g = torch.Generator().manual_seed(12)
    taps = torch.randn(20, 5, H, generator=g)
    anchors, root = torch.tensor([3, 12]), torch.tensor([1, 2])
    targets = torch.randint(0, V, (2, B - 1), generator=g)
    with torch.no_grad():
        l_auto, _ = dflash_loss(m, taps, anchors, root, targets, window=8)
        l_exp, _ = dflash_loss(m, taps, anchors, root, targets, window=8, gamma=default_gamma(B))
        l_7, _ = dflash_loss(m, taps, anchors, root, targets, window=8, gamma=7.0)
    assert torch.equal(l_auto, l_exp) and not torch.equal(l_auto, l_7)


def test_replay_check_and_summary():
    t = _make_periodic_traj(0, n_layers=6)
    t["src_tap_layers"] = [2, 16, 29]
    tl = [2, 16, 29, 9, 23, 30]
    rec = t["taps"][:, :3].clone()
    chk = gen_dflash_data.replay_check(t, t["pred"].clone(), t["taps"], tl, rec)
    assert chk["agree"] == 1.0 and chk["mismatch"] == 0 and chk["tap_exact"] and chk["tap_max_diff"] == 0.0
    assert chk["gen_rows"] == 36

    pred = t["pred"].clone()
    pred[2] += 1          # prompt row
    pred[30] += 1         # generated row (segment 24 .. 59)
    taps = t["taps"].clone()
    taps[5, 1] += 1.0     # layer 16
    chk = gen_dflash_data.replay_check(t, pred, taps, tl, rec)
    assert chk["mismatch"] == 2 and chk["gen_mismatch"] == 1 and not chk["tap_exact"] and chk["tap_max_diff"] > 0.5
    with pytest.raises(RuntimeError):
        gen_dflash_data.replay_check(t, pred[:-1], taps, tl, rec)

    docs = [{"logs": [chk, {**chk, "tap_exact": True, "tap_max_diff": 0.0}]}, {"skipped": ["document text"], "logs": []}]
    summ = gen_dflash_data.replay_summary(docs)
    assert summ["trajs"] == 2 and summ["mismatch"] == 4 and summ["tap_checked"] == 2 and summ["tap_exact"] == 1


def test_train_split_is_structural():
    ok = [
        {"source": "pg19", "names": ["pg19:train:12", "pg19:train:40"]},
        {"source": "wiki", "names": ["wiki:train:7"]},
        {"source": "code", "names": ["code:torch/nn/modules/linear.py"]},
        {"source": "chat", "id": "chat:train:abc"},
    ]
    bad = [
        {"source": "pg19", "names": ["pg19:train:1", "pg19:eval:2"]},
        {"source": "arxiv", "names": ["govreport:train:3"]},
        {"source": "code", "names": ["code:sympy/core/add.py"]},
        {"source": "chat", "id": "chat:test:abc"},
        {"source": "govreport", "names": []},
        {"source": "niah_doc", "names": ["niah_doc:train:0"]},
    ]
    assert all(disjoint.check_train_split(m) == [] for m in ok)
    assert all(disjoint.check_train_split(m) for m in bad)
    # exp 33's recorded train logs (the documents the replay reproduces) pass every check
    logs = sorted((Path(__file__).resolve().parents[1] / "experiments/exp_33_long_drafter/results/logs").glob("train*_log.json"))
    if logs:
        res = disjoint.check_log_files(logs, disjoint.load_evalv2_doc_names())
        assert res["ok"] and res["n_docs"] > 1000, res["errors"]


def test_time_stop_keeps_fp32_state_and_resume_finishes(tmp_path):
    m, emb, lm = _make_model(seed=8)
    tgt_dir = _make_target_dir(tmp_path, emb, lm)
    init_dir = tmp_path / "init"
    save_dflash_checkpoint(m, init_dir, dtype=torch.float32)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    torch.save([_make_periodic_traj(i) for i in range(10)], data_dir / "dflash_train0_0000.pt")
    out_dir = tmp_path / "out"
    args = ["--data", str(data_dir), "--init", str(init_dir), "--target", str(tgt_dir), "--out", str(out_dir),
            "--epochs", "3", "--max-steps", "6", "--accum", "2", "--anchors-per-traj", "8",
            "--val-anchors-per-traj", "4", "--window", "16", "--lr", "1e-3", "--warmup", "1", "--val-frac", "0.2",
            "--val-sim-n", "2", "--device", "cpu", "--no-amp"]

    hist1 = train_dflash.main(args + ["--minutes", "0"])          # time limit hit after the first step
    assert hist1["step"] == 1 and not hist1["completed"]
    assert not (out_dir / "final").exists() and (out_dir / "last/model.safetensors").exists()
    st = torch.load(out_dir / "train_state.pt", weights_only=False)
    assert st["step"] == 1 and all(v.dtype == torch.float32 for v in st["model"].values())
    # the master weights moved off the bf16 grid the last/ export is rounded to
    assert any(not torch.equal(v, v.bfloat16().float()) for v in st["model"].values())

    loaded = {}
    orig = DFlashDrafter.load_state_dict

    def spy(self, sd, *a, **kw):
        loaded["sd"] = sd
        return orig(self, sd, *a, **kw)

    DFlashDrafter.load_state_dict = spy
    try:
        hist2 = train_dflash.main(args + ["--resume"])
    finally:
        DFlashDrafter.load_state_dict = orig
    assert all(torch.equal(loaded["sd"][k], st["model"][k]) for k in st["model"])
    assert hist2["completed"] and hist2["step"] == 6 and (out_dir / "final/model.safetensors").exists()


def test_replay_search_finds_the_recording_capacity(monkeypatch):
    import types

    calls = []

    def fake_replay_doc(model, pre, src, ext0s, a, writer, taps, budget, collect=None):
        calls.append(budget)
        ok = budget <= 1000 - 26           # the recording's capacity bucket ends 26 below the rebuilt budget
        logs = []
        for t in src:
            collect.append({"meta": t["meta"], "b": budget})
            logs.append({"agree": 1.0 if ok else 0.95, "mismatch": 0 if ok else 9, "gen_mismatch": 0})
        return 0.1, logs

    monkeypatch.setattr(gen_dflash_data, "replay_doc", fake_replay_doc)
    added = []
    writer = types.SimpleNamespace(add=added.append)
    a = types.SimpleNamespace(min_agree=0.999, no_search=False, dropped=[], max_drop=0)
    src = [{"fed": torch.zeros(100), "meta": {"i": i}} for i in range(2)]
    ps, logs, used, tried = gen_dflash_data.replay_search(None, {"budget": 1000, "pre": torch.zeros(5)}, src, a,
                                                          writer, None)
    assert used == 968 and calls == [968] and [t["b"] for t in added] == [968, 968]

    calls.clear(); added.clear()
    a.no_search = True
    with pytest.raises(RuntimeError):
        gen_dflash_data.replay_search(None, {"budget": 1000, "pre": torch.zeros(5)}, src, a, writer, None)
    a.max_drop = 2
    _, logs, used, _ = gen_dflash_data.replay_search(None, {"budget": 1000, "pre": torch.zeros(5)}, src, a, writer,
                                                     None)
    assert used is None and not added and len(a.dropped) == 2 and all(x["dropped"] for x in logs)
