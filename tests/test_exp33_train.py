"""Exp 33 fine-tune + acceptance CLIs (CUDA): train.py and eval_accept.py run end to end on synthetic shards with a
tiny drafter and a tiny target embedding, write a loadable checkpoint, and the acceptance table has every arm."""
import json

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

V, H = 512, 256


def _traj(i, n_prompt=96, n_gen=64, src="pg19", ref=False):
    g = torch.Generator().manual_seed(i)
    period = torch.randperm(V, generator=torch.Generator().manual_seed(7))[:17]   # one fixed cycle for all docs:
    ph = int(torch.randint(0, 17, (1,), generator=g))                             # learnable and lookup-friendly
    seq = period.roll(-ph).repeat((n_prompt + n_gen + 1) // 17 + 1)[:n_prompt + n_gen + 1]
    fed, pred = seq[:-1].clone(), seq[1:].clone()
    t = {"fed": fed.int(), "pred": pred.int(), "taps": torch.randn(len(fed), 3, H, generator=g).bfloat16(),
         "segs": [(n_prompt, n_prompt + n_gen - 1)], "pos0": 1000,
         "meta": {"source": src, "L": 8192, "names": [f"doc{i}"]}, "prompt_ids": seq[:n_prompt].int()}
    nxt = torch.cat([seq[2:], seq[-1:]])[:len(fed)]                      # a plausible runner-up token
    t["topi"] = torch.stack([pred, nxt, (pred + 1) % V, (pred + 2) % V], -1).int()
    t["topv"] = torch.tensor([8.0, 6.0, 1.0, 0.0]).expand(len(fed), 4).half()
    if ref:
        t["ref"] = {"hier_g11_d4": {"tpv": 3.0, "rounds": 20, "emitted": 60, "ms_per_token": 1.0, "match": True}}
    return t


def test_train_and_eval_accept_cli(tmp_path):
    from safetensors.torch import save_file
    from experiments.exp_33_long_drafter import eval_accept, train
    from experiments.exp_33_long_drafter.drafter import DraftConfig, LongDrafter
    tgt = tmp_path / "target"
    tgt.mkdir()
    save_file({"model.embed_tokens.weight": torch.randn(V, H).bfloat16()}, str(tgt / "m.safetensors"))
    (tgt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.embed_tokens.weight":
                                                                                  "m.safetensors"}}))
    torch.manual_seed(0)
    cfg = DraftConfig(hidden_size=H, target_hidden_size=H, intermediate_size=512, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=V, draft_vocab_size=V)
    d = LongDrafter(cfg, None)
    with torch.no_grad():
        d.d2t.zero_()
        d.t2d.fill_(True)
    d.save(tmp_path / "init")
    data = tmp_path / "train"
    data.mkdir()
    torch.save([_traj(i) for i in range(12)], data / "train0_0000.pt")
    torch.save([_traj(100 + i) for i in range(12)], data / "train0_0001.pt")
    train.main(["--data", str(data), "--init", str(tmp_path / "init"), "--target", str(tgt), "--out",
                str(tmp_path / "ckpt"), "--epochs", "6", "--warmup", "2", "--k-steps", "3", "--window", "64",
                "--max-tokens", "512", "--max-len", "160", "--val-frac", "0.25", "--lr", "3e-3"])
    train.main(["--data", str(data), "--init", str(tmp_path / "init"), "--target", str(tgt), "--out",
                str(tmp_path / "ckpt_soft"), "--epochs", "1", "--warmup", "2", "--k-steps", "3", "--window", "64",
                "--max-tokens", "512", "--max-len", "160", "--val-frac", "0.25", "--soft-weight", "0.5",
                "--soft-k", "4", "--max-shards", "1"])
    slog = json.loads((tmp_path / "ckpt_soft" / "train_log.json").read_text())
    assert slog["n_train_traj"] + slog["n_val"] == 12 and slog["args"]["soft_weight"] == 0.5
    log = json.loads((tmp_path / "ckpt" / "train_log.json").read_text())
    assert log["n_val"] > 0 and log["n_train_traj"] + log["n_val"] == 24
    assert len(log["val"]) >= 3 and all(len(v["acc_step"]) == 3 for v in log["val"])
    assert log["val"][-1]["acc_step"][0] > log["val"][0]["acc_step"][0]       # it learns the repeated text
    ev = tmp_path / "eval"
    ev.mkdir()
    torch.save([_traj(200 + i, src="pg19", ref=True) for i in range(2)] +
               [dict(_traj(300, ref=True), meta={"source": "niah_doc", "L": 131072})], ev / "eval_0000.pt")
    out = tmp_path / "accept.json"
    eval_accept.main(["--eval", str(ev), "--drafter", f"ft={tmp_path / 'ckpt' / 'final'}", "--windows", "64",
                      "--target", str(tgt), "--trees", "4,4,15;2,6,15", "--out", str(out)])
    res = json.loads(out.read_text())
    assert set(res["tables"]) == {"256", "0"} and set(res["tables"]["0"]) == {"doc_8192", "niah_131072"}
    row = res["tables"]["0"]["doc_8192"]
    assert row["n_traj"] == 2 and row["ref_hier_g11_d4"] == 3.0
    assert any(k.startswith("ft_W64_k4_D4_T15") for k in row) and "lookup_n5" in row
    assert row["lookup_n15"] > 3.0                                             # periodic text: lookup copies it
    assert "0:doc_8192" in res["ref_match"] and all(res["ref_match"].values())
    assert res["selected"]["ft:tree"].startswith("ft_W64_") and "lookup" not in res["selected"]["ft:tree"]
