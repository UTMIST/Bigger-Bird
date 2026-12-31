"""Exp 33 benchmark-state invariance (CPU, tiny drafter): the acceptance of an arm must not depend on which arms ran
before it, their order, cached state or repeated runs (the exp 31 leak classes: stale draft buffers read as drafts,
warmup mutating lookup tables, shared tables across arms). Also the cost model's arithmetic."""
import json

import torch

from experiments.exp_33_long_drafter import cost, eval_accept
from experiments.exp_33_long_drafter.sim import drafter_accept, lookup_accept, rounds_tpv
from tests.test_exp33_drafter import DV, H, V, _tiny


def _drafter_truth(t, m, window=32):
    """Make step-0 truth the drafter's own argmax (pred[p] = argmax of h0[p - 1]) so drafter arms accept often."""
    with torch.no_grad():
        h0, _, _ = m.stable(t["taps"], torch.cat([t["fed"][1:], t["pred"][-1:]]).long(), window)
        top = m.to_target(m.logits(h0).argmax(-1))
    t["pred"][1:] = top[:-1].int()
    return t


def _traj(seed, S=120, i0=40):
    g = torch.Generator().manual_seed(seed)
    period = torch.randint(0, V, (13,), generator=g)
    seq = period.repeat(S // 13 + 2)[:S + 1]
    seq[::7] = torch.randint(0, V, seq[::7].shape, generator=g)            # partly predictable
    return {"fed": seq[:-1].int(), "pred": seq[1:].int(), "taps": torch.randn(S, 3, H, generator=g),
            "segs": [(i0, S - 1)], "prompt_ids": seq[:i0].int(), "meta": {"source": "pg19", "L": 8192},
            "ref": {}}


def test_lookup_arms_independent_of_order_and_repeats():
    t = _traj(1)
    seg = t["segs"][0]
    args = (t["prompt_ids"].tolist(), t["fed"], t["pred"], seg)
    first = {n: lookup_accept(*args, n) for n in (3, 7, 15)}
    again = {n: lookup_accept(*args, n) for n in (15, 7, 3)}
    assert first == again
    assert rounds_tpv(first[15], *seg)[1] < rounds_tpv([0] * len(first[15]), *seg)[1]   # it does accept


def test_drafter_arms_independent_of_order_and_cache():
    m = _tiny()
    t = _drafter_truth(_traj(2), m)
    seg = t["segs"][0]
    cfgs = [(4, 5, 15), (2, 6, 10), (1, 8, 8)]
    fresh = {c: drafter_accept(m, t, seg, window=32, top_k=c[0], depth=c[1], total=c[2])[0] for c in cfgs}
    stable = None
    cached = {}
    for c in reversed(cfgs):                              # reversed order, shared stable cache
        cached[c], stable = drafter_accept(m, t, seg, window=32, top_k=c[0], depth=c[1], total=c[2], stable=stable)
    assert fresh == cached
    assert all(sum(v) > 0 for v in fresh.values())


def test_eval_accept_tables_independent_of_drafter_and_tree_order(tmp_path):
    from safetensors.torch import save_file
    m1, m2 = _tiny(0), _tiny(5)
    tgt = tmp_path / "target"
    tgt.mkdir()
    save_file({"model.embed_tokens.weight": m1._embed.weight.detach().clone()}, str(tgt / "e.safetensors"))
    (tgt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.embed_tokens.weight":
                                                                                  "e.safetensors"}}))
    m2.bind_embedding(m1._embed)
    m1.save(tmp_path / "a")
    m2.save(tmp_path / "b")
    ev = tmp_path / "ev"
    ev.mkdir()
    torch.save([_drafter_truth(_traj(3), m1), _drafter_truth(_traj(4), m2)], ev / "eval_0000.pt")
    common = ["--eval", str(ev), "--target", str(tgt), "--windows", "32", "--device", "cpu", "--gen-limits", "40,0"]
    eval_accept.main(common + ["--drafter", f"a={tmp_path / 'a'}", "--drafter", f"b={tmp_path / 'b'}",
                               "--trees", "4,5,15;2,6,15", "--out", str(tmp_path / "x.json")])
    eval_accept.main(common + ["--drafter", f"b={tmp_path / 'b'}", "--drafter", f"a={tmp_path / 'a'}",
                               "--trees", "2,6,15;4,5,15", "--out", str(tmp_path / "y.json")])
    x, y = (json.loads((tmp_path / f).read_text()) for f in ("x.json", "y.json"))
    assert x["tables"] == y["tables"]
    row = x["tables"]["0"]["doc_8192"]
    assert row["a_W32_k4_D5_T15"] > 1.05 and row["b_W32_k4_D5_T15"] > 1.05        # non-trivial acceptance
    assert [r["rounds_at"] for r in x["per_traj"]] == [r["rounds_at"] for r in y["per_traj"]]
    # per-shard runs pooled with --merge give the same tables and arm choice as one run over all shards
    for i, t in enumerate(torch.load(ev / "eval_0000.pt", weights_only=False)):
        (tmp_path / f"s{i}").mkdir()
        torch.save([t], tmp_path / f"s{i}" / "evalv2_0000.pt")
        eval_accept.main(common[2:] + ["--eval", str(tmp_path / f"s{i}"), "--drafter", f"a={tmp_path / 'a'}",
                                       "--drafter", f"b={tmp_path / 'b'}", "--trees", "4,5,15;2,6,15",
                                       "--out", str(tmp_path / f"s{i}.json")])
    eval_accept.main(["--merge", f"{tmp_path / 's0.json'},{tmp_path / 's1.json'}", "--gen-limits", "40,0",
                      "--out", str(tmp_path / "m.json")])
    mm = json.loads((tmp_path / "m.json").read_text())
    assert mm["tables"] == x["tables"] and mm["selected"] == x["selected"]


def test_cost_model_arithmetic():
    bench = {"draft": [{"fp8": True, "window": 1024, "k": 4, "D": 8, "T": 15, "round_ms": 2.0, "advance_ms": 0.4},
                       {"fp8": True, "window": 1024, "k": 0, "D": 5, "T": 5, "round_ms": 1.2, "advance_ms": 0.4}],
             "verify": [{"L": 1048576, "read_kernel": "wg", "T": 16, "ms": 30.0},
                        {"L": 1048576, "read_kernel": "wg", "T": 6, "ms": 29.0}]}
    c = cost.Cost(bench, overhead_ms=0.0)
    ms, t_d, t_v = c.ms_per_token("ft_W1024_k4_D8_T15", 1048576, 4.0)
    assert (t_d, t_v) == (2.0, 30.0) and ms == 8.0
    assert abs(c.draft_ms(4, 10) - (0.4 + 10 * 0.2)) < 1e-9            # unbenched depth: per-level estimate
    ms, t_d, t_v = c.ms_per_token("lookup_n5", 1048576, 2.0)
    assert t_v == 29.0 and abs(ms - (29.0 + 0.05) / 2) < 1e-9
    ms, t_d, _ = c.ms_per_token("ft_W1024_k4_D8_T11+lookup_n4", 1048576, 4.0)
    assert abs(t_d - 2.05) < 1e-9
    assert c.arm("zs_W1024_k1_D5_T5", 1048576)[0] == 1.2              # top-1 chain priced as the benched chain


def test_cost_model_rejects_arms_over_16_verify_rows():
    import pytest
    bench = {"draft": [{"fp8": True, "window": 1024, "k": 4, "D": 8, "T": 15, "round_ms": 2.0, "advance_ms": 0.4}],
             "verify": [{"L": 8192, "read_kernel": "wg", "T": 16, "ms": 5.0}]}
    c = cost.Cost(bench)
    with pytest.raises(ValueError):
        c.arm("ft_W1024_k4_D8_T15|lookup_n15", 8192)                  # 1 + 15 + 15 rows
    assert c.arm("ft_W1024_k4_D8_T10+lookup_n5", 8192)[1] == 5.0      # 1 + 10 + 5 = 16 rows
