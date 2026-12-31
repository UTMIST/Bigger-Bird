"""Exp 33 data generation (CUDA): run_doc on a tiny model writes a trajectory whose rows match the plain greedy
decode, with follow-up turns and the exp 31 reference arm (which must reproduce the same tokens)."""
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 500) for c in text]}


def test_run_doc_writes_consistent_trajectory(tmp_path):
    from experiments.exp_33_long_drafter import gen_data as G
    from tests.test_exp33_taps import _tiny
    m = _tiny()
    g = torch.Generator(device="cuda").manual_seed(2)
    ids = torch.randint(0, 512, (900,), device="cuda", generator=g).tolist()
    pre, ext = ids[:800], ids[800:]
    parts = ("<pre>", "<suf>", "<end>", "<turn <<Q>> >")
    writer = G.ShardWriter(tmp_path, "eval", per_shard=8)
    args = SimpleNamespace(read_kernel="triton")
    ps, logs = G.run_doc(m, _Tok(), parts, pre, [[(ext, 24), ("why?", 12)], [(ext, 16)]], args,
                         {"source": "t"}, writer, ref_arms=((3, 2),), keep_prompt=True)
    writer.flush()
    shards = torch.load(tmp_path / "eval_0000.pt", weights_only=False)
    assert len(shards) == 2 and len(logs) == 2
    t = shards[0]
    fed, pred, taps = t["fed"], t["pred"], t["taps"]
    assert fed.shape[0] == pred.shape[0] == taps.shape[0]
    assert fed[:len(ext)].tolist() == ext
    assert len(t["segs"]) == 2 and t["segs"][0] == (len(ext), len(ext) + 23)
    for a, b in t["segs"]:                   # inside a segment each fed token is the previous row's argmax
        assert fed[a:b + 1].tolist() == pred[a - 1:b].tolist()
    assert t["prompt_ids"].tolist() == pre + ext
    assert t["ref"]["hier_g3_d2"]["match"] is True
    assert shards[1]["ref"]["hier_g3_d2"]["match"] is True
    # second conversation restarts from the same prefill: its first turn equals the first conversation's
    n = min(16, t["segs"][0][1] - t["segs"][0][0] + 1)
    a0 = t["segs"][0][0]
    b0 = shards[1]["segs"][0][0]
    assert t["pred"][a0:a0 + n].tolist() == shards[1]["pred"][b0:b0 + n].tolist()


def test_ref_arm_independent_of_order_and_planted_truth():
    """gen_data.ref_arm (exp 31 self-draft reference): same rounds whichever arm ran first and when dec.out already
    holds the true continuation (the stale-draft leak), and its warmup does not change the result."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter import gen_data as G
    from experiments.exp_33_long_drafter.taps import TapSession
    from tests.test_exp33_taps import _tiny
    m = _tiny()
    g = torch.Generator(device="cuda").manual_seed(5)
    ids = torch.randint(0, 512, (1, 840), device="cuda", generator=g)
    pre, ext = ids[:, :800], ids[0, 800:].tolist()
    dec, _ = FastSpecDecoder.from_prefill(m, pre, 300, gammas=(3, 7), k_ws=16, sink=128, window=128,
                                          read_kernel="triton", backend="triton")
    dec.rewind_to(0, int(dec.token), prev2=int(pre[0, -2]), prev1=int(pre[0, -1]))
    sess = TapSession(dec, 300)
    sess.extend(ext)
    tables1 = tuple(t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next))
    gen0 = sess.decode(64, eos=())
    fed, _, _ = sess.rows()
    arms = [(7, 2), (3, 1)]
    x = {a: G.ref_arm(dec, tables1, ext, fed, gen0, *a, 64) for a in arms}
    y = {a: G.ref_arm(dec, tables1, ext, fed, gen0, *a, 64) for a in reversed(arms)}
    for a in arms:
        assert x[a]["match"] and y[a]["match"]
        assert (x[a]["rounds"], x[a]["emitted"]) == (y[a]["rounds"], y[a]["emitted"]), a
    # planted truth past the current step must not be read as drafts (ref_arm poisons it)
    with torch.inference_mode():
        dec.out[len(ext):len(ext) + 64] = torch.tensor(gen0, device="cuda")
    z = G.ref_arm(dec, tables1, ext, fed, gen0, 7, 2, 64)
    assert (z["rounds"], z["emitted"]) == (x[(7, 2)]["rounds"], x[(7, 2)]["emitted"])
