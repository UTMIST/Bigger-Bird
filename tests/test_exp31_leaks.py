"""Benchmark state leaks in FastSpecDecoder (exp 31 review): stale output slots, graph-capture side effects,
capacity slack and the post-EOS rewind. Each test fails on the pre-fix decoder."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder

HIER = dict(gamma=7, n_dfwd=2, hier_k=4)          # 2 draft forwards can leave up to 5 of 7 draft slots unproduced


def _tiny(device="cpu", dtype=torch.float32, hidden=512, ctx=4096):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=hidden, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=ctx, rms_norm_eps=1e-5)
    return LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()


def _repetitive_prompt(n, period=37, device="cpu"):
    """A prompt whose n-gram tables hit: a fixed random phrase repeated (real lookahead drafts)."""
    g = torch.Generator().manual_seed(1)
    unit = torch.randint(0, 256, (period,), generator=g)
    return unit.repeat(n // period + 1)[:n].view(1, -1).to(device)


def test_plain_then_rewind_matches_fresh_decoder_cpu():
    """plain -> rewind_to(reset_lookup=True) -> hier must accept exactly what a fresh decoder accepts: the plain
    run's tokens left in output slots past a round's drafted span must not be verified as drafts."""
    m = _tiny()
    ids = _repetitive_prompt(400)
    kw = dict(max_new=48, gammas=(7,), k_ws=2, sink=128, window=128, backend="torch")
    fresh, _ = FastSpecDecoder.from_prefill(m, ids, **kw)
    toks_f, info_f = fresh.generate(40, graph=False, **HIER)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, **kw)
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])
    plain, _ = dec.generate(40, gamma=0, graph=False)
    assert toks_f == plain
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    assert int((dec.out[:48] != -1).sum()) == 0                       # rewind clears the rewound run's tokens
    toks, info = dec.generate(40, graph=False, **HIER)
    assert toks == plain
    assert info["accepted"] == info_f["accepted"]
    # some round drafted fewer than gamma tokens, i.e. the test exercised the stale-slot path
    assert min(info["accepted"]) < HIER["gamma"]


def test_capacity_allows_max_new_with_deep_hier_cpu():
    """A round may write n_dfwd * hier_k + 1 slots past length; from_prefill must allocate that and generate() must
    not demand twice the slack (it raised ~11 tokens before max_new at gamma 15, n_dfwd 5, hier_k 4)."""
    m = _tiny()
    ids = torch.randint(0, 256, (1, 300), dtype=torch.long)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=40, gammas=(15,), k_ws=2, sink=128, window=128,
                                          backend="torch")
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])
    plain, _ = dec.generate(40, gamma=0, graph=False)
    seq = [p2, p1, first] + plain
    dec.rewind_to(35, seq[37], prev2=seq[35], prev1=seq[36])          # the last 5 of max_new tokens, deep rounds
    toks, _ = dec.generate(5, gamma=15, n_dfwd=5, hier_k=4, graph=False)
    assert toks == plain[35:40]


def test_post_eos_rewind_keeps_real_context_cpu():
    """When a round runs past EOS, generate() rewinds to the EOS token; recent[:2] must hold the two real tokens
    before it (not zeros), and the slots past the cut must be cleared."""
    m = _tiny()
    ids = torch.randint(0, 256, (1, 300), dtype=torch.long)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=64, gammas=(7,), k_ws=2, sink=128, window=128,
                                          backend="torch")
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])
    plain, _ = dec.generate(40, gamma=0, graph=False)
    seq = [p2, p1, first] + plain
    i = next(j for j in range(4, 30) if plain[j] not in plain[:j])     # an EOS that first appears mid-answer
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    toks, _ = dec.generate(40, eos={plain[i]}, graph=False, **HIER)
    assert toks == plain[:i + 1]
    assert dec.recent.tolist() == seq[i + 1:i + 4]                    # [prev2, prev1, EOS]
    assert int(dec.step_i) == i + 1 and int(dec.token) == plain[i]
    assert int((dec.out[i + 1:i + 40] != -1).sum()) == 0


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
                    reason="Hopper sm_90 required")
@pytest.mark.parametrize("tree_sib", [0, 3])
def test_graph_capture_leaves_no_state_cuda(tree_sib):
    """CUDA-graph warmup + capture run a round for real; with every mutated buffer restored, a graph run accepts
    exactly what the eager run accepts (same kernels), and reports the same sibling hits. Also plain -> rewind ->
    spec matches a fresh decoder in graph mode."""
    from bigger_bird.runtime.fp8 import install_fp8
    m = _tiny("cuda", torch.bfloat16, hidden=1024)
    install_fp8(m)
    ids = _repetitive_prompt(3000, device="cuda")
    kw = dict(max_new=96, gammas=(12,), k_ws=4, sink=128, window=128, rb=64, backend="triton", read_kernel="wg",
              draft_view="evict", ev_keep=512, residual_tail=False)
    run = dict(gamma=12, n_dfwd=3, hier_k=4, tree_sib=tree_sib)
    fresh, _ = FastSpecDecoder.from_prefill(m, ids, **kw)
    toks_g, info_g = fresh.generate(64, graph=True, **run)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, **kw)
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])
    toks_e, info_e = dec.generate(64, graph=False, **run)
    assert toks_e == toks_g
    assert info_e["accepted"] == info_g["accepted"] and info_e["sib_hits"] == info_g["sib_hits"]
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    plain, _ = dec.generate(64, gamma=0, graph=True)
    assert plain == toks_g
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    toks, info = dec.generate(64, graph=True, **run)
    assert toks == plain and info["accepted"] == info_g["accepted"]


def test_acceptance_independent_of_arm_order_and_warmup_cpu():
    """Each arm's accepted list depends only on the arm: the same under any arm order and after a warmup run."""
    m = _tiny()
    ids = _repetitive_prompt(400)
    arms = [dict(gamma=7, n_dfwd=2, hier_k=4), dict(gamma=5), dict(gamma=7, n_dfwd=3, hier_k=4)]
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=48, gammas=(5, 7), k_ws=2, sink=128, window=128,
                                          backend="torch")
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])

    def run(kw):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        return dec.generate(36, graph=False, **kw)[1]["accepted"]

    fwd = [run(kw) for kw in arms]
    rev = [run(kw) for kw in reversed(arms)][::-1]
    assert fwd == rev
    assert run(arms[0]) == fwd[0]                                      # after warmups of every arm


def test_offline_simulator_matches_decoder_cpu():
    """sim_accept.simulate replays the decoder's hierarchical rounds from a dump_draft dump: with a draft that sees
    every key (draft == target), acceptance is set by the lookup chains alone and must match the decoder exactly."""
    from experiments.exp_31_fast_spec.sim_accept import simulate
    m = _tiny()
    ids = _repetitive_prompt(400)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=64, gammas=(7, 12), k_ws=2, sink=128, window=1024,
                                          backend="torch")
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])
    plain, _ = dec.generate(48, gamma=0, graph=False)
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    dump = dec.dump_draft([first] + plain)
    assert bool(dump["target_ok"].all())
    assert dump["top1"].tolist() == plain                              # the draft sees every key here
    for kw in (dict(gamma=7, n_dfwd=2, hier_k=4), dict(gamma=12, n_dfwd=4, hier_k=4), dict(gamma=7)):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        toks, info = dec.generate(48, graph=False, **kw)
        assert toks == plain
        acc, _ = simulate(ids[0].tolist(), [first] + plain, dump["top1"], dump["top2"], dump["margin"],
                          n_tokens=48, **kw)
        k = len(info["accepted"]) - 1                                  # the last round may run past 48 tokens
        assert acc[:k] == info["accepted"][:k], kw


def test_benchmarks_use_the_default_config():
    from experiments.exp_31_fast_spec import bench_honest, bench_long
    from experiments.exp_31_fast_spec.fast_spec import DEFAULT_ARM, DEFAULT_VIEW, REFRESH_VIEW, default_view
    assert bench_honest.FIXED == DEFAULT_ARM and bench_long.TREE == DEFAULT_ARM
    for n in (130519, 524288, 524289, 1048096):
        assert bench_honest.fixed_view(n) == default_view(n)
    # the view job 11706808 measured: frozen 8K evicted view at 1M, + 16 refreshed harvest blocks up to 512K
    assert default_view(1048096) == DEFAULT_VIEW == bench_honest.DUMP_VIEWS["ev8k_gen"][0]
    assert default_view(523795) == REFRESH_VIEW == dict(bench_honest.DUMP_VIEWS["ev8k_gen_dyn16"][0], ev_refresh=1)
    assert default_view(524288) == REFRESH_VIEW and default_view(524289) == DEFAULT_VIEW
    default_view(130519)["ev_dyn"] = 0                                 # callers get a copy
    assert default_view(130519)["ev_dyn"] == 16


def test_drafter_is_the_default_at_every_length():
    """David, 2026-12-19: exp 33's trained drafter is the default drafting at every length (self-draft = opt-out);
    2026-12-20: with the gated suffix lookup (lsfx 6,5,2,3 on a k4 D8 15-node tree); --no-lsfx = the drafter-only
    tree + lookup 3 arm that was the default before."""
    from experiments.exp_31_fast_spec import bench_honest, drafter_glue, pred_stack
    for n in (8192, 130519, 131072, 524288, 524289, 1048096, 1048576):
        assert drafter_glue.default_arm(n) == dict(ext=(4, 8, 15, 0), lsfx=(6, 5, 2, 3))
        assert drafter_glue.default_arm(n, lsfx=False) == dict(ext=(4, 8, 12, 3), lsfx=None)
    p = bench_honest.build_parser()
    ap_defaults = {act.dest: act.default for act in p._actions}
    assert ap_defaults["drafter"] == drafter_glue.DRAFTER_CKPT
    assert ap_defaults["ext_arms"].split(";")[0] == "4,8,12,3"
    a = p.parse_args([])
    assert a.lsfx == "6,5,2,3" and a.lsfx_tree == [4, 8]
    assert p.parse_args(["--no-lsfx"]).lsfx == ""
    lz = tuple(int(x) for x in a.lsfx.split(","))                  # bench_honest's name for the lsfx arm
    assert pred_stack.DEFAULT_ARM_NAME == "ext_k{}_D{}_T15_lsfx{}".format(*a.lsfx_tree, "_".join(map(str, lz)))
    assert pred_stack.LOOKUP_EXT_NAME == "ext_k{}_D{}_T{}_l{}".format(*drafter_glue.LOOKUP_EXT)



def test_rewind_clears_the_evicted_views_harvested_tail_cpu():
    """rewind_to (without keep_view) clears ev_blocks' dynamic part (_ev_dyn_update's harvest), like ws_blocks: the
    review found a later arm's first draft round reading blocks harvested by the previous arm. Static and
    generated-token parts stay."""
    from types import SimpleNamespace
    z = lambda *s: torch.zeros(*s, dtype=torch.long)
    ev = torch.arange(2 * 2 * 10, dtype=torch.int32).view(2, 2, 10)
    d = SimpleNamespace(step_i=torch.tensor([9]), length=torch.tensor([109]), position=torch.tensor([109]),
                        token=z(1, 1), recent=z(3), out=z(32), out2=z(32), marg=torch.zeros(32),
                        ws_blocks=z(2, 2, 4), ema_scores=torch.zeros(2, 2, 8), lse_tail=torch.zeros(2, 2),
                        v_tail=torch.zeros(2, 2, 4), draft_view="evict", ev_blocks=ev.clone(), ev_dyn=2, ev_ns=4,
                        ev_ngen=2)
    FastSpecDecoder.rewind_to(d, 0, 5)
    assert torch.equal(d.ev_blocks[:, :, :6], ev[:, :, :6]) and (d.ev_blocks[:, :, 6:] == -1).all()
    d.ev_blocks = ev.clone()
    d.step_i.fill_(9)
    FastSpecDecoder.rewind_to(d, 0, 5, keep_view=True)
    assert torch.equal(d.ev_blocks, ev)
