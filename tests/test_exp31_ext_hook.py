"""Exp 31 hook for an external tree drafter (exp 33): graph-safe PATHS layout, greedy tree acceptance, and an
end-to-end CUDA check that rounds driven by a fake drafter emit exactly the plain greedy tokens."""
import random

import pytest
import torch

from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder, tree_paths


def _random_parents(rng, t):
    return [-1] + [rng.randrange(i) for i in range(1, t)]


@pytest.mark.parametrize("seed", range(40))
def test_tree_paths_matches_paths_from_parents_cpu(seed):
    from experiments.exp_31_fast_spec.wg_read import paths_from_parents
    rng = random.Random(seed)
    t = rng.choice([1, 2, 5, 9, 16])
    parents = _random_parents(rng, t) if seed % 5 else list(range(-1, t - 1))      # every 5th: a chain
    pi, depth, anc = tree_paths(torch.tensor(parents))
    assert pi.tolist() == paths_from_parents(parents).tolist()
    for i in range(t):
        chain, j = set(), i
        while j >= 0:
            chain.add(j)
            j = parents[j]
        assert set(torch.nonzero(anc[i]).view(-1).tolist()) == chain
        assert int(depth[i]) == len(chain) - 1


@pytest.mark.parametrize("seed", range(30))
def test_accept_tree_takes_deepest_correct_path_cpu(seed):
    rng = random.Random(100 + seed)
    t = rng.choice([2, 6, 16])
    parents = _random_parents(rng, t)
    truth = [rng.randrange(5) for _ in range(t + 1)]                 # greedy token after depth d: truth[d + 1]
    depth = [0] * t
    for i in range(1, t):
        depth[i] = depth[parents[i]] + 1
    toks = [truth[0]] + [truth[depth[i]] if rng.random() < 0.6 else 9 for i in range(1, t)]
    pred = [truth[depth[i] + 1] for i in range(t)]                   # target prediction after node i (on-path)
    ok = [True] * t
    for i in range(1, t):
        ok[i] = ok[parents[i]] and toks[i] == pred[parents[i]]
    best = max(range(t), key=lambda i: (depth[i] if ok[i] else -1, -i))
    pi, dep, anc = tree_paths(torch.tensor(parents))
    a, path = FastSpecDecoder.accept_tree(torch.tensor(toks), torch.tensor(parents), torch.tensor(pred), dep, anc)
    assert int(a) == depth[best]
    chain, j = [], best
    while j >= 0:
        chain.append(j)
        j = parents[j]
    assert path[:int(a) + 1].tolist() == chain[::-1]


class _OracleTreeDrafter:
    """Fake exp 33 DraftRuntime: knows the plain continuation and proposes a tree mixing it with wrong tokens, so
    accepted paths have varied depths and sit at varied node indices (exercising the K / V compaction)."""

    def __init__(self, truth, dev, seed=0):
        self.truth = torch.tensor(truth + [0] * 64, device=dev)
        self.n = torch.zeros(1, dtype=torch.long, device=dev)            # tokens emitted so far
        self.last = torch.zeros(1, 4, device=dev)
        self.Kc = torch.zeros(1, device=dev)
        self.Vc = torch.zeros(1, device=dev)
        self.slot_pos = torch.zeros(1, dtype=torch.long, device=dev)
        rng = random.Random(seed)
        self.parents = torch.tensor([rng.randrange(i) for i in range(1, 16)], device=dev)    # node 1..15
        dep = [0] * 16
        for i in range(1, 16):
            dep[i] = dep[int(self.parents[i - 1])] + 1
        self.dep = torch.tensor(dep[1:], device=dev)
        self.wrong = torch.tensor([rng.random() < 0.3 for _ in range(15)], device=dev)
        self.advanced = []

    def tree(self, k, depth, total):
        tok = self.truth.index_select(0, self.n + self.dep - 1)
        tok = torch.where(self.wrong, (tok + 1) % 256, tok)              # tiny vocab: 256
        return tok[:total], self.parents[:total], self.dep[:total]       # a node prefix is ancestor-closed

    def advance(self, taps, ids_next, valid):
        self.n.add_(valid)
        self.last.copy_(taps[:1, 0, :4].float())
        if self.record:
            self.advanced.append((ids_next[:int(valid)].tolist(), tuple(taps.shape)))

    record = False


H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
h100 = pytest.mark.skipif(not H100, reason="Hopper sm_90 required (wg PATHS read)")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_move_seq_applies_moves_in_order():
    from experiments.exp_31_fast_spec.verify_kernel import kv_move_seq
    L, hk, cap = 3, 2, 40
    kc = [torch.randint(0, 256, (hk, cap, 64), dtype=torch.uint8, device="cuda") for _ in range(L)]
    vc = [torch.randint(0, 256, (hk, cap, 64), dtype=torch.uint8, device="cuda") for _ in range(L)]
    kn = [torch.randn(hk, cap, device="cuda").half() for _ in range(L)]
    vn = [torch.randn(hk, cap, device="cuda").half() for _ in range(L)]
    ref = [[x.clone() for x in xs] for xs in (kc, kn, vc, vn)]
    moves = [(25, 21), (21, 22), (30, 23), (24, 24)]                  # the second reads the first's destination
    mk = lambda xs: torch.tensor([x.data_ptr() for x in xs], dtype=torch.int64, device="cuda")
    src = torch.tensor([a for a, _ in moves], device="cuda")
    dst = torch.tensor([b for _, b in moves], device="cuda")
    kv_move_seq((mk(kc), mk(kn), mk(vc), mk(vn)), kc[0], kn[0], src, dst, L)
    for xs, rs in zip((kc, kn, vc, vn), ref):
        for x, r in zip(xs, rs):
            for a, b in moves:
                r[:, b] = r[:, a]
            assert torch.equal(x, r)


def _tiny_wg_decoder(seed=0, max_new=96):
    from transformers import LlamaConfig, LlamaForCausalLM
    from modal_rd.fp8 import install_fp8
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, 256, (1, 1500 + 37 * seed), generator=g).cuda()
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=max_new, gammas=(7, 11), k_ws=2, sink=128, window=128,
                                          rb=64, backend="triton", read_kernel="wg")
    return dec, int(dec.token), int(ids[0, -2]), int(ids[0, -1])


@h100
@pytest.mark.parametrize("seed,fused,ext", [(0, True, (4, 6, 15)), (1, True, (4, 6, 15)), (0, False, (4, 6, 15)),
                                            (0, True, (4, 8, 12, 3)), (1, False, (4, 8, 12, 3))])
def test_external_tree_rounds_match_plain_cuda(seed, fused, ext):
    """ext rounds (fused Triton or torch bookkeeping, with / without the lookup branch) emit the plain tokens."""
    dec, first, p2, p1 = _tiny_wg_decoder(seed)
    plain, _ = dec.generate(64, gamma=0, graph=False)
    rt = _OracleTreeDrafter(plain, dec.dev, seed=seed)
    dec.attach_drafter(rt, tap_layers=(0, 1))
    dec.ext_fused = fused
    for graph in (False, True):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        rt.n.zero_()
        toks, info = dec.generate(64, ext=ext, graph=graph)
        assert toks == plain, f"graph={graph}"
        assert max(info["accepted"]) >= 2, info["accepted"]
        assert int(rt.n) >= 64


@h100
def test_fused_and_torch_ext_rounds_leave_identical_state_cuda():
    """Same rounds with fused vs torch bookkeeping: identical tokens, acceptance log, counters, lookup tables."""
    dec, first, p2, p1 = _tiny_wg_decoder(0)
    plain, _ = dec.generate(64, gamma=0, graph=False)
    rt = _OracleTreeDrafter(plain, dec.dev, seed=0)
    dec.attach_drafter(rt, tap_layers=(0, 1))
    res = []
    for fused in (False, True):
        dec.ext_fused = fused
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        rt.n.zero_()
        toks, info = dec.generate(48, ext=(4, 8, 12, 3), graph=True)
        res.append((toks, info["accepted"], dec.length.item(), dec.recent.tolist(),
                    [t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next)]))
    (t0, a0, l0, r0, tb0), (t1, a1, l1, r1, tb1) = res
    assert t0 == t1 == plain[:48] and a0 == a1 and l0 == l1 and r0 == r1
    assert all(torch.equal(x, y) for x, y in zip(tb0, tb1))


@h100
def test_extend_advances_the_attached_drafter_cuda():
    """extend() with a drafter attached runs tapped chunks and advances it on (fed ids, next id) rows; the next
    turn's ext rounds still emit the plain continuation, and the stop rewinds the drafter's row count."""
    dec, first, p2, p1 = _tiny_wg_decoder(0, max_new=160)
    turn1, _ = dec.generate(20, gamma=0, graph=False)
    s1 = int(dec.step_i)
    ids = [int(x) for x in torch.randint(0, 256, (37,), generator=torch.Generator().manual_seed(3))]
    pend = dec.extend(ids)
    turn2, _ = dec.generate(40, gamma=0, graph=False)
    rt = _OracleTreeDrafter(turn2, dec.dev, seed=1)
    dec.attach_drafter(rt, tap_layers=(0, 1))
    dec.rewind_to(s1, turn1[-1], prev2=turn1[-3], prev1=turn1[-2], reset_lookup=True)
    rt.record = True
    assert dec.extend(ids) == pend
    rows = [x for nxt, _ in rt.advanced for x in nxt]
    assert rows == ids[1:] + [pend] and all(sh[1:] == (2, 1024) for _, sh in rt.advanced)
    rt.record = False
    rt.n.zero_()
    eos = {turn2[30]}
    toks, info = dec.generate(40, eos=eos, ext=(4, 8, 12, 3), graph=True)
    cut = turn2.index(turn2[30]) + 1
    assert toks == turn2[:cut]
    assert int(rt.n) == cut                                             # rows past the stop are dropped


@h100
def test_verify_tree_taps_are_the_layer_inputs_cuda():
    """A chain 'tree' verify equals the plain multi-row verify, and its taps are the hidden states entering the
    tapped layers (layer 0's input is the embedding)."""
    with torch.inference_mode():                                     # decoder buffers are inference tensors
        _taps_check()


def _taps_check():
    dec, first, p2, p1 = _tiny_wg_decoder(0)
    toks = torch.tensor([first, 5, 7, 9], device="cuda")
    parents = torch.tensor([-1, 0, 1, 2], device="cuda")
    saved = dec._save()
    pred_chain = dec._forward(toks, is_draft=False)
    dec._restore(saved)
    pred, taps, depth, _ = dec.verify_tree(toks, parents, taps=(0, 1))
    assert torch.equal(pred, pred_chain) and depth.tolist() == [0, 1, 2, 3]
    assert taps.shape == (4, 2, 1024)
    assert torch.equal(taps[:, 0], dec.model.model.embed_tokens(toks))


@h100
def test_warm_extend_leaves_state_and_output_unchanged_cuda():
    dec, first, p2, p1 = _tiny_wg_decoder(0)
    ref, _ = dec.generate(24, gamma=0, graph=False)
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    before = [x.clone() for x in dec._state()]
    dec.warm_extend()
    assert all(torch.equal(x, y) for x, y in zip(dec._state(), before))
    toks, _ = dec.generate(24, gamma=0, graph=False)
    assert toks == ref


class _LastRowDrafter(_OracleTreeDrafter):
    """Like DraftRuntime: `last` = the last valid row's state (here: its layer-0 tap, the input token's embedding)."""

    def advance(self, taps, ids_next, valid):
        self.n.add_(valid)
        self.last.copy_(taps.index_select(0, valid - 1)[:, 0, :4].float())


def test_rewind_drafter_redoes_the_last_round_cpu():
    """_rewind_drafter undoes the whole last round's advance and re-advances its first n_acc - drop rows."""
    from types import SimpleNamespace
    calls = []
    rt = SimpleNamespace(n=torch.tensor([50]), advance=lambda tp, ids, v: calls.append((tp.clone(), ids.tolist(),
                                                                                        v.tolist())))
    taps = torch.arange(16 * 2 * 3, dtype=torch.float32).view(16, 2, 3)
    emit = torch.arange(100, 116)
    dec = SimpleNamespace(_rt=rt, dev=torch.device("cpu"), _ext_last={16: (taps, emit, torch.tensor([6]))})
    FastSpecDecoder._rewind_drafter(dec, 16, 2)
    assert int(rt.n) == 44 and len(calls) == 1
    tp, ids, v = calls[0]
    assert torch.equal(tp, taps[:4]) and ids == [100, 101, 102, 103] and v == [4]
    with pytest.raises(RuntimeError):
        FastSpecDecoder._rewind_drafter(dec, 16, 6)


@h100
def test_stop_inside_a_round_leaves_the_drafter_at_the_cut_cuda():
    """max_tokens / EOS inside a round: the drafter's row count AND its last state are those of the cut (the review
    found `last` left at a dropped row: only n was rewound)."""
    dec, first, p2, p1 = _tiny_wg_decoder(0)
    plain, _ = dec.generate(64, gamma=0, graph=False)
    rt = _LastRowDrafter(plain, dec.dev, seed=0)
    dec.attach_drafter(rt, tap_layers=(0, 1))
    emb = dec.model.model.embed_tokens
    overshoot = 0
    for max_new, eos in ((37, ()), (23, ()), (64, {plain[29]})):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        rt.n.zero_()
        toks, info = dec.generate(max_new, eos=eos, ext=(4, 8, 12, 3), graph=True)
        cut = len(toks)
        assert toks == plain[:cut]
        overshoot += info["emitted"] > cut
        assert int(rt.n) == cut
        with torch.inference_mode():
            want = emb(torch.tensor([first if cut == 1 else toks[cut - 2]], device=dec.dev))[0, :4].float()
        assert torch.equal(rt.last[0], want), (max_new, eos, cut)
    assert overshoot >= 1                                              # some case did stop inside a round
