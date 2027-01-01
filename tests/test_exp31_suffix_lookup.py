"""Exp 31 hit-gated suffix lookup (suffix_lookup.py): index / query / copy against a brute-force oracle (CPU), the
Triton query+assemble and commit kernels against the references (CUDA), and lossless decoding with the gated round
(H100: wg PATHS verify)."""
import random

import pytest
import torch

from experiments.exp_31_fast_spec import suffix_lookup as S
from experiments.exp_31_fast_spec.lookup_gate_sim import periodic_copy

CUDA = torch.cuda.is_available()
H100 = CUDA and torch.cuda.get_device_capability() == (9, 0)


def _seq(rng, n, vocab=12):
    """Random tokens with planted repeats (copies of earlier spans, some overlapping the end)."""
    s = [rng.randrange(vocab) for _ in range(8)]
    while len(s) < n:
        if rng.random() < 0.3 and len(s) > 4:
            a = rng.randrange(len(s) - 2)
            ln = rng.randrange(2, 40)
            for i in range(ln):                                        # may run into its own copy (periodic)
                s.append(s[a + i])
        else:
            s.append(rng.randrange(vocab))
    return s[:n]


def _index(seq, n_prompt, chunks, rng, dev="cpu", bits=22):
    """Index seq[:n_prompt] as the prompt, then commit the rest in random chunks (commit_ref)."""
    sfx = S.SuffixIndex(len(seq) + 64, dev, bits=bits)
    sfx.append(torch.tensor(seq[:n_prompt]), 0)
    p = n_prompt
    while p < len(seq) and chunks:
        c = min(rng.randrange(1, 17), len(seq) - p)
        S.commit_ref(sfx, p, seq[p:p + c])
        p += c
    return sfx, p


@pytest.mark.parametrize("seed", range(4))
def test_query_matches_brute_force_cpu(seed):
    """At every root P: (order, e) of the index = the oracle's highest order with an earlier occurrence and its most
    recent end; the copy is the oracle's periodic copy (== lookup_gate_sim.periodic_copy)."""
    rng = random.Random(seed)
    seq = _seq(rng, 420)
    n_prompt = 150
    sfx = S.SuffixIndex(len(seq) + 64, "cpu")
    sfx.append(torch.tensor(seq[:n_prompt]), 0)
    P = n_prompt
    hits = 0
    while P < len(seq) - 1:
        root = seq[P]
        k, e = S.query_ref(sfx.ctx.tolist(), P, root, sfx.tabs, sfx.bits)
        assert (k, e) == S.brute_longest(seq[:P + 1]), P
        if k:
            hits += 1
            assert S.copy_ref(seq[:P + 1], e, 7) == periodic_copy(seq[:P + 1], e, 7)
        c = min(rng.randrange(1, 17), len(seq) - P)                    # commit root + accepted rows
        S.commit_ref(sfx, P, seq[P:P + c])
        P += c
    assert hits > 10


def test_boundary_cases_cpu():
    """Context shorter than an order; match ending right before the root (period 1 copy); match at the very start;
    no match."""
    bits = 22
    cases = [
        ([5], (0, -1)),                                                # P = 0: nothing earlier
        ([5, 5], (0, -1)),                                             # order 2 needs an earlier (5, 5)
        ([5, 5, 5], (2, 1)),                                           # (5, 5) ends at 1; copy = 5, 5, ... (period 1)
        ([1, 2, 3, 9, 1, 2, 3], (3, 2)),                               # occurrence at the start: e = k - 1
        ([1, 2, 3, 4], (0, -1)),
    ]
    for seq, want in cases:
        sfx = S.SuffixIndex(64, "cpu", bits=bits)
        P = len(seq) - 1
        if P:
            sfx.append(torch.tensor(seq[:P]), 0)
        got = S.query_ref(sfx.ctx.tolist(), P, seq[P], sfx.tabs, bits)
        assert got == want == S.brute_longest(seq), seq
    seq = [5, 5, 5]
    assert S.copy_ref(seq, 1, 4) == [5, 5, 5, 5]                       # period P - e = 1: the root repeated
    seq = [7, 8, 9, 7, 8]
    assert S.brute_longest(seq) == (2, 1) and S.copy_ref(seq, 1, 5) == [9, 7, 8, 9, 7]


def test_reset_rebuilds_the_append_state_cpu():
    rng = random.Random(1)
    seq = _seq(rng, 300)
    sfx, _ = _index(seq, 120, True, rng)
    sfx.n0 = 120
    sfx.reset()
    ref = S.SuffixIndex(len(seq) + 64, "cpu")
    ref.append(torch.tensor(seq[:120]), 0)
    assert torch.equal(sfx.tabs, ref.tabs) and torch.equal(sfx.ctx[:120], ref.ctx[:120])


def test_truncate_is_a_fresh_index_of_the_kept_slots_cpu():
    """truncate(n) (generate's EOS / max_tokens cut) leaves exactly the index of ctx[:n]: no window ending at a
    dropped slot, and the older occurrences a dropped window had shadowed are back. The reset point stays unless it
    lies past n."""
    rng = random.Random(3)
    seq = _seq(rng, 400)
    for n in (399, 260, 150, 120, 37, 0):
        sfx, p = _index(seq, 120, True, rng)
        assert p == 400
        sfx.truncate(n)
        ref = S.SuffixIndex(len(seq) + 64, "cpu")
        if n:
            ref.append(torch.tensor(seq[:n]), 0)
        assert torch.equal(sfx.tabs, ref.tabs), n
        assert sfx.n0 == min(120, n)


def test_online_commits_equal_one_bulk_append_cpu():
    """Commits in increasing slot (latest end wins) leave the same tables as indexing the whole sequence at once."""
    rng = random.Random(2)
    seq = _seq(rng, 333)
    sfx, p = _index(seq, 100, True, rng)
    ref = S.SuffixIndex(len(seq) + 64, "cpu")
    ref.append(torch.tensor(seq[:p]), 0)
    assert torch.equal(sfx.tabs, ref.tabs)


class _Dec:
    def __init__(self, length, token, dev):
        self.length = torch.tensor([length], dtype=torch.long, device=dev)
        self.token = torch.tensor([[token]], dtype=torch.long, device=dev)


def _subtrees(rng, dev):
    """Random ancestor-closed drafter subtrees for copy lengths 0 / 3 / 5 (parents 1-based, 0 = root)."""
    out = {}
    for nc in (0, 3, 5):
        td = 15 - nc
        par = [0] + [rng.randrange(0, i + 1) for i in range(1, td)]
        tok = [rng.randrange(1000) for _ in range(td)]
        out[nc] = (tok, par)
    dz = lambda x: torch.tensor(x + [0] * (15 - len(x)), dtype=torch.long, device=dev)
    return out, {nc: (dz(t), dz(p)) for nc, (t, p) in out.items()}


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("seed", range(3))
def test_prep_kernel_matches_reference_cuda(seed):
    """_lsfx_prep_kernel: (copy length, order, e) and the 16-row tree == query_ref + gate_ref + copy_ref +
    assemble_ref at every root of a sequence committed online by the commit kernel's reference."""
    rng = random.Random(seed)
    seq = _seq(rng, 360)
    gate = (6, 5, 2, 3)
    sfx = S.SuffixIndex(len(seq) + 64, "cuda", bits=16)               # small tables: cheap host copies
    sfx.append(torch.tensor(seq[:120]), 0)
    atok, apar, info = (torch.zeros(n, dtype=torch.long, device="cuda") for n in (16, 16, 3))
    P, seen = 120, set()
    while P < len(seq) - 1:
        dref, dbuf = _subtrees(rng, "cuda")
        S.lsfx_prep(sfx, _Dec(P, seq[P], "cuda"), atok, apar, info, dbuf[5], dbuf[3], dbuf[0], gate)
        k, e = S.query_ref(sfx.ctx.tolist(), P, seq[P], sfx.tabs.cpu(), sfx.bits)   # same tables, any collision
        nc = S.gate_ref(k, *gate)
        seen.add(nc)
        copy = S.copy_ref(seq[:P + 1], e, nc) if nc else []
        toks, pars = S.assemble_ref(seq[P], dref, copy, nc)
        assert info.tolist() == [nc, k, e], P
        assert atok.tolist() == toks and apar.tolist() == pars, P
        c = min(rng.randrange(1, 17), len(seq) - P)
        S.commit_ref(sfx, P, seq[P:P + c])
        P += c
    assert seen == {0, 3, 5}


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("seed", range(3))
def test_commit_kernel_matches_reference_cuda(seed):
    """_sfx_commit_kernel (root + accepted path rows of a 16-row tree, length already advanced) == commit_ref:
    same context slots and tables, including keys repeated inside one commit (the latest slot wins)."""
    rng = random.Random(seed)
    seq = _seq(rng, 400, vocab=5)                                      # small vocab: repeated keys within a commit

    class _Buf:
        t = 16
        toks = torch.zeros(16, dtype=torch.long, device="cuda")
        path = torch.zeros(16, dtype=torch.long, device="cuda")
        nacc = torch.zeros(1, dtype=torch.long, device="cuda")

    gpu = S.SuffixIndex(len(seq) + 64, "cuda", bits=16)
    ref = S.SuffixIndex(len(seq) + 64, "cpu", bits=16)
    for x in (gpu, ref):
        x.append(torch.tensor(seq[:100]), 0)
    P = 100
    while P < len(seq) - 16:
        n = rng.randrange(1, 17)
        rows = seq[P:P + n]
        perm = list(range(16))
        rng.shuffle(perm)                                              # rows sit at arbitrary tree nodes
        node = [0] + [x for x in perm if x][:n - 1]
        toks = [rng.randrange(9) for _ in range(16)]
        for d, nd in enumerate(node):
            toks[nd] = rows[d]
        _Buf.toks.copy_(torch.tensor(toks))
        _Buf.path.copy_(torch.tensor(node + [0] * (16 - n)))
        _Buf.nacc.fill_(n)
        S.sfx_commit(gpu, _Dec(P + n, 0, "cuda"), _Buf)
        S.commit_ref(ref, P, rows)
        P += n
    assert torch.equal(gpu.ctx.cpu()[:P], ref.ctx[:P])
    assert torch.equal(gpu.tabs.cpu(), ref.tabs)


# --------------------------------------------------------------------------------------- end to end (H100 only)
def _tiny_sfx_decoder(seed=0, max_new=160):
    from transformers import LlamaConfig, LlamaForCausalLM
    from bigger_bird.runtime.fp8 import install_fp8
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    g = torch.Generator(device="cpu").manual_seed(seed)
    unit = torch.randint(0, 256, (41,), generator=g)
    ids = torch.cat([torch.randint(0, 256, (1, 1200), generator=g), unit.repeat(8)[None]], 1).cuda()
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=max_new, gammas=(7, 11), k_ws=2, sink=128, window=128,
                                          rb=64, backend="triton", read_kernel="wg", suffix_lookup=True)
    return dec, int(dec.token), int(ids[0, -2]), int(ids[0, -1])


def _oracle(plain, dev, seed):
    from tests.test_exp31_ext_hook import _OracleTreeDrafter

    class _SelDrafter(_OracleTreeDrafter):
        def select(self, k, depth, total):                             # node prefixes are ancestor-closed
            return self.tree(k, depth, total)[:2]
    return _SelDrafter(plain, dev, seed=seed)


@pytest.mark.skipif(not H100, reason="Hopper sm_90 required (wg PATHS read)")
@pytest.mark.parametrize("seed", [0, 1])
def test_gated_suffix_rounds_match_plain_cuda(seed, monkeypatch):
    """ext rounds with lsfx emit the plain tokens (eager and graph), the copy branch fires in both gate modes, and
    reset_lookup restores the index."""
    dec, first, p2, p1 = _tiny_sfx_decoder(seed)
    tabs0 = dec.sfx.tabs.clone()
    plain, _ = dec.generate(120, gamma=0, graph=False)
    rt = _oracle(plain, dec.dev, seed)
    dec.attach_drafter(rt, tap_layers=(0, 1))
    seen = []
    real = S.lsfx_prep

    def rec(*a, **k):
        real(*a, **k)
        seen.append(int(a[4][0]))
    for graph in (False, True):
        if not graph:
            monkeypatch.setattr(S, "lsfx_prep", rec)
        else:
            monkeypatch.setattr(S, "lsfx_prep", real)
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        assert torch.equal(dec.sfx.tabs, tabs0)
        rt.n.zero_()
        toks, info = dec.generate(120, ext=(4, 6, 15, 0), lsfx=(6, 5, 2, 3), graph=graph)
        assert toks == plain, f"graph={graph}"
    assert {0, 3, 5} & set(seen) and max(seen) == 5, seen


@pytest.mark.skipif(not H100, reason="Hopper sm_90 required (wg PATHS read)")
def test_gated_suffix_stop_inside_a_round_cuda():
    """EOS / max_tokens inside a gated round: the output is the plain prefix, and a following generate continues
    the plain sequence."""
    dec, first, p2, p1 = _tiny_sfx_decoder(0)
    plain, _ = dec.generate(150, gamma=0, graph=False)
    rt = _oracle(plain, dec.dev, 0)
    dec.attach_drafter(rt, tap_layers=(0, 1))
    eos = plain[61]
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    rt.n.zero_()
    toks, _ = dec.generate(150, eos=(eos,), ext=(4, 6, 15, 0), lsfx=(6, 5, 2, 3))
    assert toks == plain[:plain.index(eos) + 1]
    more, _ = dec.generate(40, ext=(4, 6, 15, 0), lsfx=(6, 5, 2, 3))
    assert more == plain[len(toks):len(toks) + 40]
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    rt.n.zero_()
    toks, _ = dec.generate(37, ext=(4, 6, 15, 0), lsfx=(6, 5, 2, 3))
    assert toks == plain[:37]


def _fresh_tabs(sfx, n):
    ref = S.SuffixIndex(sfx.ctx.shape[0], sfx.ctx.device, bits=sfx.bits)
    ref.append(sfx.ctx[:n].clone(), 0)
    return ref.tabs


@pytest.mark.skipif(not H100, reason="Hopper sm_90 required (wg PATHS read)")
def test_gated_suffix_multi_turn_after_a_stop_inside_a_round_cuda():
    """Multi-turn with lsfx: an EOS inside a gated round, extend() a follow-up turn, generate again. Both turns are
    the plain decoder's, and the suffix index after the cut and after the extend equals a fresh index of the kept
    slots (review #11: the cut left the dropped rows' windows in the tables; draft side only, but they shadowed
    older valid occurrences)."""
    ext, lz = (4, 6, 15, 0), (6, 5, 2, 3)
    ref, first, p2, p1 = _tiny_sfx_decoder(0)
    plain, _ = ref.generate(150, gamma=0, graph=False)
    dec, *_ = _tiny_sfx_decoder(0)
    rt = _oracle(plain, dec.dev, 0)
    dec.attach_drafter(rt, tap_layers=(0, 1))

    def turn1(eos):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        rt.n.zero_()
        return dec.generate(150, eos=(eos,), ext=ext, lsfx=lz)

    # the tiny random model's output repeats one token or a short loop, so few tokens are new: try each first
    # occurrence as the EOS, from the first token on (i < 130: the oracle's 214-slot truth buffer holds turn 1, the
    # fed turn and turn 2). A stop at i = 0 is still inside the first round when the round emits more rows.
    firsts = [i for i in range(0, 130) if plain.index(plain[i]) == i]
    tried = []
    for i in firsts:
        toks, info = turn1(plain[i])
        assert toks == plain[:i + 1], (i, len(toks))
        tried.append((i, info["emitted"]))
        if info["emitted"] > len(toks):
            break
    else:
        pytest.fail(f"no EOS inside a round: (eos index, emitted) {tried}")
    eos, X = plain[i], plain[10:33]                                    # the turn repeats earlier output: hits
    ref.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    assert ref.generate(150, eos=(eos,), gamma=0, graph=False)[0] == plain[:i + 1]
    ref_pend = ref.extend([eos] + X)
    want, _ = ref.generate(40, gamma=0, graph=False)
    truth = plain[:i + 1] + [eos] + X + want                           # the oracle's row n = the n-th fed / emitted id
    with torch.inference_mode():
        rt.truth[:len(truth)].copy_(torch.tensor(truth, device=dec.dev))
    toks, info = turn1(eos)
    assert toks == plain[:i + 1] and info["emitted"] > len(toks), (i, len(toks), info["emitted"])
    assert torch.equal(dec.sfx.tabs, _fresh_tabs(dec.sfx, int(dec.length))), "after the cut"
    assert dec.extend([eos] + X) == ref_pend
    assert torch.equal(dec.sfx.tabs, _fresh_tabs(dec.sfx, int(dec.length))), "after extend"
    got, info = dec.generate(40, ext=ext, lsfx=lz)
    bad = next((j for j, (x, y) in enumerate(zip(got, want)) if x != y), None)
    assert got == want, (i, bad, got[:12], want[:12])
    assert max(info["accepted"]) >= 2, info["accepted"]
