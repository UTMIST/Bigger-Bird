"""Exp 31: PATHS tree verify at 128K..1M lengths, with the drafter's tree shapes and the production call (no harvest,
no LSE): row i of the tree verify == the one-token plain step on node i's root chain laid out as committed context,
bit for bit, for wg_read and wg_read_v2 (whichever build WG_V2_FAST selects). This is the kernel-level half of the
external-drafter losslessness (exp 33's k4 D8 T12 + lookup 3 trees have up to ~13 leaves; self-draft trees ~4).
H100 only."""
import random

import pytest
import torch

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
h100 = pytest.mark.skipif(not H100, reason="Hopper sm_90 required")
HK, H, D = 8, 32, 128


def _trees():
    rng = random.Random(7)
    out = {"star16": [-1] + [0] * 15, "chain16": [-1] + list(range(15))}
    # exp 33 k4 beam trees: 4 root children, then children of the best beams; + a 3-token lookup chain under the root
    for s in range(3):
        par = [-1, 0, 0, 0, 0]
        while len(par) < 13:
            par.append(rng.randrange(1, len(par)))
        par += [0, 13, 14]
        out[f"k4_lookup3_{s}"] = par
    for s in range(3):
        out[f"rand16_{s}"] = [-1] + [rng.randrange(i) for i in range(1, 16)]
    return out


TREES = _trees()


def _cache(cap, n, seed):
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    g = torch.Generator(device="cuda").manual_seed(seed)
    quant = TurboQuantizer(D, 4, "cuda", seed=0)
    kc = torch.randint(0, 256, (HK, cap, D // 2), generator=g, dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 256, (HK, cap, D // 2), generator=g, dtype=torch.uint8, device="cuda")
    kn = (torch.rand(HK, cap, generator=g, device="cuda") * 3 + 1).half()
    vn = (torch.rand(HK, cap, generator=g, device="cuda") * 3 + 1).half()
    kc[:, n:], vc[:, n:] = 255, 255
    kn[:, n:], vn[:, n:] = float("nan"), float("nan")
    return quant, kc, kn, vc, vn


def _l0s():
    from experiments.exp_31_fast_spec.wg_read_v2 import plan
    out = {"128k": 131072 + 37, "1m": 1048576 - 1100 + 37}
    cap = 1048576 + 64
    _, split_len = plan(cap, HK, torch.device("cuda"))
    out["1m_split_straddle"] = (1048576 // split_len - 1) * split_len - 7
    out["1m_tile_straddle"] = 1048576 - 2048 + 60
    return out


@h100
@pytest.mark.parametrize("mod", ["wg_read", "wg_read_v2"])
@pytest.mark.parametrize("where", ["128k", "1m", "1m_split_straddle", "1m_tile_straddle"])
def test_paths_rows_equal_committed_chain_long(mod, where):
    import importlib
    from experiments.exp_31_fast_spec.fast_spec import tree_paths
    k = importlib.import_module(f"experiments.exp_31_fast_spec.{mod}")
    l0 = _l0s()[where]
    cap = l0 + 64
    quant, kc, kn, vc, vn = _cache(cap, l0 + 16, seed=l0 % 1000)
    rot = quant.rot.float().contiguous()
    scale = D ** -0.5
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    bad = []
    for name, parents in TREES.items():
        t = len(parents)
        q = torch.randn(t, H, D, generator=torch.Generator().manual_seed(t)).cuda().bfloat16()
        pi = tree_paths(torch.tensor(parents, device="cuda"))[0]
        assert torch.equal(pi.cpu(), k.paths_from_parents(parents))
        out = k.wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, paths=pi)
        region = [x[:, l0:l0 + t].clone() for x in (kc, kn, vc, vn)]
        for i in range(t):
            chain, j = [], i
            while j >= 0:
                chain.append(j)
                j = parents[j]
            chain.reverse()
            for x, r in zip((kc, kn, vc, vn), region):                  # lay the chain out as committed context
                x[:, l0:l0 + len(chain)] = r[:, chain]
            li = torch.tensor([l0 + len(chain) - 1], dtype=torch.int64, device="cuda")
            o1 = k.wg_causal_decode(q[i:i + 1], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=li)
            for x, r in zip((kc, kn, vc, vn), region):
                x[:, l0:l0 + t] = r
            if not torch.equal(out[i], o1[0]):
                bad.append((name, i, float((out[i].float() - o1[0].float()).abs().max())))
    assert not bad, f"{mod}@{where}: {len(bad)} rows differ from their committed-chain step: {bad[:8]}"
