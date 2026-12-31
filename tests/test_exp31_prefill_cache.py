"""Exp 31 prefill cache (prefill_cache.py): a decoder built from a reloaded prefill is bit-identical to one built from a
fresh prefill (KV codes / norms, tables, evicted view, first token) and decodes the same tokens; the key separates
prompts, sets and attention installs."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
from experiments.exp_31_fast_spec.prefill_cache import PrefillCache

HIER = dict(gamma=7, n_dfwd=2, hier_k=4)


def _tiny(device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    return LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()


def _prompt(n, device="cpu"):
    g = torch.Generator().manual_seed(1)
    unit = torch.randint(0, 256, (37,), generator=g)
    return unit.repeat(n // 37 + 1)[:n].view(1, -1).to(device)


def _state(dec, n):
    kv = [torch.stack([x[:, :n].float() for x in xs]) for xs in (dec.kc, dec.kn, dec.vc, dec.vn)]
    st = [x.clone() for x in dec._state()]
    return kv, st, (dec.ev_blocks.clone() if getattr(dec, "ev_blocks", None) is not None else None)


def _equal(a, b):
    (kva, sta, eva), (kvb, stb, evb) = a, b
    assert all(torch.equal(x, y) for x, y in zip(kva, kvb)), "KV differs"
    bad = [i for i, (x, y) in enumerate(zip(sta, stb)) if not torch.equal(x, y)]
    assert not bad, f"decoder state differs at _state() items {bad}"
    assert (eva is None) == (evb is None) and (eva is None or torch.equal(eva, evb)), "evicted view differs"


def _check(kw, tmp_path, device="cpu"):
    m = _tiny(device)
    ids = _prompt(400, device)
    n = ids.shape[1]
    with torch.inference_mode():
        fresh, _ = FastSpecDecoder.from_prefill(m, ids, **kw)
        s_fresh = _state(fresh, n)
        first, p2, p1 = int(fresh.token), int(ids[0, -2]), int(ids[0, -1])
        plain_f, _ = fresh.generate(40, gamma=0, graph=False)
        pc = PrefillCache("test", root=tmp_path)
        miss, _ = FastSpecDecoder.from_prefill(m, ids, prefill_cache=pc, **kw)
        assert pc.last["hit"] is False and (tmp_path / "test" / pc.last["key"] / "meta.pt").exists()
        _equal(_state(miss, n), s_fresh)
        pc2 = PrefillCache("test", root=tmp_path)
        hit, _ = FastSpecDecoder.from_prefill(m, ids, prefill_cache=pc2, **kw)
        assert pc2.last["hit"] is True and pc2.last["key"] == pc.last["key"]
        _equal(_state(hit, n), s_fresh)
        plain_h, _ = hit.generate(40, gamma=0, graph=False)
        assert plain_h == plain_f
        for d in (fresh, hit):
            d.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        spec_f, info_f = fresh.generate(40, graph=False, **HIER)
        spec_h, info_h = hit.generate(40, graph=False, **HIER)
        assert spec_h == spec_f == plain_f and info_h["accepted"] == info_f["accepted"]
    return m, ids, pc


def test_reloaded_prefill_decodes_bit_identical_cpu(tmp_path):
    _check(dict(max_new=48, gammas=(7,), k_ws=2, sink=128, window=128, backend="torch"), tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_reloaded_prefill_evict_view_bit_identical_cuda(tmp_path):
    """The evicted draft view (index_evict from the cached queries) on the triton backend."""
    _check(dict(max_new=48, gammas=(7,), k_ws=2, sink=128, window=128, backend="triton", draft_view="evict",
                ev_keep=128, residual_tail=False, ev_gen=True), tmp_path, device="cuda")


def test_key_separates_prompts_sets_and_attention_cpu(tmp_path):
    m = _tiny()
    ids = _prompt(400)
    kw = dict(bits=4, position_offset=0, ev_obs=64)
    base = PrefillCache("bench", attn_tag=None, root=tmp_path).key(m, ids, **kw)
    assert base == PrefillCache("bench", attn_tag=None, root=tmp_path).key(m, ids, **kw)
    others = [PrefillCache("facts", root=tmp_path).key(m, ids, **kw),
              PrefillCache("bench", attn_tag={"arm": "vs", "keep": 1}, root=tmp_path).key(m, ids, **kw),
              PrefillCache("bench", root=tmp_path).key(m, ids[:, 1:], **kw),
              PrefillCache("bench", root=tmp_path).key(m, ids, bits=3, position_offset=0, ev_obs=64),
              PrefillCache("bench", root=tmp_path).key(m, ids, bits=4, position_offset=0, ev_obs=32)]
    assert len({base, *others}) == 1 + len(others)
    with torch.no_grad():                                               # different weights -> different key
        m.lm_head.weight[0, 0] += 1
    assert PrefillCache("bench", root=tmp_path).key(m, ids, **kw) != base


def _overlap(a, b, ns):
    """Mean fraction of b's selected blocks that a also selects (per layer and KV head)."""
    hits = tot = 0
    for la, lb in zip(a[:, :, :ns].tolist(), b[:, :, :ns].tolist()):
        for ha, hb in zip(la, lb):
            hits, tot = hits + len(set(ha) & set(hb)), tot + len(hb)
    return hits / tot


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seed,tail", [(0, 64), (1, 200), (2, 64)])
def test_extend_reindex_evict_matches_full_prompt_view_cuda(seed, tail):
    """drafter_glue prefills all but the prompt's tail and extend()s the tail: reindex_evict must give (nearly) the
    evicted draft view of a full-prompt prefill, scored by the prompt's true last rows, not one scored by queries
    `tail` tokens earlier (the self-draft arm's bias the review found). Not bit-equal: the tail's K / q come from the
    decode path (fused qkv / RoPE / quantize), so near-tied block scores can flip (draft side only). 3080, random tiny
    model: 0.88-0.94 overlap reindexed vs 0.09-0.28 stale."""
    m = _tiny("cuda")
    ids = torch.randint(0, 256, (1, 1500), generator=torch.Generator().manual_seed(seed)).cuda()
    kw = dict(gammas=(7,), k_ws=2, sink=128, window=128, backend="triton", draft_view="evict", ev_keep=256,
              residual_tail=False, ev_gen=True)
    with torch.inference_mode():
        full, _ = FastSpecDecoder.from_prefill(m, ids, 48, **kw)
        split, _ = FastSpecDecoder.from_prefill(m, ids[:, :-tail], 48 + tail, **kw)
        stale, ns0 = split.ev_blocks.clone(), split.ev_ns
        split.extend(ids[0, -tail:].tolist(), reindex_evict=True)
        assert (split.ev_ns, split.ev_g0, split.ev_ngen) == (full.ev_ns, full.ev_g0, full.ev_ngen)
        assert torch.equal(split.ev_blocks[:, :, full.ev_ns:], full.ev_blocks[:, :, full.ev_ns:])   # gen blocks
        assert int(split.length) == int(full.length)        # (pending token: decode-path vs prefill numerics)
        new, old = _overlap(split.ev_blocks, full.ev_blocks, full.ev_ns), _overlap(stale, full.ev_blocks,
                                                                                    min(ns0, full.ev_ns))
        assert new >= 0.8 and new > old + 0.4, (new, old)


def test_key_covers_the_prefill_kernels_cpu():
    """The prefill path's kernels are in the key's source hash (the review found bigger_bird_flash missing)."""
    from experiments.exp_31_fast_spec.prefill_cache import prefill_sources
    src = prefill_sources()
    for name in ("bigger_bird.attention.attention", "bigger_bird.attention.turbo_kv", "bigger_bird.runtime.fp8", "bigger_bird.kernels.bigger_bird_flash",
                 "bigger_bird.kernels.bigger_bird_flash_ref", "bigger_bird.kernels.turbo_decode", "bigger_bird.kernels.fp8_gemv"):
        assert src.get(name), name


def test_async_save_writes_in_background_and_reloads_cpu(tmp_path):
    """async_save: from_prefill returns before the disk write; flush() completes it and the entry reloads."""
    m = _tiny()
    ids = _prompt(300)
    kw = dict(max_new=16, gammas=(7,), k_ws=2, sink=128, window=128, backend="torch")
    with torch.inference_mode():
        pc = PrefillCache("test", root=tmp_path, async_save=True)
        a, _ = FastSpecDecoder.from_prefill(m, ids, prefill_cache=pc, **kw)
        pc.flush()
        assert (tmp_path / "test" / pc.last["key"] / "meta.pt").exists()
        pc2 = PrefillCache("test", root=tmp_path)
        b, _ = FastSpecDecoder.from_prefill(m, ids, prefill_cache=pc2, **kw)
        assert pc2.last["hit"] and int(a.token) == int(b.token)
        _equal(_state(a, ids.shape[1]), _state(b, ids.shape[1]))


def test_legacy_entries_migrate_to_the_new_key_cpu(tmp_path):
    """Entries saved while the key still hashed from_prefill (before the capacity fix) are found under their
    legacy key, renamed to the new key and loaded: no recompute."""
    m = _tiny()
    ids = _prompt(300)
    kw = dict(max_new=16, gammas=(7,), k_ws=2, sink=128, window=128, backend="torch")
    with torch.inference_mode():
        old = PrefillCache("test", root=tmp_path)
        real_key = old.key
        old.key = lambda *a, **k: (real_key(*a, **k), old._legacy[real_key(*a, **k)])[1]   # save as legacy
        a, _ = FastSpecDecoder.from_prefill(m, ids, prefill_cache=old, **kw)
        legacy = old.last["key"]
        assert (tmp_path / "test" / legacy / "meta.pt").exists()
        new = PrefillCache("test", root=tmp_path)
        b, _ = FastSpecDecoder.from_prefill(m, ids, prefill_cache=new, **kw)
        assert new.last["hit"] and new.last["key"] != legacy
        assert not (tmp_path / "test" / legacy).exists() and (tmp_path / "test" / new.last["key"] / "meta.pt").exists()
        _equal(_state(a, ids.shape[1]), _state(b, ids.shape[1]))
