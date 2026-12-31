"""Exp 33 DFlash scorer (CPU, tiny random config): dflash_sim.DFlashDrafter drafts exactly what the checkpoint's own
dflash.py (vendored in third_party/) drafts for the same context features, root and positions, with and without the
context window; dflash_accept counts the matched prefix."""
import pytest
import torch
import torch.nn as nn

ref = pytest.importorskip("experiments.exp_33_long_drafter.third_party.dflash_ref")

from experiments.exp_33_long_drafter.dflash_sim import DFlashDrafter, dflash_accept  # noqa: E402

V, H, NCTX, B = 60, 64, 3, 4


def _cfg():
    return {"hidden_size": H, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "num_hidden_layers": 2, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "block_size": B,
            "dflash_config": {"mask_token_id": 5, "target_layer_ids": [0, 1, 2]}, "vocab_size": V,
            "layer_types": ["full_attention"] * 2, "num_target_layers": 4, "max_position_embeddings": 4096,
            "attention_bias": False, "attention_dropout": 0.0, "hidden_act": "silu", "sliding_window": None}


def _pair():
    from transformers import Qwen3Config
    torch.manual_seed(0)
    c = Qwen3Config(**_cfg())
    c._attn_implementation = "eager"
    r = ref.DFlashDraftModel(c).float().eval()
    with torch.no_grad():
        for p in r.parameters():
            p.normal_(0, 0.3) if p.dim() == 2 else p.uniform_(0.5, 1.5)
    emb, lm = nn.Embedding(V, H), nn.Linear(H, V, bias=False)
    with torch.no_grad():
        lm.weight.mul_(8.0)
    m = DFlashDrafter(_cfg(), emb, lm).float().eval()
    missing, unexpected = m.load_state_dict(r.state_dict(), strict=False)
    assert not missing and all("rotary" in k for k in unexpected)
    return r, m, emb, lm


def _ref_draft(r, emb, lm, th, root, positions_ctx, p):
    toks = torch.full((1, B), 5, dtype=torch.long)
    toks[0, 0] = root
    pos = torch.cat([positions_ctx, torch.arange(p, p + B)])[None]
    with torch.no_grad():
        h = r(position_ids=pos, noise_embedding=emb(toks), target_hidden=th[None], is_causal=False)
        return lm(h[:, 1:]).argmax(-1)[0]


def test_block_draft_matches_reference_model():
    r, m, emb, lm = _pair()
    S = 30
    g = torch.Generator().manual_seed(1)
    taps = torch.randn(S, NCTX, H, generator=g)
    th = taps.reshape(S, -1)
    ctx = m.context(taps)
    for p, W in ((S, 0), (S, 12), (17, 0), (17, 5)):
        lo = 0 if W == 0 else p - W
        want = _ref_draft(r, emb, lm, th[lo:p], 7, torch.arange(lo, p), p)
        got = m.draft(ctx, torch.tensor([p]), torch.tensor([7]), W)[0]
        assert torch.equal(got, want), (p, W, got, want)
    # batched roots (different windows of context per root) = one at a time
    roots = torch.tensor([3, 9, 17, 25, 30])
    toks = torch.tensor([1, 2, 3, 4, 7])
    batched = m.draft(ctx, roots, toks, 8, chunk=2)
    single = torch.stack([m.draft(ctx, roots[i:i + 1], toks[i:i + 1], 8)[0] for i in range(5)])
    assert torch.equal(batched, single)


def test_dflash_accept_counts_matched_prefix():
    _, m, _, _ = _pair()
    S = 40
    g = torch.Generator().manual_seed(2)
    taps6 = torch.randn(S, 6, H, generator=g)
    fed = torch.randint(0, V, (S,), generator=g)
    traj = {"fed": fed, "pred": torch.randint(0, V, (S,), generator=g), "taps": taps6,
            "tap_layers": [2, 16, 29, 9, 23, 30]}
    import experiments.exp_33_long_drafter.dflash_sim as dsim
    old = dsim.DFLASH_ENTER
    dsim.DFLASH_ENTER = (2, 9, 16)                     # tiny model: 3 context features
    try:
        ctx = m.context(dsim.dflash_taps(traj))
        roots = torch.arange(20, S)
        drafts = m.draft(ctx, roots, fed[roots], 0)
        pred = traj["pred"].clone()
        for j, p in enumerate(roots.tolist()):     # make the truth match the first two drafted tokens of root 25
            if p == 25:
                pred[25], pred[26] = drafts[j, 0], drafts[j, 1]
                pred[27] = (drafts[j, 2] + 1) % V
        traj["pred"] = pred
        A, _ = dflash_accept(m, traj, (20, S - 1), window=0)
    finally:
        dsim.DFLASH_ENTER = old
    assert A[25 - 20] == 2
