"""Exp 35: DFlash block-diffusion training forward, position-weighted CE loss, and checkpoint I/O.

Imports DFlashDrafter and helpers from exp 33 without modifying exp 33 files.

Objective (DFlash, arXiv 2602.06036):
  For a trajectory with target hidden-state taps `taps[0..S-1]` (entering layers 2, 9, 16, 23, 30), fed tokens
  `fed[0..S-1]`, and greedy target argmax `pred[0..S-1]`:
  - Sample anchor positions `p` inside generated segments (`p >= 1`).
  - Form each block of length `B`: `[fed[p], MASK, ..., MASK]` at positions `[p, p+1, ..., p+B-1]`.
  - Block queries attend non-causally to target context rows `[max(0, p-W) .. p-1]` (KV-injected into every layer
    after `hidden_norm(fc(taps))`) and bidirectionally within their own block (isolated across anchors).
  - Predict ground-truth tokens `y[r, k-1] = pred[p + k - 1]` for masked slots `k = 1 .. B-1` (ignoring positions
    past the segment end), with exponentially decaying position weights:
        w_k = exp(-(k - 1) / gamma),   k = 1 .. B - 1.
    The paper sets gamma by block size: 7 for B = 16, 5 for B = 10, 4 for B = 8 (`default_gamma`; z-lab's
    LLaMA3.1-8B drafter has B = 10, so gamma = 5). gamma="auto" (the default everywhere) picks it from the block size.
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint as grad_ckpt

from experiments.exp_33_long_drafter.dflash_sim import (
    DFLASH_ENTER,
    DFlashDrafter,
    _rope,
    dflash_taps,
    load_lm_head,
)
from experiments.exp_33_long_drafter.drafter import load_target_embedding

__all__ = [
    "DFLASH_ENTER",
    "DFlashDrafter",
    "dflash_taps",
    "load_lm_head",
    "load_target_embedding",
    "DFLASH_GAMMA",
    "default_gamma",
    "resolve_gamma",
    "position_weights",
    "create_dflash_attention_mask",
    "sample_anchors",
    "forward_blocks",
    "dflash_loss",
    "reference_dflash_loss",
    "save_dflash_checkpoint",
    "save_train_state",
    "load_train_state",
]


DFLASH_GAMMA = {16: 7.0, 10: 5.0, 8: 4.0}


def default_gamma(block_size: int) -> float:
    """DFlash's loss-decay constant for a block size (paper: 7 / 5 / 4 for B = 16 / 10 / 8; B / 2 otherwise)."""
    return DFLASH_GAMMA.get(int(block_size), block_size / 2.0)


def resolve_gamma(gamma, block_size: int) -> Optional[float]:
    """'auto' (or the string form of a number) -> float; None / <= 0 keep meaning uniform weights."""
    if isinstance(gamma, str):
        return default_gamma(block_size) if gamma == "auto" else float(gamma)
    return gamma


def position_weights(
    block_size: int,
    gamma: Optional[float],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exponential decay weights w_k = exp(-(k - 1) / gamma) for masked block slots k = 1 .. block_size - 1.

    Returns tensor of shape [block_size - 1]. If gamma is None or <= 0, returns uniform ones.
    """
    n = block_size - 1
    if n <= 0:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    if gamma is None or gamma <= 0:
        return torch.ones(n, device=device, dtype=dtype)
    k_minus_1 = torch.arange(n, device=device, dtype=torch.float32)
    return torch.exp(-k_minus_1 / float(gamma)).to(dtype=dtype)


def create_dflash_attention_mask(
    anchors: torch.Tensor,
    lo: int,
    hi: int,
    block_size: int,
    window: int,
) -> torch.Tensor:
    """Boolean attention mask [1, 1, R * B, nS + R * B] for packed multi-anchor DFlash training.

    Query (r, k) at row r * B + k sees:
      - context key j in [0, nS) (position lo + j) iff lo + j <= anchors[r] - 1
        and (if window > 0) lo + j >= anchors[r] - window;
      - block key (r2, k2) at column nS + r2 * B + k2 iff r2 == r (bidirectional within block, isolated across blocks).
    """
    dev = anchors.device
    R = anchors.numel()
    B = block_size
    nS = hi - lo
    jj = torch.arange(lo, hi, device=dev)
    cmask = jj[None, :] <= (anchors[:, None] - 1)
    if window > 0:
        cmask = cmask & (jj[None, :] >= (anchors[:, None] - window))  # [R, nS]
    cmask_q = cmask[:, None, :].expand(R, B, nS).reshape(R * B, nS)

    blk_id = torch.arange(R, device=dev)
    bmask = (blk_id[:, None] == blk_id[None, :])  # [R, R]
    bmask_q = bmask[:, None, :, None].expand(R, B, R, B).reshape(R * B, R * B)

    full = torch.cat([cmask_q, bmask_q], dim=-1)  # [R * B, nS + R * B]
    return full.unsqueeze(0).unsqueeze(0)


def sample_anchors(
    traj: dict,
    n_anchors: int,
    block_size: int,
    rng: random.Random,
    *,
    gen_only: bool = True,
    max_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample up to `n_anchors` valid anchor rows from one trajectory.

    Returns (anchors [R], root_tok [R], targets [R, B - 1]), all int64 on CPU.
    Targets past each segment's end (or sequence end) are set to -100.
    """
    fed = traj["fed"]
    pred = traj["pred"]
    S = len(fed) if max_len <= 0 else min(len(fed), max_len)
    D = block_size - 1

    # Build (anchor_row, seg_end) candidates. Anchor p >= 1 ensures non-empty context [lo..p-1].
    cands: list[tuple[int, int]] = []
    if gen_only and traj.get("segs"):
        for a, z in traj["segs"]:
            lo = max(1, int(a))
            hi = min(int(z), S - 1)
            for p in range(lo, hi + 1):
                cands.append((p, hi))
    else:
        for p in range(1, S):
            cands.append((p, S - 1))

    if not cands:
        return (
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, dtype=torch.long),
            torch.full((0, D), -100, dtype=torch.long),
        )

    if n_anchors > 0 and len(cands) > n_anchors:
        chosen = sorted(rng.sample(cands, n_anchors), key=lambda x: x[0])
    else:
        chosen = cands

    R = len(chosen)
    anchors = torch.tensor([p for p, _ in chosen], dtype=torch.long)
    seg_ends = torch.tensor([hi for _, hi in chosen], dtype=torch.long)
    root_tok = fed[anchors].long()

    # Truth for slot k in 1..B-1 is pred[p + k - 1], valid iff p + k - 1 <= seg_end.
    pos = anchors[:, None] + torch.arange(D, dtype=torch.long)[None, :]
    valid = pos <= seg_ends[:, None]
    targets = torch.where(valid, pred[pos.clamp(max=S - 1)].long(), torch.full_like(pos, -100))
    return anchors, root_tok, targets


def _layer_forward(
    layer: nn.Module,
    x: torch.Tensor,
    cx: torch.Tensor,
    bpos_flat: torch.Tensor,
    jj: torch.Tensor,
    attn_mask: torch.Tensor,
    nh: int,
    nkv: int,
    hd: int,
    theta: float,
) -> torch.Tensor:
    """One DFlash decoder layer over packed blocks x [R * B, H] and context cx [nS, H]."""
    g = nh // nkv
    a = layer.self_attn
    h = layer.input_layernorm(x)

    q = _rope(a.q_norm(a.q_proj(h).view(-1, nh, hd)), bpos_flat, theta)  # [RB, nh, hd]
    kb = _rope(a.k_norm(a.k_proj(h).view(-1, nkv, hd)), bpos_flat, theta)  # [RB, nkv, hd]
    vb = a.v_proj(h).view(-1, nkv, hd)  # [RB, nkv, hd]

    kc = _rope(a.k_norm(a.k_proj(cx).view(-1, nkv, hd)), jj, theta)  # [nS, nkv, hd]
    vc = a.v_proj(cx).view(-1, nkv, hd)  # [nS, nkv, hd]

    k = torch.cat([kc, kb], dim=0).to(q.dtype)  # [nS + RB, nkv, hd]
    v = torch.cat([vc, vb], dim=0).to(q.dtype)
    if g > 1:
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)

    # SDPA expects [batch, heads, seq, hd].
    qt = q.transpose(0, 1).unsqueeze(0)
    kt = k.transpose(0, 1).unsqueeze(0)
    vt = v.transpose(0, 1).unsqueeze(0)
    o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, is_causal=False)
    o = o.squeeze(0).transpose(0, 1).reshape(x.shape[0], nh * hd)

    x = x + a.o_proj(o)
    hm = layer.post_attention_layernorm(x)
    x = x + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hm)) * layer.mlp.up_proj(hm))
    return x


def forward_blocks(
    m: DFlashDrafter,
    taps: torch.Tensor,
    anchors: torch.Tensor,
    root_tok: torch.Tensor,
    *,
    window: int = 1024,
    grad_checkpoint: bool = False,
) -> torch.Tensor:
    """Differentiable DFlash forward for R blocks on one trajectory.

    Args:
        m: DFlashDrafter instance (from exp33 dflash_sim).
        taps: [S, n_ctx, H] target hidden states in DFlash order (entering layers 2, 9, 16, 23, 30).
        anchors: [R] int64 anchor row indices (each >= 1).
        root_tok: [R] int64 clean anchor tokens (fed[anchors]).
        window: context window cap W (0 = unbounded).
        grad_checkpoint: enable activation checkpointing across the 5 layers.

    Returns:
        Normalized hidden states for the B - 1 masked positions: [R, B - 1, H].
    """
    dev = m.fc.weight.device
    dt = m.fc.weight.dtype
    R = anchors.numel()
    B = m.block
    H = m.fc.out_features
    if R == 0:
        return torch.zeros(0, B - 1, H, device=dev, dtype=dt)

    anchors = anchors.to(dev)
    root_tok = root_tok.to(dev)
    lo = 0 if window <= 0 else max(0, int(anchors.min()) - window)
    hi = int(anchors.max())
    if hi <= lo:
        raise ValueError(f"Empty context slice [lo={lo}, hi={hi}); every anchor must be >= 1")

    # Project only the needed context slice [lo:hi] through fc + hidden_norm.
    taps_slice = taps[lo:hi].to(device=dev, dtype=dt)
    cx = m.hidden_norm(m.fc(taps_slice.reshape(hi - lo, -1)))  # [nS, H]

    jj = torch.arange(lo, hi, device=dev)
    bpos = anchors[:, None] + torch.arange(B, device=dev)[None, :]  # [R, B]
    bpos_flat = bpos.reshape(R * B)
    attn_mask = create_dflash_attention_mask(anchors, lo, hi, B, window)

    toks = torch.full((R, B), m.mask_id, dtype=torch.long, device=dev)
    toks[:, 0] = root_tok
    emb_w = m._embed.weight
    x = F.embedding(toks.to(emb_w.device), emb_w).to(device=dev, dtype=dt).detach()
    x = x.reshape(R * B, H)

    for layer in m.layers:
        if grad_checkpoint and m.training:
            x = grad_ckpt(
                _layer_forward,
                layer,
                x,
                cx,
                bpos_flat,
                jj,
                attn_mask,
                m.nh,
                m.nkv,
                m.hd,
                m.theta,
                use_reentrant=False,
            )
        else:
            x = _layer_forward(layer, x, cx, bpos_flat, jj, attn_mask, m.nh, m.nkv, m.hd, m.theta)

    hN = m.norm(x).view(R, B, H)[:, 1:, :]
    return hN


def dflash_loss(
    m: DFlashDrafter,
    taps: torch.Tensor,
    anchors: torch.Tensor,
    root_tok: torch.Tensor,
    targets: torch.Tensor,
    *,
    window: int = 1024,
    gamma="auto",
    lm_chunk: int = 256,
    grad_checkpoint: bool = False,
) -> tuple[torch.Tensor, dict]:
    """DFlash position-weighted block-diffusion cross-entropy loss on one trajectory.

    Returns (loss_scalar, stats_dict) where stats_dict contains:
      - corr_pos: list[int] of length B - 1 (correct greedy predictions per block offset)
      - cnt_pos:  list[int] of length B - 1 (valid target count per block offset)
      - weight_sum: float (sum of weights over valid targets)
    """
    dev = m.fc.weight.device
    B = m.block
    D = B - 1
    if anchors.numel() == 0:
        zero = (m.fc.weight.sum() * 0.0).float()
        return zero, {"corr_pos": [0] * D, "cnt_pos": [0] * D, "weight_sum": 0.0}

    hN = forward_blocks(m, taps, anchors, root_tok, window=window, grad_checkpoint=grad_checkpoint)  # [R, D, H]
    R = hN.shape[0]
    targets = targets.to(dev)
    w = position_weights(B, resolve_gamma(gamma, B), device=dev, dtype=torch.float32)  # [D]

    h_flat = hN.reshape(R * D, -1)
    y_flat = targets.reshape(R * D)
    w_flat = w[None, :].expand(R, D).reshape(R * D)
    pos_idx = torch.arange(D, device=dev)[None, :].expand(R, D).reshape(R * D)

    lw = m._lm_head.weight
    N = R * D
    chunk = max(1, int(lm_chunk)) if lm_chunk and lm_chunk > 0 else N

    weighted_ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
    weight_sum = torch.zeros((), device=dev, dtype=torch.float32)
    corr_pos = [0] * D
    cnt_pos = [0] * D

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        hc = h_flat[s:e]
        yc = y_flat[s:e]
        wc = w_flat[s:e]
        pc = pos_idx[s:e]

        logits = F.linear(hc.to(device=lw.device, dtype=lw.dtype), lw).to(device=dev, dtype=torch.float32)
        ce = F.cross_entropy(logits, yc, ignore_index=-100, reduction="none")
        valid = yc != -100
        weighted_ce_sum = weighted_ce_sum + (ce * wc * valid.float()).sum()
        weight_sum = weight_sum + (wc * valid.float()).sum()

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            hit = (pred == yc) & valid
            for d in range(D):
                dm = pc == d
                cnt_pos[d] += int((valid & dm).sum())
                corr_pos[d] += int((hit & dm).sum())

    denom = weight_sum.clamp(min=1e-8)
    loss = weighted_ce_sum / denom
    return loss, {"corr_pos": corr_pos, "cnt_pos": cnt_pos, "weight_sum": float(weight_sum.detach())}


def reference_dflash_loss(
    m: DFlashDrafter,
    taps: torch.Tensor,
    anchors: torch.Tensor,
    root_tok: torch.Tensor,
    targets: torch.Tensor,
    *,
    window: int = 1024,
    gamma="auto",
) -> torch.Tensor:
    """Explicit single-anchor reference implementation of the DFlash loss (for unit tests).

    Runs each anchor independently through explicit einsum attention (mirroring dflash_sim._draft_chunk) and
    computes sum_{r,k=1..B-1} valid * exp(-(k-1)/gamma) * CE(logits[r,k], target[r,k-1]) / sum(valid * w_k).
    """
    dev = m.fc.weight.device
    dt = m.fc.weight.dtype
    B = m.block
    gamma = resolve_gamma(gamma, B)
    nh, nkv, hd = m.nh, m.nkv, m.hd
    g = nh // nkv
    scale = 1.0 / math.sqrt(hd)
    ctx_all = m.hidden_norm(m.fc(taps.to(device=dev, dtype=dt).reshape(taps.shape[0], -1)))
    lw = m._lm_head.weight
    emb_w = m._embed.weight

    num = torch.zeros((), device=dev, dtype=torch.float32)
    den = torch.zeros((), device=dev, dtype=torch.float32)

    for r in range(anchors.numel()):
        p = int(anchors[r])
        lo = 0 if window <= 0 else max(0, p - window)
        cx = ctx_all[lo:p]
        jj = torch.arange(lo, p, device=dev)

        toks = torch.full((1, B), m.mask_id, dtype=torch.long, device=dev)
        toks[0, 0] = int(root_tok[r])
        x = F.embedding(toks.to(emb_w.device), emb_w).to(device=dev, dtype=dt).detach()
        bpos = p + torch.arange(B, device=dev)[None, :]

        for layer in m.layers:
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = _rope(a.q_norm(a.q_proj(h).view(1, B, nh, hd)), bpos, m.theta)
            kb = _rope(a.k_norm(a.k_proj(h).view(1, B, nkv, hd)), bpos, m.theta)
            vb = a.v_proj(h).view(1, B, nkv, hd)
            kc = _rope(a.k_norm(a.k_proj(cx).view(-1, nkv, hd)), jj, m.theta)
            vc = a.v_proj(cx).view(-1, nkv, hd)

            qg = q.view(1, B, nkv, g, hd).float()
            s_c = torch.einsum("rbngd,snd->rbngs", qg, kc.float()) * scale
            s_b = torch.einsum("rbngd,rjnd->rbngj", qg, kb.float()) * scale
            pr = torch.softmax(torch.cat([s_c, s_b], dim=-1), dim=-1)
            nS = kc.shape[0]
            o = torch.einsum("rbngs,snd->rbngd", pr[..., :nS], vc.float()) + torch.einsum(
                "rbngj,rjnd->rbngd", pr[..., nS:], vb.float()
            )
            x = x + a.o_proj(o.to(x.dtype).reshape(1, B, nh * hd))
            hm = layer.post_attention_layernorm(x)
            x = x + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hm)) * layer.mlp.up_proj(hm))

        hN = m.norm(x)[0, 1:]  # [B - 1, H]
        logits = F.linear(hN.to(device=lw.device, dtype=lw.dtype), lw).to(device=dev, dtype=torch.float32)
        for k in range(1, B):
            y = int(targets[r, k - 1])
            if y == -100:
                continue
            wk = 1.0 if (gamma is None or gamma <= 0) else math.exp(-(k - 1) / float(gamma))
            ce = F.cross_entropy(logits[k - 1 : k], torch.tensor([y], device=dev, dtype=torch.long))
            num = num + wk * ce
            den = den + wk

    return num / den.clamp(min=1e-8)


def save_dflash_checkpoint(m: DFlashDrafter, out_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> Path:
    """Save DFlashDrafter in z-lab checkpoint format (config.json + model.safetensors), atomically.

    Loadable directly via `experiments.exp_33_long_drafter.dflash_sim.DFlashDrafter.load`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_tmp = out / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(m.cfg, indent=2) + "\n")
    os.replace(cfg_tmp, out / "config.json")

    sd = {k: v.detach().to(device="cpu", dtype=dtype).contiguous() for k, v in m.state_dict().items()}
    sf_tmp = out / "model.safetensors.tmp"
    save_file(sd, str(sf_tmp))
    os.replace(sf_tmp, out / "model.safetensors")
    return out


def save_train_state(
    path: str | Path,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    step: int,
    micro: int,
    shard_idx: int,
    shard_order: list[str],
    best_val_tpv: float,
    hist: dict,
    rng_state: object,
    torch_rng_state: torch.Tensor,
    model: Optional[nn.Module] = None,
) -> Path:
    """Atomically save optimizer/scheduler/cursor state for resumable Slurm training. With `model`, also its full-
    precision (fp32 master) state dict, so a resume continues from the exact weights rather than the bf16 export."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "step": step,
        "micro": micro,
        "shard_idx": shard_idx,
        "shard_order": shard_order,
        "best_val_tpv": best_val_tpv,
        "hist": hist,
        "rng_state": rng_state,
        "torch_rng_state": torch_rng_state,
    }
    if model is not None:
        payload["model"] = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return p


def load_train_state(path: str | Path) -> dict:
    """Load saved resumable training state."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)
