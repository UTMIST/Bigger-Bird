"""Exp 33: zero-shot DFlash (block-diffusion drafter, arXiv 2602.06036) scored offline on the recorded trajectories.

Checkpoint: z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat (5 Qwen3-style layers, block 10, mask token 128002). It shares
the target's embedding and lm_head and conditions on the target hidden states of layers (1, 8, 15, 22, 29) in its
indexing = hidden_states[l + 1] = the states ENTERING layers (2, 9, 16, 23, 30). gen_data.py --extra-taps 9,23,30 adds
the three not in EAGLE-3's set, so a trajectory's taps hold entering-layer (2, 16, 29, 9, 23, 30).

Model (dflash.py of the checkpoint, re-implemented without transformers' Qwen3 classes):
  ctx  = hidden_norm(fc(cat(taps in DFlash order)))                    one vector per committed row
  per layer: q = q_norm(q_proj(x)), k = k_norm(k_proj([ctx ; x])), v = v_proj([ctx ; x]); RoPE (theta 1e6) at
  absolute positions; block queries attend (non-causally) to the context rows and to the whole block.
  x0 = embed([root, mask * 9]); drafts = argmax(lm_head(norm(x_L)))[1:]   (9 tokens, one forward)
A round at root row p (root token fed[p]) sees context rows [p - W, p - 1] (DFlash's own cache is unbounded; W caps
it like the EAGLE-3 window, W = 0 means every recorded row). Truth at depth d = pred[p + d - 1], as in sim.py.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DFLASH_ENTER = (2, 9, 16, 23, 30)      # entering-layer index of each DFlash context feature, in fc input order


class _Norm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (self.weight.float() * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class _Layer(nn.Module):
    def __init__(self, H, I, nh, nkv, hd, eps):
        super().__init__()
        self.self_attn = nn.Module()
        a = self.self_attn
        a.q_proj, a.k_proj = nn.Linear(H, nh * hd, bias=False), nn.Linear(H, nkv * hd, bias=False)
        a.v_proj, a.o_proj = nn.Linear(H, nkv * hd, bias=False), nn.Linear(nh * hd, H, bias=False)
        a.q_norm, a.k_norm = _Norm(hd, eps), _Norm(hd, eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj, self.mlp.up_proj = nn.Linear(H, I, bias=False), nn.Linear(H, I, bias=False)
        self.mlp.down_proj = nn.Linear(I, H, bias=False)
        self.input_layernorm, self.post_attention_layernorm = _Norm(H, eps), _Norm(H, eps)


def _rope(x, pos, theta):
    """x [..., T, n, hd] with positions pos [..., T] (HF rotate_half convention, angles in float64)."""
    hd = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64, device=x.device) / hd))
    ang = pos.to(torch.float64)[..., None] * inv
    ang = torch.cat([ang, ang], -1)
    cos, sin = ang.cos().to(x.dtype)[..., None, :], ang.sin().to(x.dtype)[..., None, :]
    rot = torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1)
    return x * cos + rot * sin


class DFlashDrafter(nn.Module):
    def __init__(self, cfg, embed, lm_head):
        super().__init__()
        self.cfg = cfg
        H, I = cfg["hidden_size"], cfg["intermediate_size"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        eps = cfg["rms_norm_eps"]
        self.theta = float(cfg.get("rope_theta", 1e6))
        self.block = int(cfg["block_size"])
        self.mask_id = int(cfg["dflash_config"]["mask_token_id"])
        n_ctx = len(cfg["dflash_config"]["target_layer_ids"])
        self.layers = nn.ModuleList([_Layer(H, I, self.nh, self.nkv, self.hd, eps)
                                     for _ in range(cfg["num_hidden_layers"])])
        self.fc = nn.Linear(n_ctx * H, H, bias=False)
        self.hidden_norm, self.norm = _Norm(H, eps), _Norm(H, eps)
        object.__setattr__(self, "_embed", embed)            # target's (frozen, shared)
        object.__setattr__(self, "_lm_head", lm_head)

    @classmethod
    def load(cls, path, embed, lm_head, device="cpu", dtype=torch.bfloat16):
        from safetensors.torch import load_file
        p = Path(path)
        cfg = json.loads((p / "config.json").read_text())
        m = cls(cfg, embed, lm_head)
        sd = load_file(str(p / "model.safetensors"))
        missing, unexpected = m.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith(("_embed", "_lm_head"))]
        if missing or unexpected:
            raise RuntimeError(f"DFlash checkpoint mismatch: missing {missing}, unexpected {unexpected}")
        return m.to(device=device, dtype=dtype).eval()

    def context(self, taps):
        """taps [S, n_ctx, H] in DFlash order -> projected context vectors [S, H]."""
        S = taps.shape[0]
        x = taps.to(self.fc.weight.dtype).reshape(S, -1)
        return self.hidden_norm(self.fc(x))

    @torch.no_grad()
    def draft(self, ctx, roots, root_tok, window, chunk=32):
        """ctx [S, H] (rows 0..S-1 at positions 0..S-1); roots [R] (each >= 1); root_tok [R]. Returns the drafted
        tokens [R, block - 1] (greedy) for positions root + 1 .. root + block - 1."""
        out = [self._draft_chunk(ctx, roots[i:i + chunk], root_tok[i:i + chunk], window)
               for i in range(0, roots.numel(), chunk)]
        return torch.cat(out) if out else torch.zeros(0, self.block - 1, dtype=torch.long)

    def _draft_chunk(self, ctx, p, rt, window):
        dev, B = ctx.device, self.block
        R = p.numel()
        nh, nkv, hd, g = self.nh, self.nkv, self.hd, self.nh // self.nkv
        lo = 0 if window <= 0 else max(0, int(p.min()) - window)
        hi = int(p.max())
        cx = ctx[lo:hi]                                                   # [nS, H] context rows lo..hi-1
        jj = torch.arange(lo, hi, device=dev)
        cmask = jj[None] <= (p[:, None] - 1)
        if window > 0:
            cmask &= jj[None] >= (p[:, None] - window)                    # [R, nS]
        toks = torch.full((R, B), self.mask_id, dtype=torch.long, device=dev)
        toks[:, 0] = rt
        x = F.embedding(toks.to(self._embed.weight.device), self._embed.weight).to(dev, self.fc.weight.dtype)
        bpos = p[:, None] + torch.arange(B, device=dev)[None]             # [R, B]
        scale = 1.0 / math.sqrt(hd)
        for L in self.layers:
            a = L.self_attn
            h = L.input_layernorm(x)
            q = _rope(a.q_norm(a.q_proj(h).view(R, B, nh, hd)), bpos, self.theta)
            kb = _rope(a.k_norm(a.k_proj(h).view(R, B, nkv, hd)), bpos, self.theta)
            vb = a.v_proj(h).view(R, B, nkv, hd)
            kc = _rope(a.k_norm(a.k_proj(cx).view(-1, nkv, hd)), jj, self.theta)        # [nS, nkv, hd]
            vc = a.v_proj(cx).view(-1, nkv, hd)
            qg = q.view(R, B, nkv, g, hd).float()
            s_c = torch.einsum("rbngd,snd->rbngs", qg, kc.float()) * scale
            s_c = s_c.masked_fill(~cmask[:, None, None, None, :], float("-inf"))
            s_b = torch.einsum("rbngd,rjnd->rbngj", qg, kb.float()) * scale
            pr = torch.softmax(torch.cat([s_c, s_b], -1), -1)
            nS = kc.shape[0]
            o = torch.einsum("rbngs,snd->rbngd", pr[..., :nS], vc.float()) + \
                torch.einsum("rbngj,rjnd->rbngd", pr[..., nS:], vb.float())
            x = x + a.o_proj(o.to(x.dtype).reshape(R, B, nh * hd))
            hm = L.post_attention_layernorm(x)
            x = x + L.mlp.down_proj(F.silu(L.mlp.gate_proj(hm)) * L.mlp.up_proj(hm))
        hN = self.norm(x)[:, 1:]
        lw = self._lm_head.weight
        logits = F.linear(hN.to(lw.device, lw.dtype), lw)
        return logits.argmax(-1).to(dev)


def dflash_taps(traj):
    """The trajectory's taps reordered to DFlash's fc input order (entering layers 2, 9, 16, 23, 30)."""
    tl = list(traj["tap_layers"])
    return traj["taps"][:, [tl.index(e) for e in DFLASH_ENTER]]


@torch.no_grad()
def dflash_accept(m, traj, seg, *, window, ctx=None, depth=None):
    """A[p] for roots in seg: length of the matched prefix of the 9-token block draft (capped at `depth`)."""
    from experiments.exp_33_long_drafter.sim import truth_matrix
    fed, pred = traj["fed"], traj["pred"]
    dev = m.fc.weight.device
    if ctx is None:
        ctx = m.context(dflash_taps(traj).to(dev))
    i0, i_last = seg
    roots = torch.arange(max(i0, 1), i_last + 1)
    D = m.block - 1 if depth is None else min(depth, m.block - 1)
    truth = truth_matrix(pred, roots, i_last, D).to(dev)
    drafts = m.draft(ctx, roots.to(dev), fed[roots].long().to(dev), window)[:, :D]
    ok = (drafts == truth) & (truth >= 0)
    A = ok.long().cumprod(1).sum(1).cpu()
    if i0 < 1:
        A = torch.cat([torch.zeros(1, dtype=torch.long), A])
    return A.tolist(), ctx


def load_lm_head(model_dir, device="cpu", dtype=torch.bfloat16):
    """The target's lm_head (frozen) from its safetensors shards."""
    from safetensors import safe_open
    p = Path(model_dir)
    idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    name = "lm_head.weight"
    with safe_open(str(p / idx[name]), framework="pt") as f:
        w = f.get_tensor(name)
    lm = nn.Linear(w.shape[1], w.shape[0], bias=False)
    lm.weight = nn.Parameter(w.to(dtype), requires_grad=False)
    return lm.to(device)
