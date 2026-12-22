"""Exp 33: window-capped EAGLE-3 drafter for long context (training, batched acceptance simulation, inference).

Architecture = SafeAILab EAGLE-3 (`yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` loads as is):
  - target hidden states tapped BEFORE layers (2, 16, 29) -> fc(3 * 4096 -> 4096)
  - one Llama decoder layer whose attention input is cat(input_layernorm(embed(token)), hidden_norm(state))
  - norm + lm_head over a 32K draft vocabulary, draft id -> target id via the additive `d2t` buffer.

The only change is the drafter's OWN attention: every query sees at most the `window` most recent stable
(teacher-forced) positions plus its own draft-tree ancestors. Long-range information reaches the drafter only through
the target's hidden states, so the drafter's input distribution does not depend on the context length.

Index conventions for one trajectory (see `gen_data.py`): F[i] = token fed to the target at index i, P[i] = target
argmax after F[i], taps[i] = target hidden states for F[i]. ids = F + [P[-1]] (length S + 1).
  step 0 at index t: input (fc(taps[t]), embed(ids[t + 1])) -> predicts P[t + 1]
  step k at index t: input (h_{k-1}[t], embed(ids[t + 1 + k])) -> predicts P[t + 1 + k]   (training-time test)
  RoPE position of step k at index t = t + k; stable keys sit at their own index.
At inference, drafting from root token ids[p] uses last_hidden = h_0[p - 1]; depth d (>= 2) of the tree is step d - 1
at index p - 1 (position p + d - 2), exactly the EAGLE-3 `topK_genrate` layout.
"""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TAP_LAYERS = (2, 16, 29)
T2D_SIZE = 1 << 17           # covers Nemotron's 129,024-token vocabulary


@dataclass
class DraftConfig:
    hidden_size: int = 4096
    target_hidden_size: int = 4096
    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    vocab_size: int = 128256
    draft_vocab_size: int = 32000
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    n_taps: int = 3

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_eagle_json(cls, d):
        kw = {k: d[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
                                "vocab_size", "rms_norm_eps") if k in d}
        kw["draft_vocab_size"] = d.get("draft_vocab_size") or d["vocab_size"]
        kw["target_hidden_size"] = d.get("target_hidden_size") or d["hidden_size"]
        kw["rope_theta"] = float(d.get("rope_theta", 10000.0))
        return cls(**kw)


class RMSNorm(nn.Module):
    """EAGLE / HF Llama RMSNorm: weight * (x / rms(x)) with the normalisation in fp32."""

    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return self.weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


def rope_cos_sin(pos, head_dim, theta, dtype):
    """cos / sin [..., head_dim] for integer positions `pos` [...]. Angles in float64, so absolute positions up to
    ~1M keep the same relative phases as small ones (RoPE only sees differences)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=pos.device) / head_dim))
    ang = pos.to(torch.float64)[..., None] * inv
    emb = torch.cat((ang, ang), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rot(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin


class _Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        hd = c.head_dim
        self.q_proj = nn.Linear(2 * c.hidden_size, c.num_attention_heads * hd, bias=False)
        self.k_proj = nn.Linear(2 * c.hidden_size, c.num_key_value_heads * hd, bias=False)
        self.v_proj = nn.Linear(2 * c.hidden_size, c.num_key_value_heads * hd, bias=False)
        self.o_proj = nn.Linear(c.num_attention_heads * hd, c.hidden_size, bias=False)


class _MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MidLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = _Attn(c)
        self.mlp = _MLP(c)
        self.hidden_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)


class LongDrafter(nn.Module):
    """EAGLE-3 draft head with a capped own-attention window. State-dict names match the EAGLE-3 checkpoints."""

    def __init__(self, cfg: DraftConfig, embed: nn.Embedding = None):
        super().__init__()
        self.cfg = cfg
        c = cfg
        self.fc = nn.Linear(c.n_taps * c.target_hidden_size, c.hidden_size, bias=False)
        self.midlayer = _MidLayer(c)
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.draft_vocab_size, bias=False)
        self.register_buffer("d2t", torch.zeros(c.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(c.vocab_size, dtype=torch.bool))
        object.__setattr__(self, "_embed", embed)        # shared, frozen target embedding (not a parameter)
        self.nh, self.nkv, self.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.scale = 1.0 / math.sqrt(self.hd)

    # ------------------------------------------------------------------------------------------------ plumbing
    def bind_embedding(self, embed):
        object.__setattr__(self, "_embed", embed)

    def embed(self, ids):
        w = self._embed.weight
        return F.embedding(ids.to(w.device), w).to(device=self.fc.weight.device, dtype=self.fc.weight.dtype)

    def to_target(self, draft_ids):
        return draft_ids + self.d2t[draft_ids]

    def t2d_index(self):
        """[T2D_SIZE] target id -> draft id, -100 for tokens outside the draft vocabulary."""
        idx = torch.full((T2D_SIZE,), -100, dtype=torch.long, device=self.d2t.device)
        ar = torch.arange(self.cfg.draft_vocab_size, device=self.d2t.device)
        idx[ar + self.d2t] = ar
        return idx

    def project(self, taps):
        """taps [..., 3, H] or [..., 3H] -> fc state [..., hidden]."""
        if taps.dim() >= 2 and taps.shape[-2] == self.cfg.n_taps and taps.shape[-1] == self.cfg.target_hidden_size:
            taps = taps.flatten(-2)
        return self.fc(taps.to(self.fc.weight.dtype))

    def qkv(self, state, emb, pos):
        """state, emb [..., H]; pos [...] -> q [..., nh, hd], k / v [..., nkv, hd] with RoPE at `pos`."""
        ml = self.midlayer
        x = torch.cat((ml.input_layernorm(emb), ml.hidden_norm(state)), dim=-1)
        lead = x.shape[:-1]
        q = ml.self_attn.q_proj(x).view(*lead, self.nh, self.hd)
        k = ml.self_attn.k_proj(x).view(*lead, self.nkv, self.hd)
        v = ml.self_attn.v_proj(x).view(*lead, self.nkv, self.hd)
        cos, sin = rope_cos_sin(pos, self.hd, self.cfg.rope_theta, q.dtype)
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return _rot(q, cos, sin), _rot(k, cos, sin), v

    def post(self, state, attn):
        ml = self.midlayer
        h = state + ml.self_attn.o_proj(attn)
        return h + ml.mlp(ml.post_attention_layernorm(h))

    def logits(self, h):
        return self.lm_head(self.norm(h))

    # ------------------------------------------------------------------------------------------------ step 0
    def stable(self, taps, ids_next, window):
        """Teacher-forced step 0 over one trajectory: taps [S, 3, H], ids_next [S] (= ids[1:]) ->
        h0 [S, H], K0 / V0 [S, nkv, hd]. Query t sees keys (t - window, t]."""
        S = ids_next.shape[0]
        dev = self.fc.weight.device
        state = self.project(taps.to(dev))
        pos = torch.arange(S, device=dev)
        q, k, v = self.qkv(state, self.embed(ids_next), pos)
        band = _band(S, window, dev)
        g = self.nh // self.nkv
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.repeat_interleave(g, 1).transpose(0, 1)[None],
                                           v.repeat_interleave(g, 1).transpose(0, 1)[None], attn_mask=band,
                                           scale=self.scale)
        o = o[0].transpose(0, 1).reshape(S, -1)
        return self.post(state, o), k, v

    # ------------------------------------------------------------------------------------------------ training
    def ttt_loss(self, taps, ids, labels, k_steps=7, window=1024, decay=0.8, return_logits=False, soft=None,
                 soft_weight=0.0):
        """EAGLE-3 training-time test unrolled `k_steps` deep, batched.
        taps [B, S, 3, H]; ids [B, >= S + k_steps] (ids[t] = F[t], padded); labels [B, S] = P mapped to draft ids
        (-100 = ignore). soft = (idx [B, S, K] draft ids (-1 = outside the draft vocab), prob [B, S, K]) = the
        target's top-K distribution at each row (renormalised over in-vocab entries); the per-step loss is then
        (1 - soft_weight) * CE(argmax) + soft_weight * CE(soft target). Returns (weighted loss, [(correct, count)] per
        step[, per-step logits])."""
        B, S = labels.shape
        dev = self.fc.weight.device
        state = self.project(taps)
        pos = torch.arange(S, device=dev)
        band = _band(S, window, dev)
        eye = torch.eye(S, dtype=torch.bool, device=dev)
        g = self.nh // self.nkv
        keys, vals, stats, all_lg = [], [], [], []
        loss = 0.0
        for k in range(k_steps):
            q, kk, vv = self.qkv(state, self.embed(ids[:, 1 + k:1 + k + S]), pos + k)
            keys.append(kk.repeat_interleave(g, 2))
            vals.append(vv.repeat_interleave(g, 2))
            mask = torch.cat([band] + [eye] * k, dim=1)
            o = F.scaled_dot_product_attention(
                q.transpose(1, 2), torch.cat(keys, 1).transpose(1, 2), torch.cat(vals, 1).transpose(1, 2),
                attn_mask=mask, scale=self.scale)
            h = self.post(state, o.transpose(1, 2).reshape(B, S, -1))
            lab = torch.full_like(labels, -100)
            lab[:, :S - 1 - k] = labels[:, 1 + k:]
            lg = self.logits(h).float()
            if return_logits:
                all_lg.append(lg.detach())
            n = int((lab >= 0).sum())
            if n:
                hard = F.cross_entropy(lg.view(-1, lg.shape[-1]), lab.view(-1), ignore_index=-100,
                                       reduction="sum") / n
                if soft is not None and soft_weight > 0:
                    sidx, sp = soft
                    ti = torch.full_like(sidx, -1)
                    tp = torch.zeros_like(sp)
                    ti[:, :S - 1 - k] = sidx[:, 1 + k:]
                    tp[:, :S - 1 - k] = sp[:, 1 + k:]
                    tp = tp * (lab >= 0)[..., None]
                    lp = F.log_softmax(lg, -1).gather(-1, ti.clamp(min=0))
                    ns = max(int((tp.sum(-1) > 0).sum()), 1)
                    st = -(tp * lp * (ti >= 0)).sum() / ns
                    hard = (1 - soft_weight) * hard + soft_weight * st
                loss = loss + (decay ** k) * hard
                stats.append((int(((lg.argmax(-1) == lab) & (lab >= 0)).sum()), n))
            else:
                stats.append((0, 0))
            state = h
        return (loss, stats, all_lg) if return_logits else (loss, stats)

    # ------------------------------------------------------------------------------------------------ simulation
    @torch.no_grad()
    def tree_accept(self, h0, K0, V0, roots, truth, *, window, top_k=8, depth=6, total=15, chunk=64, far_fn=None,
                    mem=None, stop=None):
        """Accepted draft length from every root at once (lossless greedy verify of an EAGLE-3 dynamic tree).
        roots [R] (each >= 1, root token = ids[p]); truth [R, depth] target tokens at depths 1..depth (-1 = unknown).
        The tree is EAGLE-3 `topK_genrate`: top_k beams, depth - 1 expansions, the `total` best candidates by
        cumulative log-prob (ancestor-closed) are verified. Returns accepted [R] (0..depth).
        far_fn(roots_chunk) -> (Kf, Vf) [r, F, nkv, hd] (Kf RoPE-rotated): extra per-root keys every tree query also
        attends to (far-context oracle, far.py); None = the plain window-capped drafter.
        mem: far.FoldMemory-like, mem.attend(q, base) -> (lse, o) of an extra key set merged into every query's
        softmax by log-sum-exp (FOLD far memory); base = newest window key position of each root (p - 1).
        stop=(tau, d_min): adaptive depth (`depth` = D_max). After each candidate level d in [d_min, depth), a root's
        tree stops at d when no beam on the new frontier beats the `total`-th ranked candidate so far (branch and
        bound) or the best frontier beam's cumulative probability is below tau; its `total` nodes are then selected
        from the candidates of depths 1..d. Returns (accepted [R], stop depth [R]) instead."""
        out = [self._tree_chunk(h0, K0, V0, roots[i:i + chunk], truth[i:i + chunk], window, top_k, depth, total,
                                None if far_fn is None else far_fn(roots[i:i + chunk]), mem, stop)
               for i in range(0, roots.numel(), chunk)]
        if stop is not None:
            if not out:
                return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
            return torch.cat([a for a, _ in out]), torch.cat([d for _, d in out])
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.long)

    def _tree_chunk(self, h0, K0, V0, p, tr, window, k, depth, total, far=None, mem=None, stop=None):
        dev = h0.device
        R = p.numel()
        g = self.nh // self.nkv
        lo, hi = max(0, int(p.min()) - window), int(p.max())
        Ks, Vs = K0[lo:hi].float(), V0[lo:hi].float()
        jj = torch.arange(lo, hi, device=dev)
        smask = (jj[None] >= (p[:, None] - window)) & (jj[None] <= p[:, None] - 1)          # [R, nS]
        lh = h0[p - 1]
        lp = F.log_softmax(self.logits(lh).float(), -1)
        v, ix = lp.topk(k, dim=-1)
        tok, score = self.to_target(ix), v.clamp(max=0.0)
        match = tok == tr[:, :1]
        cand_s, cand_m, cand_l = [score], [match], [torch.ones_like(score)]
        if stop is not None:
            tau, d_min = stop
            done = torch.zeros(R, dtype=torch.bool, device=dev)
            acc_out = torch.zeros(R, dtype=torch.long, device=dev)
            dep_out = torch.full((R,), depth, dtype=torch.long, device=dev)

            def check(d, front):
                """Stop decision after candidate level d (front = the next level's beam scores [R, k])."""
                S_a, M_a, L_a = torch.cat(cand_s, 1), torch.cat(cand_m, 1), torch.cat(cand_l, 1)
                rk = S_a - 1e-6 * L_a
                tv, ti = rk.topk(min(total, rk.shape[1]), dim=-1)
                s_t = tv[:, -1] if rk.shape[1] >= total else torch.full((R,), float("-inf"), device=dev)
                active = (front > s_t[:, None]).any(-1)
                cond = (~active) | (front.amax(-1).exp() < tau)
                new = cond & ~done
                acc_out[new] = (L_a * M_a).gather(1, ti).amax(1).long()[new]
                dep_out[new] = d
                done.logical_or_(new)
            if d_min <= 1 < depth:
                check(1, score)
        hid = lh[:, None].expand(R, k, lh.shape[-1])
        ancK, ancV = [], []
        for s in range(depth - 1):
            d = s + 2
            q, kk, vv = self.qkv(hid, self.embed(tok), (p[:, None] + s).expand(R, k))
            ancK.append(kk)
            ancV.append(vv)
            Kt, Vt = torch.stack(ancK, 2).float(), torch.stack(ancV, 2).float()           # [R, k, A, nkv, hd]
            qg = q.view(R, k, self.nkv, g, self.hd).float()
            s_st = torch.einsum("rkngd,snd->rkngs", qg, Ks) * self.scale
            s_st = s_st.masked_fill(~smask[:, None, None, None, :], float("-inf"))
            s_tr = torch.einsum("rkngd,rkand->rknga", qg, Kt) * self.scale
            nS = Ks.shape[0]
            if far is None and mem is None:
                pr = torch.softmax(torch.cat([s_st, s_tr], -1), -1)
                o = torch.einsum("rkngs,snd->rkngd", pr[..., :nS], Vs) + \
                    torch.einsum("rknga,rkand->rkngd", pr[..., nS:], Vt)
            elif mem is not None:
                nA = Kt.shape[2]
                parts = [s_st, s_tr]
                if far is not None:
                    Kf, Vf = far[0].float(), far[1].float()
                    parts.append(torch.einsum("rkngd,rfnd->rkngf", qg, Kf) * self.scale)
                S = torch.cat(parts, -1)
                lse_g, o_g = mem.attend(qg, p - 1)
                M = torch.maximum(S.amax(-1), lse_g)
                w = torch.exp(S - M[..., None])
                wg = torch.exp(lse_g - M)
                o = torch.einsum("rkngs,snd->rkngd", w[..., :nS], Vs) + \
                    torch.einsum("rknga,rkand->rkngd", w[..., nS:nS + nA], Vt) + wg[..., None] * o_g
                if far is not None:
                    o = o + torch.einsum("rkngf,rfnd->rkngd", w[..., nS + nA:], Vf)
                o = o / (w.sum(-1) + wg)[..., None]
            else:
                Kf, Vf = far[0].float(), far[1].float()
                s_far = torch.einsum("rkngd,rfnd->rkngf", qg, Kf) * self.scale
                pr = torch.softmax(torch.cat([s_st, s_tr, s_far], -1), -1)
                nA = Kt.shape[2]
                o = torch.einsum("rkngs,snd->rkngd", pr[..., :nS], Vs) + \
                    torch.einsum("rknga,rkand->rkngd", pr[..., nS:nS + nA], Vt) + \
                    torch.einsum("rkngf,rfnd->rkngd", pr[..., nS + nA:], Vf)
            hn = self.post(hid, o.to(hid.dtype).reshape(R, k, -1))
            clp = F.log_softmax(self.logits(hn).float(), -1)
            cv, ci = clp.topk(k, dim=-1)                                                       # [R, k, k]
            ctok = self.to_target(ci)
            cs = score[:, :, None] + cv.clamp(max=0.0)
            cm = match[:, :, None] & (ctok == tr[:, d - 1, None, None])
            cand_s.append(cs.reshape(R, -1))
            cand_m.append(cm.reshape(R, -1))
            cand_l.append(torch.full_like(cand_s[-1], float(d)))
            if s < depth - 2:
                score, si = cs.reshape(R, -1).topk(k, dim=-1)
                par = si // k
                gat = lambda x: torch.gather(x, 1, par.view(R, k, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))
                hid = gat(hn)
                tok = torch.gather(ctok.reshape(R, -1), 1, si)
                match = torch.gather(cm.reshape(R, -1), 1, si)
                ancK = [gat(a) for a in ancK]
                ancV = [gat(a) for a in ancV]
                if stop is not None and d >= d_min:
                    check(d, score)
        S_all, M_all, L_all = torch.cat(cand_s, 1), torch.cat(cand_m, 1), torch.cat(cand_l, 1)
        sel = (S_all - 1e-6 * L_all).topk(min(total, S_all.shape[1]), dim=-1).indices
        acc = (L_all * M_all).gather(1, sel).amax(1).long()
        if stop is not None:
            return torch.where(done, acc_out, acc), dep_out
        return acc

    # ------------------------------------------------------------------------------------------------ loading
    @classmethod
    def from_eagle(cls, path, embed=None, device="cpu", dtype=torch.bfloat16):
        p = Path(path)
        cfg = DraftConfig.from_eagle_json(json.loads((p / "config.json").read_text()))
        m = cls(cfg, embed)
        if (p / "pytorch_model.bin").exists():
            sd = torch.load(p / "pytorch_model.bin", map_location="cpu", weights_only=True)
        else:
            from safetensors.torch import load_file
            sd = load_file(str(p / "model.safetensors"))
        sd = {k: v for k, v in sd.items() if not k.startswith("embed_tokens.")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"EAGLE-3 checkpoint mismatch: missing {missing}, unexpected {unexpected}")
        return m.to(device=device, dtype=dtype).eval()

    def save(self, path):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().to("cpu", torch.bfloat16 if v.is_floating_point() else v.dtype)
                    for k, v in self.state_dict().items()}, p / "pytorch_model.bin")
        d = asdict(self.cfg)
        d["max_position_embeddings"] = 2048
        (p / "config.json").write_text(json.dumps(d, indent=1))


def _band(S, window, dev):
    t = torch.arange(S, device=dev)
    return (t[None, :] <= t[:, None]) & (t[None, :] > t[:, None] - window)


def load_target_embedding(model_dir, device="cpu", dtype=torch.bfloat16):
    """The target's input embedding (frozen) from its safetensors shards."""
    from safetensors import safe_open
    p = Path(model_dir)
    idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    name = "model.embed_tokens.weight"
    with safe_open(str(p / idx[name]), framework="pt") as f:
        w = f.get_tensor(name)
    e = nn.Embedding(w.shape[0], w.shape[1], _weight=w.to(dtype))
    e.weight.requires_grad_(False)
    return e.to(device)


# ---------------------------------------------------------------------------------------------- reference (tests)
@torch.no_grad()
def draft_tree_ref(m, taps, ids, p, window, top_k, depth, total):
    """Plain per-root EAGLE-3 draft (explicit KV lists, one node at a time) for testing `tree_accept`.
    Returns (tokens, parents, levels) of the selected nodes (root excluded, parents index into the list, -1 = root)."""
    S = p
    state = m.project(taps[:S])
    pos = torch.arange(S)
    q, k, v = m.qkv(state, m.embed(ids[1:S + 1]), pos)
    keys, vals = [], []
    h_last = None
    for t in range(S):                       # stable pass, one query at a time over a sliding window
        keys.append(k[t])
        vals.append(v[t])
        lo = max(0, t - window + 1)
        o = _attend(m, q[t], torch.stack(keys[lo:t + 1]), torch.stack(vals[lo:t + 1]))
        h_last = m.post(state[t], o)
    stk, stv = torch.stack(keys[max(0, S - window):S]), torch.stack(vals[max(0, S - window):S])
    nodes = []                               # dicts: tok, score, level, parent(node idx or -1), hid, k, v
    lp = F.log_softmax(m.logits(h_last).float(), -1)
    vv, ii = lp.topk(top_k)
    beams = []
    for j in range(top_k):
        nodes.append({"tok": int(m.to_target(ii[j])), "score": float(min(vv[j], 0.0)), "level": 1, "parent": -1,
                      "hid": h_last})
        beams.append(len(nodes) - 1)
    for s in range(depth - 1):
        children = []
        for b in beams:
            nd = nodes[b]
            qq, kk, vvv = m.qkv(nd["hid"], m.embed(torch.tensor(nd["tok"])), torch.tensor(S + s))
            nd["k"], nd["v"] = kk, vvv
            chain, c = [], b                 # tree ancestors that ran a forward (levels >= 1 at steps < s), + self
            while c != -1:
                if "k" in nodes[c]:
                    chain.append(c)
                c = nodes[c]["parent"]
            ks = torch.cat([stk, torch.stack([nodes[c]["k"] for c in reversed(chain)])])
            vs = torch.cat([stv, torch.stack([nodes[c]["v"] for c in reversed(chain)])])
            hn = m.post(nd["hid"], _attend(m, qq, ks, vs))
            clp = F.log_softmax(m.logits(hn).float(), -1)
            cv, ci = clp.topk(top_k)
            for j in range(top_k):
                children.append((nd["score"] + float(min(cv[j], 0.0)), b, int(m.to_target(ci[j])), hn))
        for sc, b, tk, hn in children:
            nodes.append({"tok": tk, "score": sc, "level": s + 2, "parent": b, "hid": hn})
        if s < depth - 2:
            first_child = len(nodes) - len(children)
            order = sorted(range(len(children)), key=lambda i: -children[i][0])[:top_k]
            beams = [first_child + i for i in sorted(order, key=lambda i: -children[i][0])]
    rank = sorted(range(len(nodes)), key=lambda i: -(nodes[i]["score"] - 1e-6 * nodes[i]["level"]))[:total]
    sel = sorted(rank)
    return [nodes[i]["tok"] for i in sel], [nodes[i]["parent"] for i in sel], [nodes[i]["level"] for i in sel], sel


def _attend(m, q, ks, vs):
    """q [nh, hd], ks / vs [n, nkv, hd] -> [nh * hd]."""
    g = m.nh // m.nkv
    kr = ks.repeat_interleave(g, dim=1).float()
    vr = vs.repeat_interleave(g, dim=1).float()
    sc = torch.einsum("hd,nhd->hn", q.float(), kr) * m.scale
    o = torch.einsum("hn,nhd->hd", torch.softmax(sc, -1), vr)
    return o.to(q.dtype).reshape(-1)


def accept_from_tree(tokens, parents, levels, sel, truth):
    """Longest root path of a (tokens, parents) tree equal to truth[0..]. parents index into the node list `sel`
    (by original node id)."""
    ok = {}
    best = 0
    for i, nid in enumerate(sel):
        par = parents[i]
        lv = levels[i]
        parent_ok = par == -1 or ok.get(par, False)
        good = parent_ok and lv - 1 < len(truth) and tokens[i] == truth[lv - 1]
        ok[nid] = good
        if good:
            best = max(best, lv)
    return best
