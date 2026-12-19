"""Self-speculative decoding with an INT4 copy of the target as the drafter (reference implementation, HF models).

  drafter = make_int4_drafter(model)            # same model, W4A16 g128 weights (Triton kernel on CUDA)
  out, stats = speculative_generate(model, drafter, prompt_ids, max_new, template=chain_template(4), window=None)

Each step: the drafter expands a static template (sim.py format, (parent, rank) nodes) depth by depth from the last
committed token (one drafter forward per depth over that depth's nodes, top-k of each), then the target verifies
root + all nodes in one forward with a tree attention mask, accepts the longest root path whose tokens equal its own
greedy predictions and emits that path plus its next prediction. The output is the target's greedy output whatever
the drafter does (tests check this). The drafter keeps its own KV; `window` restricts its attention to the first SINK
tokens plus the last `window` (a sliding window: drafter attention cost O(window) at any context length).

This is the correctness reference, not the fast path: caches are cropped back to the committed prefix after every
forward and the accepted tokens are re-fed next step (exp 22's TreeDecoder compacts in place inside a CUDA graph).
"""
import copy

import torch
import torch.nn as nn
from transformers import DynamicCache

from experiments.exp_26_int4_draft import quant as Q

SINK = 64


class Int4Linear(nn.Module):
    """nn.Linear with W4A16 g128 weights: the Triton kernel on CUDA, dequantize + matmul elsewhere."""

    def __init__(self, linear, clip=None):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.q = Q.rtn_quantize(linear.weight.detach().float(), clip)
        self.bias = linear.bias
        self.dtype = linear.weight.dtype
        self._deq = None

    def forward(self, x):
        if x.is_cuda:
            try:
                from experiments.exp_26_int4_draft.kernel import w4_matmul
                q = self.q if self.q.codes.is_cuda else self.q.to(x.device)
                self.q = q
                y = w4_matmul(x, q, out_dtype=x.dtype)
                return y if self.bias is None else y + self.bias
            except ImportError:
                pass
        if self._deq is None or self._deq.device != x.device:
            self._deq = Q.dequantize(self.q.to(x.device), torch.float32).to(x.dtype)
        return nn.functional.linear(x, self._deq, self.bias)


def make_int4_drafter(model, lm_head=True):
    """Deep copy of an HF Llama-style model with every decoder projection (and lm_head) as Int4Linear."""
    d = copy.deepcopy(model)
    for layer in d.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, Int4Linear(child))
    if lm_head:
        if d.lm_head.weight is d.model.embed_tokens.weight:          # tied: keep the embedding exact
            d.lm_head = nn.Linear(d.lm_head.in_features, d.lm_head.out_features, bias=False)
            d.lm_head.weight = nn.Parameter(model.model.embed_tokens.weight.detach().clone())
        d.lm_head = Int4Linear(d.lm_head)
    return d.eval()


def _forward(model, cache, cached, new_ids, new_pos, anc, window=None, sink=SINK):
    """Forward `new_ids` (committed tokens then tree nodes) after `cached` cached tokens.

    new_pos: absolute positions; anc [n_new, n_new] bool: which new tokens each new token sees (causal for the
    committed part, ancestors for tree nodes). Returns logits [n_new, V]; the cache is cropped back to `cached`."""
    dev = next(model.parameters()).device
    n = len(new_ids)
    pos = torch.tensor(new_pos, device=dev)
    kpos = torch.arange(cached, device=dev)
    old = (kpos[None, :] <= pos[:, None])
    if window is not None:
        old &= (kpos[None, :] < sink) | (pos[:, None] - kpos[None, :] < window)
    new_keys = anc.to(dev)
    if window is not None:
        new_keys = new_keys & ((pos[None, :] < sink) | (pos[:, None] - pos[None, :] < window))
    mask = torch.cat([old, new_keys], 1)[None, None]
    out = model(input_ids=torch.tensor([new_ids], device=dev), position_ids=pos[None], attention_mask=mask,
                past_key_values=cache, use_cache=True)
    cache.crop(cached)
    return out.logits[0].float()


def _tree(template):
    parents = [-1] + [0 if p == -1 else p + 1 for p, _ in template]       # node 0 = root
    depth = [0]
    for p in parents[1:]:
        depth.append(depth[p] + 1)
    return parents, depth


def _anc_block(parents, n_committed):
    """[n_committed + T, n_committed + T] visibility: causal among committed, root = last committed, tree ancestors."""
    T = len(parents)
    n = n_committed - 1 + T
    m = torch.zeros(n, n, dtype=torch.bool)
    c = n_committed - 1
    m[:c + 1, :c + 1] = torch.tril(torch.ones(c + 1, c + 1, dtype=torch.bool))
    for i in range(1, T):
        m[c + i, :c + 1] = True
        j = i
        while j > 0:
            m[c + i, c + j] = True
            j = parents[j]
    return m


def _commit(model, cache, cached, ids, upto, window=None, sink=SINK):
    """Append the KV of ids[cached:upto] (committed tokens) to the cache; returns the new cached length."""
    if upto <= cached:
        return cached
    dev = next(model.parameters()).device
    q = torch.arange(cached, upto, device=dev)[:, None]
    k = torch.arange(upto, device=dev)[None, :]
    m = k <= q
    if window is not None:
        m &= (k < sink) | (q - k < window)
    model(input_ids=torch.tensor([ids[cached:upto]], device=dev), position_ids=q.T, attention_mask=m[None, None],
          past_key_values=cache, use_cache=True)
    return upto


@torch.inference_mode()
def speculative_generate(target, drafter, prompt_ids, max_new, template, window=None, eos=(), sink=SINK):
    """Greedy output of `target` for prompt_ids (list), drafted by `drafter` with a static template.
    Returns (tokens, {"steps", "accepted", "tokens_per_step"})."""
    parents, depth = _tree(template)
    T = len(parents)
    children = {}
    for i in range(1, T):
        children.setdefault(parents[i], []).append(i)
    ranks = [None] + [r for _, r in template]
    ids = list(prompt_ids)
    tc, dc = DynamicCache(), DynamicCache()
    t_cached = d_cached = 0
    out, steps, accepted = [], 0, 0
    while len(out) < max_new:
        root_pos = len(ids) - 1
        d_cached = _commit(drafter, dc, d_cached, ids, root_pos, window, sink)
        t_cached = _commit(target, tc, t_cached, ids, root_pos)
        # ---- draft: expand the template depth by depth (one drafter forward per depth)
        toks = [ids[-1]] + [None] * (T - 1)
        for d in range(max(depth)):
            nodes = [0] + [i for i in range(1, T) if depth[i] <= d and toks[i] is not None]
            sub_par = [-1] + [nodes.index(parents[i]) for i in nodes[1:]]
            lg = _forward(drafter, dc, d_cached, [toks[i] for i in nodes], [root_pos + depth[i] for i in nodes],
                          _anc_block(sub_par, 1), window, sink)
            for k, i in enumerate(nodes):
                if depth[i] == d and i in children:
                    top = lg[k].topk(max(ranks[c] for c in children[i]) + 1).indices.tolist()
                    for c in children[i]:
                        toks[c] = top[ranks[c]]
        # ---- verify: root + tree in one target forward
        live = [0] + [i for i in range(1, T) if toks[i] is not None]
        sub_par = [-1] + [live.index(parents[i]) for i in live[1:]]
        lg = _forward(target, tc, t_cached, [toks[i] for i in live], [root_pos + depth[i] for i in live],
                      _anc_block(sub_par, 1))
        pred = lg.argmax(-1).tolist()
        cur, path = 0, []
        while True:
            nxt = [k for k in range(1, len(live)) if sub_par[k] == cur and toks[live[k]] == pred[cur]]
            if not nxt:
                break
            cur = nxt[0]
            path.append(toks[live[cur]])
        steps += 1
        accepted += len(path)
        for t in path + [pred[cur]]:
            ids.append(t)
            out.append(t)
            if t in eos or len(out) >= max_new:
                return out, {"steps": steps, "accepted": accepted, "tokens_per_step": len(out) / steps}
    return out, {"steps": steps, "accepted": accepted, "tokens_per_step": len(out) / steps}


@torch.inference_mode()
def greedy_reference(model, prompt_ids, max_new, eos=()):
    ids = list(prompt_ids)
    dev = next(model.parameters()).device
    out = []
    for _ in range(max_new):
        t = int(model(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].argmax())
        ids.append(t)
        out.append(t)
        if t in eos:
            break
    return out
