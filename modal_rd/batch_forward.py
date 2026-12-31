"""Many short prompts at once through the patched model (dense attention), for judging pieces of text one by one.

Right-padded batches need no mask: attention is causal, so padding after a prompt's last token cannot change it.
"""
import torch
import torch.nn.functional as F


def _rope(x, cos, sin):
    """x [B, heads, L, d]; cos / sin [L, d]."""
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


@torch.inference_mode()
def hidden_states(model, seqs):
    """Final hidden states [B, L, hidden] (normed) of token-id lists `seqs`, right-padded to the longest."""
    dev, L = model.lm_head.weight.device, max(map(len, seqs))
    ids = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s, device=dev)
    h = model.model.embed_tokens(ids)
    cos, sin = model.model.rotary_emb(h[:1], torch.arange(L, device=dev)[None])
    cos, sin = cos[0], sin[0]
    for layer in model.model.layers:
        a = layer.self_attn
        x = layer.input_layernorm(h)
        q = _rope(a.q_proj(x).view(len(seqs), L, a.num_heads, a.head_dim).transpose(1, 2), cos, sin)
        k = _rope(a.k_proj(x).view(len(seqs), L, a.num_kv_heads, a.head_dim).transpose(1, 2), cos, sin)
        v = a.v_proj(x).view(len(seqs), L, a.num_kv_heads, a.head_dim).transpose(1, 2)
        g = a.num_heads // a.num_kv_heads
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=True,
                                           scale=a.scaling)
        h = h + a.o_proj(o.transpose(1, 2).reshape(len(seqs), L, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return model.model.norm(h)


@torch.inference_mode()
def last_logits(model, seqs, tokens, max_tokens=32768):
    """FP32 CPU [len(seqs), len(tokens) + 1]: each prompt's next-token logits for `tokens`, then its top-1 token id.
    Batched by similar length, at most `max_tokens` padded tokens at a time."""
    out = torch.empty(len(seqs), len(tokens) + 1)
    for batch in batches([len(s) for s in seqs], max_tokens):
        h = hidden_states(model, [seqs[i] for i in batch])
        last = h[torch.arange(len(batch)), [len(seqs[i]) - 1 for i in batch]]
        lg = model.lm_head(last).float()
        out[batch] = torch.cat([lg[:, tokens], lg.argmax(-1)[:, None].float()], 1).cpu()
    return out


@torch.inference_mode()
def answer_logp(model, seqs, n_last, max_tokens=32768):
    """FP32 CPU [len(seqs)]: log-probability of each prompt's last `n_last` tokens given what comes before them."""
    out = torch.empty(len(seqs))
    for batch in batches([len(s) for s in seqs], max_tokens):
        h = hidden_states(model, [seqs[i] for i in batch])
        for b, i in enumerate(batch):
            m = len(seqs[i])
            lp = model.lm_head(h[b, m - n_last - 1:m - 1]).float().log_softmax(-1)
            out[i] = lp.gather(1, torch.as_tensor(seqs[i][-n_last:], device=lp.device)[:, None]).sum().cpu()
    return out


def batches(lengths, max_tokens):
    """Indices grouped shortest first, each group at most `max_tokens` after padding."""
    out, cur = [], []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if cur and lengths[i] * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out
