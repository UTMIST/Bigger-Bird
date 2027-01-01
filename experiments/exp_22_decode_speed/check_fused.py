"""Parity of FusedDecoder against StaticDecoder (the production graph-decode step) on a real-weight layer slice.

Both decoders start from the same random cache of n tokens and the same input token, then:
  1. one eager step each: compare the K/V each layer wrote into the new slot and the produced token;
  2. `steps` greedy tokens each (CUDA graphs): compare the token streams.
Random caches make attention flat, so the slice's logits are close to tied; token agreement over many steps is a
strict test.

  python -m experiments.exp_22_decode_speed.check_fused --layers 2 --n 4096 --steps 64
"""
import argparse

import torch

from experiments.exp_22_decode_speed.bench_step import make_decoder
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
from experiments.exp_22_decode_speed.model_slice import load_slice
from bigger_bird.attention.graph_decode import StaticDecoder


def fp32_step(model, dec, token, n):
    """FP32 reference of one decode step over dec's cache (first n slots) + the new token: final hidden, logits."""
    import torch.nn.functional as F
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    lin = lambda x, m: F.linear(x, m.weight.float() if hasattr(m, "weight") else m.dequantized().float())
    def norm(x, m):
        return m.weight.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + m.variance_epsilon))
    h = model.model.embed_tokens.weight[token].float()[None]
    pos = torch.tensor([[n]], device=h.device)
    cos, sin = model.model.rotary_emb(h[None], pos)
    cos, sin = cos.float(), sin.float()
    # HF casts cos/sin to bf16 even in the reference; recompute in fp32 instead
    inv = model.model.rotary_emb.inv_freq.float()
    f = torch.cat([inv * n, inv * n])
    cos, sin = f.cos()[None, None], f.sin()[None, None]
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        x = norm(h, layer.input_layernorm)
        q = lin(x, a.q_proj).view(1, 1, dec.h, dec.d).transpose(1, 2)
        k = lin(x, a.k_proj).view(1, 1, dec.hk, dec.d).transpose(1, 2)
        v = lin(x, a.v_proj).view(1, dec.hk, dec.d)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        K = torch.cat([dec.k[i][:, :n].float(), k[0]], 1)
        V = torch.cat([dec.v[i][:, :n].float(), v.transpose(0, 1)], 1)
        att = F.scaled_dot_product_attention(q, K[None], V[None], scale=a.scaling, enable_gqa=True)
        h = h + lin(att.reshape(1, -1), a.o_proj)
        x = norm(h, layer.post_attention_layernorm)
        h = h + lin(F.silu(lin(x, layer.mlp.gate_proj)) * lin(x, layer.mlp.up_proj), layer.mlp.down_proj)
    x = norm(h, model.model.norm)
    logits = torch.cat([F.linear(x, w.float()) for w in model.lm_head.weight.split(16384)], -1)
    return logits[0]


def bf16_logits(model, dec, fused):
    """Logits of one step of `dec` (not advancing it): stock via HF modules, fused via its kernels."""
    saved = dec._state()
    if fused:
        from experiments.exp_22_decode_speed import fused_kernels as fk
        cap = {}
        orig = fk.head_argmax
        def grab(x, g, w, pv, pi, *, eps):
            cap["h"] = x.clone()
            orig(x, g, w, pv, pi, eps=eps)
        fk.head_argmax = grab
        dec.step()
        fk.head_argmax = orig
        logits = model.lm_head(model.model.norm(cap["h"][None]))[0].float()
    else:
        cap = {}
        hk = model.model.norm.register_forward_hook(lambda m, i, o: cap.setdefault("h", o.clone()))
        dec.step()
        hk.remove()
        logits = model.lm_head(cap["h"])[0, -1].float()
    dec._restore(saved)
    return logits


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--ref", type=int, default=0, help="also compare logits with an FP32 step on this many tokens")
    a = p.parse_args(argv)
    model = load_slice(a.layers)
    if a.fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    torch.manual_seed(0)
    ref = make_decoder(model, a.n, StaticDecoder)
    fus = make_decoder(model, a.n, FusedDecoder)
    with torch.inference_mode():
        for i in range(len(ref.k)):
            fus.k[i].copy_(ref.k[i])
            fus.v[i].copy_(ref.v[i])
        for t in range(a.ref):
            tok = 1000 + 37 * t
            ref.feed(tok); fus.feed(tok)
            r32 = fp32_step(model, ref, tok, a.n)
            ls, lf = bf16_logits(model, ref, False), bf16_logits(model, fus, True)
            es, ef = (ls - r32).abs().max().item(), (lf - r32).abs().max().item()
            print(f"token {tok}: max |logit - fp32| stock {es:.3f}, fused {ef:.3f}; argmax fp32 {r32.argmax().item()} "
                  f"stock {ls.argmax().item()} fused {lf.argmax().item()}; stock vs fused {(ls - lf).abs().max().item():.3f}")
        ref.feed(1000); fus.feed(1000)
        ref.step()
        fus.step()
        torch.cuda.synchronize()
        ok = True
        for i in range(len(ref.k)):
            for name, x, y in (("k", ref.k[i][:, a.n], fus.k[i][:, a.n]), ("v", ref.v[i][:, a.n], fus.v[i][:, a.n])):
                err = (x.float() - y.float()).abs().max().item()
                rel = err / x.float().abs().max().item()
                same = (x == y).float().mean().item()
                print(f"layer {i} {name}: max abs err {err:.3e} (rel {rel:.2e}), bit-identical {same:.1%}")
                ok &= rel < 2e-2
        t_ref, t_fus = int(ref.out[0]), int(fus.out[0])
        print(f"step 1 token: stock {t_ref}, fused {t_fus}")
        ok &= t_ref == t_fus
        for d in (ref, fus):
            d.capture()
        ref.run(a.steps)
        fus.run(a.steps)
        a_ref, a_fus = ref.generated(), fus.generated()
        agree = next((j for j, (x, y) in enumerate(zip(a_ref, a_fus)) if x != y), len(a_ref))
        print(f"graph decode: {len(a_ref)} tokens, identical prefix {agree}")
        print("stock:", a_ref[:24])
        print("fused:", a_fus[:24])
        print("PASS" if ok and agree == len(a_ref) else "CHECK")


if __name__ == "__main__":
    main()
