"""LaunchDecoder: exp 22 FusedDecoder with PDL launches and fewer kernels per token (exp 30).

  LaunchDecoder(model, capacity, pdl=None, fuse_attn=False, fuse_head=False, prefetch=False, early=False)

pdl=None picks PDL when the GPU is sm90+ and Triton has griddepcontrol; pdl=True on an older GPU warns and falls
back to plain launches (same kernels as exp 22, bit for bit). fuse_attn merges the split-K partials in the attention
kernel (5 kernels per layer instead of 6); fuse_head does lm_head + argmax + step bookkeeping in one kernel. Both are
exact but measured slower on an RTX 3080 (the serial last-program tail costs more than the ~1-3 us kernel it
removes; see README), so they are off by default.
Same interface and state as FusedDecoder / StaticDecoder, so `bigger_bird.attention.graph_decode.set_decoder_class(LaunchDecoder)`
works unchanged.
"""
import torch

from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
from experiments.exp_30_launch import pdl_kernels as pk
from experiments.exp_30_launch.launch_policy import resolve_pdl


class LaunchDecoder(FusedDecoder):
    def __init__(self, model, capacity, turbo=None, pdl=None, fuse_attn=False, fuse_head=False, prefetch=False,
                 early=False):
        super().__init__(model, capacity, turbo)
        dev = self.hbuf.device
        self.opts = pk.Opts(pdl=resolve_pdl(pdl, dev), early=early, prefetch=prefetch)
        self.fuse_attn, self.fuse_head = fuse_attn, fuse_head
        # last-program tickets; the last program resets its counter, so they stay zero between kernels / replays
        self.cnt_attn = torch.zeros(self.hk, device=dev, dtype=torch.int32)
        self.cnt_head = torch.zeros(1, device=dev, dtype=torch.int32)

    def kernels_per_token(self):
        return len(self.w) * (5 if self.fuse_attn else 6) + (1 if self.fuse_head else 2)

    def step(self):
        g = self.h // self.hk
        fp8 = self.w[0]["qkv_s"] is not None
        o = self.opts
        cnt = self.cnt_attn if self.fuse_attn else None
        for i, w in enumerate(self.w):
            pk.qkv_rope(self.hbuf, w["ln1"], w["qkv"], w["qkv_s"], self.inv_freq, self.position, self.length,
                        self.qbuf, self.k[i], self.v[i], nq=self.h, nkv=self.hk, d=self.d, eps=self.eps,
                        rot_scale=self.rot_scale, fp8=fp8, opts=o)
            pk.attention(self.qbuf, self.k[i], self.v[i], self.length, self.pm, self.pl, self.po, self.obuf,
                         splits=self.splits, split_len=self.split_len, groups=g, scale=w["scaling"], opts=o,
                         cnt=cnt)
            pk.gemv_residual(self.obuf, w["o"], w["o_s"], self.hbuf, "o", fp8=fp8, opts=o)
            pk.gate_up(self.hbuf, w["ln2"], w["gu"], w["gu_s"], self.act, eps=self.eps, fp8=fp8, opts=o)
            pk.gemv_residual(self.act, w["dn"], w["dn_s"], self.hbuf, "down", fp8=fp8, opts=o)
        embed = self.embed_w is not None
        if self.fuse_head:
            pk.head_finish(self.hbuf, self.norm_w, self.head_w, self.pv, self.pi, self.cnt_head, self.embed_w,
                           self.out, self.token, self.position, self.length, self.step_i, eps=self.eps, embed=embed,
                           opts=o)
        else:
            pk.head_argmax(self.hbuf, self.norm_w, self.head_w, self.pv, self.pi, eps=self.eps, opts=o)
            pk.finish(self.pv, self.pi, self.embed_w, self.hbuf, self.out, self.token, self.position, self.length,
                      self.step_i, embed=embed, opts=o)


def replicate_layers(dec, layers):
    """Benchmark helper: make `dec` run `layers` decoder layers that all share layer 0's weights (each with its own
    KV cache). A layer's weights (>= 218 MB) are far larger than L2, so every layer still streams them from DRAM:
    the step does the work of a `layers`-deep model on a GPU that only holds one layer. Not for generation."""
    dev, dt = dec.kall.device, dec.kall.dtype
    dec.w = [dec.w[0]] * layers
    dec.kall = torch.zeros(layers, dec.hk, dec.capacity, dec.d, device=dev, dtype=dt)
    dec.vall = torch.zeros_like(dec.kall)
    dec.k, dec.v = list(dec.kall.unbind(0)), list(dec.vall.unbind(0))
    return dec
