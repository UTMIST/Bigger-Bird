"""Is dense SDPA exact at multi-million-token lengths? (stage C, before trusting the 4M dense baseline)

For n in --lengths: random BF16 Q/K/V in the HF layout ([n, heads, d] storage), plus one planted key far back
(position 0.85 n) that the last query of every head matches strongly, with a distinctive value. The last 256 query
rows of causal SDPA (default dispatch and each backend) are compared with the Triton kernel in exact mode
(front 0, window n, no routes; int64 addressing), and the last row with the planted value.

  BB_GPU=B200 modal run bigger_bird/runtime/app.py --module experiments.prefill.sdpa_check --args "--lengths 2000000,2200000,4039633"
"""
import argparse
import json

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from bigger_bird.kernels.bigger_bird_flash import bigger_bird_flash

H, HK, D = 32, 8, 128


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", default="1000000,2000000,2200000,4039633")
    a = p.parse_args()
    g = H // HK
    for n in map(int, a.lengths.split(",")):
        torch.manual_seed(0)
        q = torch.randn(n, H, D, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        pos = int(0.85 * n)
        with torch.no_grad():
            for h in range(HK):
                qa = q[h * g:(h + 1) * g, -1].float().mean(0)
                k[h, pos] = (qa / qa.norm() * 40).to(k.dtype)        # logit ~ 40 * |q| / sqrt(d) for the last query
                v[h, pos] = 8.0
        none = torch.full((H, 1, 1), -1, dtype=torch.int32, device="cuda")
        ref = bigger_bird_flash(q[:, -256:], k, v, none, front=0, window=n, token_mask=None, route_chunk=None,
                                num_heads=H, kv_groups=g, scale=D ** -0.5).float()         # [H, 256, D]
        rep = {"n": n, "planted_pos": pos, "ref_last_row_mean": float(ref[:, -1].mean())}
        for name, be in (("default", None), ("flash", [SDPBackend.FLASH_ATTENTION]),
                         ("efficient", [SDPBackend.EFFICIENT_ATTENTION]), ("cudnn", [SDPBackend.CUDNN_ATTENTION])):
            try:
                def run():
                    return F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, scale=D ** -0.5,
                                                          enable_gqa=True)
                if be is None:
                    out = run()
                else:
                    with sdpa_kernel(be):
                        out = run()
                tail = out[0, :, -256:].float()
                del out
                torch.cuda.empty_cache()
                diff = (tail - ref).abs()
                rep[name] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                             "last_row_mean": float(tail[:, -1].mean())}
            except Exception as exc:
                rep[name] = {"error": str(exc).splitlines()[0][:160]}
        print("SDPA", json.dumps(rep), flush=True)
        del q, k, v, ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
