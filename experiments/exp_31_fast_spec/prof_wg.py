"""One wg_read call at N tokens (for ncu): python -m experiments.exp_31_fast_spec.prof_wg [N] [T] [kernel]."""
import sys

import torch

from bigger_bird.attention.turbo_kv import TurboQuantizer

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1048576
t = int(sys.argv[2]) if len(sys.argv) > 2 else 16
which = sys.argv[3] if len(sys.argv) > 3 else "wg"
hk, h, d = 8, 32, 128
cap = n + 32
quant = TurboQuantizer(d, 4, "cuda", seed=0)
rot = quant.rot.float().contiguous()
kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
kn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
vn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
length = torch.tensor([n], dtype=torch.int64, device="cuda")
q = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
if which == "wg":
    from experiments.exp_31_fast_spec.wg_read import wg_causal_decode as f
    kw = {}
else:
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode as f
    kw = {"tile_mode": "v8"}
for _ in range(3):
    f(q, kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length, **kw)
torch.cuda.synchronize()
