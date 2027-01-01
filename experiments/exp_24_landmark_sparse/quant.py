"""The TurboKV quantizer (bigger_bird/attention/turbo_kv.py) on a machine without Triton.

bigger_bird.attention.turbo_kv imports bigger_bird.kernels.turbo_decode, which needs Triton at import time. The quantizer itself (rotation,
norms, 4-bit codes) is plain PyTorch, so when Triton is missing a stand-in module is installed for the import only;
the CUDA decode kernel is never called here.
"""
import importlib
import math
import sys
from unittest import mock

import torch

def _turbo_kv():
    try:
        return importlib.import_module("bigger_bird.attention.turbo_kv")
    except ModuleNotFoundError as e:
        if e.name != "triton":
            raise
    stub = mock.MagicMock()
    fake = {"triton": stub, "triton.language": stub.language, "triton.testing": stub.testing}
    with mock.patch.dict(sys.modules, fake):
        sys.modules.pop("bigger_bird.kernels.turbo_decode", None)
        mod = importlib.import_module("bigger_bird.attention.turbo_kv")
    sys.modules.pop("bigger_bird.kernels.turbo_decode", None)        # never leave the stubbed kernel module importable
    return mod

def quantizer(d, bits=4, seed=0, device="cpu", uniform=True):
    """bigger_bird.attention.turbo_kv.TurboQuantizer (evenly spaced 4-bit codebook by default, as the 1M cache)."""
    return _turbo_kv().TurboQuantizer(d, bits, device, seed=seed, uniform=uniform)

def rotated(quant, packed, norm):
    """Packed codes + norms -> dequantized vectors in the rotated space, y_hat = c[code] * |y| / sqrt(d) (fp32).
    Attention over y_hat with a rotated query equals attention over x_hat (q . x_hat = (q R) . y_hat)."""
    codes = torch.cat([packed & 15, packed >> 4], -1).long()
    return quant.c[codes] * (norm.float()[..., None] / math.sqrt(quant.d))

def compress(quant, x):
    """[..., d] -> (codes, norms, rotated dequantized fp32 [..., d])."""
    codes, norms = quant.encode(x)
    return codes, norms, rotated(quant, codes, norms)

