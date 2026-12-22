"""When to use Programmatic Dependent Launch (no Triton import, so the policy is testable on a CPU-only host)."""
import warnings

import torch

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait  # noqa: F401
    HAVE_GDC = True
except ImportError:                                   # no Triton, or a Triton without griddepcontrol (< 3.3)
    HAVE_GDC = False


def pdl_supported(device=None):
    """PDL needs sm90+ hardware and a Triton that exposes griddepcontrol."""
    if not HAVE_GDC or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device) >= (9, 0)


def resolve_pdl(pdl, device=None):
    """None -> auto; True on unsupported hardware -> warn and fall back to False."""
    ok = pdl_supported(device)
    if pdl is None:
        return ok
    if pdl and not ok:
        warnings.warn("PDL needs sm90+ and Triton griddepcontrol; falling back to plain launches")
        return False
    return bool(pdl)


class Opts:
    """Per-decoder launch switches. pdl: griddepcontrol + launch_pdl (sm90+ only); early: trigger the dependents
    before the wait; prefetch: L2-prefetch each program's first weight tile before the wait."""

    def __init__(self, pdl=False, early=False, prefetch=False):
        self.pdl, self.early, self.prefetch = bool(pdl), bool(early) and bool(pdl), bool(prefetch)

    def kw(self):
        return dict(launch_pdl=True) if self.pdl else {}
