"""Peak-memory ablation of the attention-output memory savers on one frozen eval_niah config.

    python -m experiments.prefill.mem_ablation --variant pre24 <eval_niah args...>

Reproduces earlier code states by patching the current code from outside, so every variant runs the same
source, prompts and kernel:

  pre24   kernel output contiguous [H, n, d] (before derkychen/utmist-bigger-bird PR #24: the reshape for o_proj
          copies it) and Q, K, V kept alive until the attention forward returns (before `del q, k, v`)
  main    strided kernel output (PR #24), Q, K, V kept alive (before `del q, k, v`)
  delq    current code: strided output and Q, K, V freed before o_proj

K and V matter with eviction: `evict` replaces the cache with gathered copies, so the full-length K and V are then
held only by the forward's locals.

Combine with eval_niah's --inplace-residual to measure that saver too. Generated ids must match across variants
(all are exact).
"""
import argparse
import sys

from bigger_bird.attention import attention as rd
from bigger_bird.eval import eval_niah


def release(m, args, out):
    """Forward hook: drop the held projections (returns None, so the output is unchanged)."""
    for name in ("q_proj", "k_proj", "v_proj"):
        setattr(m, f"_held_{name}", None)


def keep_q_alive(model):
    """Hold each layer's q/k/v_proj outputs until its attention forward returns (pre-`del q, k, v` lifetime).

    RoPE runs in place on these outputs and the first cache update stores K and V without copying, so they are the
    same tensors the forward's q, k, v locals referenced."""
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj"):
            getattr(attn, name).register_forward_hook(
                lambda m, a, out, attn=attn, name=name: setattr(attn, f"_held_{name}", out))
        attn.register_forward_hook(release)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--variant", required=True, choices=["pre24", "main", "delq"])
    a, rest = p.parse_known_args()
    if a.variant == "pre24":
        flash = rd.bigger_bird_flash
        rd.bigger_bird_flash = lambda *args, **kw: flash(*args, **kw).contiguous()
    if a.variant in ("pre24", "main"):
        build = eval_niah.build
        def build_keep_q(*args, **kw):
            model = build(*args, **kw)
            keep_q_alive(model)
            return model
        eval_niah.build = build_keep_q
    sys.argv = [sys.argv[0], *rest]
    print(f"mem_ablation variant={a.variant}", flush=True)
    eval_niah.main()


if __name__ == "__main__":
    main()
