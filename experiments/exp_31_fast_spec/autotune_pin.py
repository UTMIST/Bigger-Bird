"""Exp 31: Triton autotune choices identical across processes.

Autotuned kernels pick a tile config by timing, per process. When configs differ in reduction order, two processes
can compute different logits for the same state, and so different greedy text, like the capacity-dependent split plan
(HANDOFF 0000F). fused_rows now pins BK (the reduction tile) in its config lists, so its autotuned fields (BN, warps,
stages) only tile N; exp 32's split-K linears and the wg / wg2 reads use fixed configs. This module stays as a second
guard for any autotuned kernel whose config list still mixes reduction orders.

enable() makes every triton Autotuner deterministic across processes:
  * Triton's own autotune disk cache is switched on for every autotuner (`cache_results`): the timings of the first
    process that tunes a (kernel source, GPU backend, tuning key, configs) are stored in the Triton cache dir
    (TRITON_CACHE_DIR, default ~/.triton/cache), and every later process loads them and takes the same min;
  * tune-or-load runs under an exclusive file lock (BB_AUTOTUNE_LOCK, default <cache dir>/bb_autotune.lock), so two
    processes starting together (e.g. the two gate halves) cannot both tune the same key and pick differently.
Kernels whose configs carry a pre_hook cannot use the disk cache (Triton benchmarks them every process); enable()
warns about them once. BB_AUTOTUNE_PIN=0 turns this off.
"""
import contextlib
import os
import warnings

_STATE = {"enabled": False, "warned": set()}


def _lock_path():
    p = os.environ.get("BB_AUTOTUNE_LOCK")
    if p:
        return p
    from triton import knobs
    d = knobs.cache.dir
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "bb_autotune.lock")


@contextlib.contextmanager
def _locked():
    try:
        import fcntl
        f = open(_lock_path(), "a+")
    except OSError as e:                                                # no lock: still cached, only racy
        warnings.warn(f"autotune_pin: no lock file ({e}); concurrent first tunings may differ")
        yield
        return
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
        except OSError as e:                                            # e.g. a filesystem without flock
            warnings.warn(f"autotune_pin: flock failed ({e}); concurrent first tunings may differ")
        yield
    finally:
        try:
            fcntl.flock(f, fcntl.LOCK_UN)
        except OSError:
            pass
        f.close()


def enable():
    """Idempotent. Returns True when the Triton autotuner is patched."""
    if _STATE["enabled"]:
        return True
    if os.environ.get("BB_AUTOTUNE_PIN", "1") == "0":
        return False
    try:
        from triton.runtime import autotuner as at
    except ImportError:
        return False
    orig_run, orig_check = at.Autotuner.run, at.Autotuner.check_disk_cache

    def run(self, *args, **kwargs):
        self.cache_results = True
        return orig_run(self, *args, **kwargs)

    def check_disk_cache(self, tuning_key, configs, bench_fn):
        if any(c.pre_hook for c in configs):
            name = getattr(getattr(self, "base_fn", None), "__name__", "?")
            if name not in _STATE["warned"]:
                _STATE["warned"].add(name)
                warnings.warn(f"autotune_pin: {name} has config pre_hooks; Triton cannot cache its choice")
        with _locked():
            return orig_check(self, tuning_key, configs, bench_fn)

    at.Autotuner.run = run
    at.Autotuner.check_disk_cache = check_disk_cache
    at.Autotuner._bb_pinned = True
    _STATE["enabled"] = True
    return True


def chosen(autotuner):
    """{tuning key: config kwargs + warps / stages} of one autotuned kernel in this process (tests, logs)."""
    return {k: dict(c.all_kwargs()) for k, c in getattr(autotuner, "cache", {}).items()}
