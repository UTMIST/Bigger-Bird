"""H100 projection: attention cost of the 2-bit hi-plane view at 1M (Llama-8B / Nemotron-8B shapes: d = 128, 8 KV
heads, 32 layers), as a dense draft, as self-speculation against the 4-bit target, and combined with exp 24's landmark
sparse decode. A model, not a measurement.

Assumptions (all overridable):
  - bytes: a 4-bit K or V vector is 64 B of codes + 2 B norm (66 B); the hi plane alone is 32 + 2 = 34 B.
  - dense 4-bit attention at 1M = 31.1 ms/token (exp 21's measured 0.98 ms/layer; exp 24's bytes model at 34% of
    3.35 TB/s reproduces it). Landmark 4-bit (exp 24's proposed 1M config) = 2.7 ms/token.
  - a 2-bit kernel at the SAME efficiency would take 34/66 of the time ("bytes-bound"). The 3080 measurement
    (bench.py) gives the actual ratio of the hi-plane kernel to exp 23's packed 4-bit kernel; that ratio is used
    as the "measured-ratio" case (the H100 kernel is more latency-bound than the 3080's, so this is optimistic).
  - weights (FP8 GEMV) + rest of the step: `--weights-ms` (3-5 ms in exp 21; 4 by default), identical for draft and
    target (self-speculation reuses the same model).
  - verification of gamma + 1 tokens over the 4-bit prefix costs `--verify-x` x one decode step's attention (exp 23
    multi-query kernel: T = 5 at 512K took 1.72x T = 1 on the 3080) and one step's weights.
  - spec speedup = tau * t_target / (gamma * t_draft + t_verify), tau = tokens committed per verify (e2e.json).

  python -m experiments.exp_28_kv_bitplane.projection [--bench bench_3080.json] [--e2e e2e.json]
"""
import argparse
import json
import os

from experiments.exp_24_landmark_sparse.landmark import step_bytes

D, HK, LAYERS = 128, 8, 32
TB4, TB2 = D // 2 + 2, D // 4 + 2


def measured_ratio(path, n=524288):
    """hi-plane (biased K) kernel time / exp 23 packed 4-bit time at T = 1 on the 3080."""
    rows = json.load(open(path))["rows"]
    t = {r["arm"]: r["kernel_us"] for r in rows if r["n"] == n and r["t"] == 1}
    return t["planes 2-bit (hi, biased K)"] / t["exp23 packed 4-bit"], t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense4-ms", type=float, default=31.1)
    ap.add_argument("--landmark4-ms", type=float, default=2.7)
    ap.add_argument("--weights-ms", type=float, default=4.0)
    ap.add_argument("--verify-x", type=float, default=1.72)
    ap.add_argument("--bench", default="experiments/exp_28_kv_bitplane/results/bench_3080.json")
    ap.add_argument("--e2e", default="experiments/exp_28_kv_bitplane/results/e2e.json")
    ap.add_argument("--out", default="experiments/exp_28_kv_bitplane/results/projection.json")
    a = ap.parse_args()
    ratio_bytes = TB2 / TB4
    ratio_meas, kt = measured_ratio(a.bench) if os.path.exists(a.bench) else (None, None)
    taus = {}
    if os.path.exists(a.e2e):
        for arm, s in json.load(open(a.e2e))["summary"].items():
            if "accept_len" in s:
                taus[arm] = s["accept_len"]
    # landmark (exp 24 proposed 1M config): which bytes are per-token reads that the hi plane halves
    lm = step_bytes(2 ** 20, D, 32, "mean", 0, "fp8", 8192, 64, 4096, 1, tail=True)
    tok = lm["always"] + lm["selected"]
    lm2_bytes = lm["scan"] + tok * ratio_bytes
    lm_ratio = lm2_bytes / lm["total"]
    out = {"assumptions": vars(a), "bytes_ratio_2_vs_4": ratio_bytes, "measured_kernel_ratio_3080_512k": ratio_meas,
           "kernel_us_3080_512k": kt, "landmark_bytes_1m": lm, "landmark_2bit_bytes_ratio": lm_ratio, "rows": []}
    w = a.weights_ms
    cases = {"dense": a.dense4_ms, "landmark": a.landmark4_ms}
    print(f"bytes ratio 2/4-bit {ratio_bytes:.3f}; 3080 measured kernel ratio "
          f"{'n/a' if ratio_meas is None else f'{ratio_meas:.3f}'}; landmark 2-bit/4-bit bytes {lm_ratio:.3f}")
    print(f"{'base':9} {'2-bit model':16} | {'A4 ms':>6} {'A2 ms':>6} | {'4-bit step':>10} {'2-bit step':>10} "
          f"{'dense-2bit x':>12} | spec (gamma, tau) -> x")
    for base, a4 in cases.items():
        models = {"bytes-bound": ratio_bytes if base == "dense" else lm_ratio}
        if ratio_meas is not None:
            models["3080 measured"] = ratio_meas if base == "dense" else lm["scan"] / lm["total"] + \
                tok / lm["total"] * ratio_meas
        for mname, r in models.items():
            a2 = a4 * r
            t4, t2 = w + a4, w + a2
            tv = w + a4 * a.verify_x
            specs = {}
            for g, tau in [(4, taus.get("spec g4: draft 2-bit (K unbiased) +W128 / target 4-bit")),
                           (8, taus.get("spec g8: draft 2-bit (K unbiased) +W128 / target 4-bit")),
                           (4, 3.0), (4, 5.0)]:
                if tau is None:
                    continue
                specs[f"g{g} tau {tau:.2f}"] = tau * t4 / (g * t2 + tv)
            row = dict(base=base, model=mname, attn4_ms=a4, attn2_ms=a2, step4_ms=t4, step2_ms=t2,
                       dense2_speedup=t4 / t2, spec_speedup=specs)
            out["rows"].append(row)
            print(f"{base:9} {mname:16} | {a4:6.1f} {a2:6.1f} | {t4:10.1f} {t2:10.1f} {t4 / t2:12.2f} | "
                  + ", ".join(f"{k}: {v:.2f}" for k, v in specs.items()))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
