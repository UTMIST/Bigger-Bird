"""H100 projection of the certified lm_head shortlist: ms saved per decode step (not measured on an H100).

Model: the head is memory-bound on both GPUs, so time = bytes / effective bandwidth + fixed costs.
  full     1.051 GB BF16 head, 1 kernel (exp 22 head_argmax + finish).
  shortlist  scan bytes (packed codes + scales + coef) + U written and read (2 x 4 B x V) + probe row + kept rows
             x 8 KB (mean over the real-trace steps), + 2 extra launches, + the rescore's early-exit programs
             (V / 32 programs each read the scan's per-program maxima from L2: V / 32 x P x 4 B).
Bandwidth 2.5-2.9 TB/s effective, launch 2.5 us, L2 8 TB/s (exp 22 README calibration).
Bytes and survivor counts come from analyze.py on R1-Distill-Llama-8B traces (survivors2.json).

  python -m experiments.exp_27_lm_head.projection survivors2.json [bench_g32.json]
"""
import json
import sys

BW = (2.5e12, 2.9e12)
LAUNCH = 2.5e-6
L2 = 8e12


def project(res, scheme, n_rows=1):
    s = res["schemes"][scheme]
    v, k = res["V"], res["K"]
    full = res["full_bf16_bytes"]
    p = -(-v // 64)
    kept = s["survivors"]["mean"] if "survivors_stage2" not in s else s["survivors_stage2"]["mean"]
    extra = (s["bytes"]["mean"] - s["scan_bytes"] - kept * k * 2)        # plane-2 rows, probe rows
    b = s["scan_bytes"] + n_rows * (2 * 4 * v + kept * k * 2 + extra)
    l2 = n_rows * (v // 32) * p * 4 / L2
    out = {}
    for bw in BW:
        t_full = full / bw + LAUNCH
        t_short = b / bw + 3 * LAUNCH + l2
        out[f"{bw / 1e12:.1f}TB/s"] = {"full_ms": t_full * 1e3, "shortlist_ms": t_short * 1e3,
                                       "saved_ms": (t_full - t_short) * 1e3}
    return {"bytes_per_step": b, "frac": b / full, **out}


def main(argv=None):
    argv = argv or sys.argv[1:]
    res = json.load(open(argv[0]))
    rows = {}
    for scheme in ("int8g128/probe0", "int4g128/probe1", "int4g32/probe1", "int4g128+p2/probe1",
                   "int4g32_lr256/probe1"):
        if scheme in res["schemes"]:
            rows[scheme] = project(res, scheme)
            r = rows[scheme]
            print(f"{scheme:22s} {r['frac']:.3f} of BF16 bytes; saved "
                  + ", ".join(f"{bw}: {r[bw]['saved_ms']:.3f} ms" for bw in ("2.5TB/s", "2.9TB/s")))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
