"""Exp 35: offline evaluation of a DFlash checkpoint on Neon's held-out evalv2 half (128K, 512K, 1M).

Scores a DFlash checkpoint (zero-shot or fine-tuned) using exp 33's exact simulator (`dflash_accept`, `lookup_accept`,
`rounds_tpv`) and cost model (`cost.Cost`), on the exact held-out test half used by `dyn_tree.py` and `adaptive_sim.py`:
  Within each context length L in {131072, 524288, 1048576} (6 evalv2 docs in load order):
    - even slots {0, 2, 4} (pg19#1, govreport, code) = dev half
    - odd  slots {1, 3, 5} (arxiv, wiki, pg19#2)     = held-out test half (default `--half test`)

Reports pooled tpv, per-doc tpv, first-256 tpv, and predicted ms/token (under both measured BF16 DFlash round cost
from bench_dflash.json and projected FP8/fused DFlash round cost) side by side against the current fine-tuned EAGLE-3
drafter baselines (`fixed_k8_D6_T15` and `adapt_k8_tau0.20_D15_T15_dmin2`).

  python -m experiments.exp_35_dflash_ft.eval_dflash \\
      --ckpt /scratch/dwjj/results/exp_35/ckpt/best \\
      --eval /scratch/dwjj/results/exp_33/evalv2 \\
      --out /scratch/dwjj/results/exp_35/eval_dflash_test.json
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch

from experiments.exp_33_long_drafter.cost import Cost
from experiments.exp_33_long_drafter.dflash_sim import DFlashDrafter, dflash_accept, load_lm_head
from experiments.exp_33_long_drafter.drafter import LongDrafter, load_target_embedding
from experiments.exp_33_long_drafter.sim import drafter_accept, lookup_accept, rounds_tpv

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET = "/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"
DEFAULT_BENCHES = ",".join(
    [
        str(REPO_ROOT / "experiments/exp_33_long_drafter/results/v2/bench_zs.json"),
        str(REPO_ROOT / "experiments/exp_33_long_drafter/results/v2/bench_dflash.json"),
        str(REPO_ROOT / "experiments/exp_33_long_drafter/results/v3/bench_fused.json"),
    ]
)
DEFAULT_EAGLE_REF = str(REPO_ROOT / "experiments/exp_33_long_drafter/results/v3/adaptive_sim_test.json")
REPORT_LENGTHS = (131072, 524288, 1048576)


def load_eval_trajs(eval_arg: str) -> list[dict]:
    p = Path(eval_arg)
    pat = str(p / "eval*.pt") if p.is_dir() else eval_arg
    out: list[dict] = []
    for f in sorted(glob.glob(pat)):
        out += torch.load(f, weights_only=False)
    if not out:
        raise FileNotFoundError(f"No eval trajectories matched {pat!r}")
    return out


def split_eval_half(trajs: list[dict], half: str, lengths: tuple[int, ...] = REPORT_LENGTHS) -> list[dict]:
    """Exact same 50/50 split as exp33 `dyn_tree.py` and `adaptive_sim.py`."""
    by_L: dict[int, list[dict]] = defaultdict(list)
    for t in trajs:
        by_L[int(t["meta"]["L"])].append(t)
    keep: list[dict] = []
    for L in sorted(by_L):
        if lengths and L not in lengths:
            continue
        for i, t in enumerate(by_L[L]):
            if half == "all" or ((i % 2 == 1) == (half == "test")):
                keep.append(t)
    return keep


def load_merged_bench(bench_arg: str) -> dict:
    bench: dict = {}
    for f in [x.strip() for x in bench_arg.split(",") if x.strip()]:
        for k, v in json.loads(Path(f).read_text()).items():
            bench[k] = bench.get(k, []) + v if isinstance(v, list) else v
    return bench


def _load_eagle_reference(path: str) -> dict:
    p = Path(path)
    if not path or not p.exists():
        return {}
    return json.loads(p.read_text()).get("pooled", {})


def score_checkpoint(
    m: DFlashDrafter,
    trajs: list[dict],
    *,
    window: int = 1024,
    lookup_ns: tuple[int, ...] = (3, 5, 6),
    gen_limits: tuple[int, ...] = (256, 0),
    bench: Optional[dict] = None,
    dflash_fp8_ms: float = 1.65,
    overhead_ms: float = 0.15,
    eagle_model: Optional[LongDrafter] = None,
    eagle_ref: Optional[dict] = None,
    eagle_arms: tuple[tuple[int, int, int, int], ...] = ((8, 6, 15, 0), (4, 8, 12, 3)),
) -> dict:
    """Offline evaluation of DFlash (with optional lookup merges) and cost predictions at each length."""
    B = m.block
    max_lookup = 16 - B  # verify budget <= 16 rows: B (root + B-1 drafts) + n_lookup <= 16
    valid_lookups = tuple(n for n in lookup_ns if 0 < n <= max_lookup)

    c_bf16 = Cost(bench, kernel="wg", fp8=False, window=window, overhead_ms=overhead_ms, fused=False) if bench else None
    c_fp8_proj = None
    c_eagle_fused = None
    if bench:
        bench_proj = dict(bench)
        bench_proj["dflash"] = [{"fp8": True, "window": window, "block": B, "round_ms": dflash_fp8_ms}]
        c_fp8_proj = Cost(bench_proj, kernel="wg", fp8=True, window=window, overhead_ms=overhead_ms, fused=True)
        c_eagle_fused = Cost(bench, kernel="wg", fp8=True, window=window, overhead_ms=overhead_ms, fused=True)

    docs: list[dict] = []
    t0 = time.time()
    for ti, traj in enumerate(trajs):
        L = int(traj["meta"]["L"])
        src = str(traj["meta"]["source"])
        i0, i_last = (int(traj["segs"][0][0]), int(traj["segs"][0][1]))
        A_df, _ = dflash_accept(m, traj, (i0, i_last), window=window)
        arms_A: dict[str, list[int]] = {f"dflash_W{window}_B{B}": A_df}

        if valid_lookups and "prompt_ids" in traj:
            pids = traj["prompt_ids"].tolist()
            for n in valid_lookups:
                Alk = lookup_accept(pids, traj["fed"], traj["pred"], (i0, i_last), n)
                arms_A[f"dflash_W{window}_B{B}+lookup_n{n}"] = [max(x, y) for x, y in zip(A_df, Alk)]

        if eagle_model is not None:
            # (k, D, T, n_lookup): tree arm, merged with an n-token lookup chain as exp 33's sim does (max).
            for k, depth, total, nl in eagle_arms:
                A_e, _ = drafter_accept(eagle_model, traj, (i0, i_last), window=window, top_k=k, depth=depth,
                                        total=total)
                name = f"eagle_W{window}_k{k}_D{depth}_T{total}"
                if nl and "prompt_ids" in traj:
                    Alk = lookup_accept(traj["prompt_ids"].tolist(), traj["fed"], traj["pred"], (i0, i_last), nl)
                    A_e = [max(x, y) for x, y in zip(A_e, Alk)]
                    name += f"+lookup_n{nl}"
                arms_A[name] = A_e

        doc_rec = {"L": L, "source": src, "seg": [i0, i_last], "limits": {}}
        for lim in gen_limits:
            il = i_last if lim == 0 else min(i_last, i0 + lim - 1)
            n_gen = il - i0 + 1
            lim_dict = {}
            for arm, A in arms_A.items():
                g, rd = rounds_tpv(A[:n_gen], i0, il)
                lim_dict[arm] = {"gen": g, "rounds": rd, "tpv": round(g / max(rd, 1), 3)}
            doc_rec["limits"][str(lim)] = lim_dict
        docs.append(doc_rec)
        full = doc_rec["limits"][str(gen_limits[-1])]
        base_arm = f"dflash_W{window}_B{B}"
        print(
            f"[{ti + 1}/{len(trajs)} {time.time() - t0:5.1f}s] L={L:7d} {src:9s} "
            f"{base_arm}={full[base_arm]['tpv']:.3f}",
            flush=True,
        )

    pooled: dict[str, dict[str, dict]] = {}
    for lim in gen_limits:
        lk = str(lim)
        pooled[lk] = {}
        lengths = sorted({d["L"] for d in docs})
        for L in lengths:
            rows = [d for d in docs if d["L"] == L]
            arm_names = list(rows[0]["limits"][lk].keys())
            entry: dict[str, dict] = {}
            for arm in arm_names:
                gen = sum(r["limits"][lk][arm]["gen"] for r in rows)
                rd = sum(r["limits"][lk][arm]["rounds"] for r in rows)
                tpv = gen / max(rd, 1)
                rec: dict = {"n_docs": len(rows), "gen": gen, "rounds": rd, "tpv": round(tpv, 3)}
                if arm.startswith("dflash_"):
                    if c_bf16 is not None and c_bf16.dflash_ms is not None:
                        ms_bf, td_bf, tv = c_bf16.ms_per_token(arm, L, tpv)
                        rec["draft_ms_bf16"] = round(td_bf, 3)
                        rec["verify_ms"] = round(tv, 3)
                        rec["ms_per_token_bf16"] = round(ms_bf, 3)
                    if c_fp8_proj is not None:
                        ms_fp8, td_fp8, tv = c_fp8_proj.ms_per_token(arm, L, tpv)
                        rec["draft_ms_fp8_proj"] = round(td_fp8, 3)
                        rec["ms_per_token_fp8_proj"] = round(ms_fp8, 3)
                elif arm.startswith("eagle_") and c_eagle_fused is not None:
                    ms_f, td_f, tv = c_eagle_fused.ms_per_token(arm, L, tpv)
                    rec["draft_ms_fused"] = round(td_f, 3)
                    rec["verify_ms"] = round(tv, 3)
                    rec["ms_per_token_fused"] = round(ms_f, 3)
                entry[arm] = rec

            # Attach published EAGLE-3 held-out reference numbers for full generations (limit=0).
            if lim == 0 and eagle_ref and str(L) in eagle_ref:
                for ref_arm, rv in eagle_ref[str(L)].items():
                    entry[f"ref_eagle3_{ref_arm}"] = rv
            pooled[lk][str(L)] = entry

    return {"pooled": pooled, "docs": docs, "dflash_fp8_ms_proj": dflash_fp8_ms, "window": window}


def format_report(res: dict) -> str:
    lines: list[str] = []
    for lim, by_L in res["pooled"].items():
        lines.append(f"\n=== DFlash vs EAGLE-3 (held-out half, limit={'all' if lim == '0' else lim} tokens) ===")
        header = (
            f"{'L':>7s}  {'arm':34s}  {'tpv':>6s}  {'ms/tok (BF16 / unfused)':>23s}  "
            f"{'ms/tok (FP8 proj / fused)':>25s}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for L_str, arms in by_L.items():
            for arm, v in arms.items():
                ms1 = v.get("ms_per_token_bf16", v.get("ms_per_token"))
                ms2 = v.get("ms_per_token_fp8_proj", v.get("ms_per_token_fused"))
                s1 = f"{ms1:.3f}" if ms1 is not None else "-"
                s2 = f"{ms2:.3f}" if ms2 is not None else "-"
                lines.append(f"{L_str:>7s}  {arm:34s}  {v['tpv']:6.3f}  {s1:>23s}  {s2:>25s}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description="Evaluate DFlash checkpoint on Neon's held-out evalv2 half.")
    ap.add_argument("--ckpt", required=True, help="DFlash checkpoint dir (z-lab format)")
    ap.add_argument("--eval", required=True, help="evalv2 directory or glob of eval*.pt shards")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--half", default="test", choices=["test", "dev", "all"])
    ap.add_argument("--lengths", type=int, nargs="*", default=list(REPORT_LENGTHS))
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--lookups", default="3,5,6", help="comma-separated lookup chain lengths (B + n <= 16)")
    ap.add_argument("--gen-limits", default="256,0")
    ap.add_argument("--bench", default=DEFAULT_BENCHES)
    ap.add_argument("--dflash-fp8-ms", type=float, default=1.65, help="Projected fused FP8 DFlash round ms on H100")
    ap.add_argument("--overhead-ms", type=float, default=0.15)
    ap.add_argument("--eagle-ref", default=DEFAULT_EAGLE_REF, help="Optional adaptive_sim_test.json for EAGLE-3 baseline")
    ap.add_argument("--eagle-ckpt", default="", help="Optional EAGLE-3 checkpoint to also score live")
    ap.add_argument("--eagle-arms", default="8,6,15,0;4,8,12,3",
                    help="EAGLE-3 arms scored live with --eagle-ckpt: k,D,T,n_lookup;... (default: k8 D6 T15 and the "
                         "current default k4 D8 T12 + lookup3)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    dt = torch.bfloat16 if a.device == "cuda" else torch.float32
    trajs = split_eval_half(load_eval_trajs(a.eval), a.half, tuple(a.lengths))
    embed = load_target_embedding(a.target, device=a.device, dtype=dt)
    lm_head = load_lm_head(a.target, device=a.device, dtype=dt)
    m = DFlashDrafter.load(a.ckpt, embed=embed, lm_head=lm_head, device=a.device, dtype=dt).eval()

    eagle_m = None
    if a.eagle_ckpt:
        eagle_m = LongDrafter.from_eagle(a.eagle_ckpt, embed=embed, device=a.device, dtype=dt).eval()

    bench = load_merged_bench(a.bench) if a.bench else None
    eagle_ref = _load_eagle_reference(a.eagle_ref) if (a.half == "test" and a.eagle_ref) else {}
    lookups = tuple(int(x) for x in a.lookups.split(",") if x.strip())
    gen_limits = tuple(int(x) for x in a.gen_limits.split(",") if x.strip())

    res = score_checkpoint(
        m,
        trajs,
        window=a.window,
        lookup_ns=lookups,
        gen_limits=gen_limits,
        bench=bench,
        dflash_fp8_ms=a.dflash_fp8_ms,
        overhead_ms=a.overhead_ms,
        eagle_model=eagle_m,
        eagle_ref=eagle_ref,
        eagle_arms=tuple(tuple(int(x) for x in arm.split(",")) for arm in a.eagle_arms.split(";") if arm.strip()),
    )
    res["args"] = vars(a)
    print(format_report(res), flush=True)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main()
