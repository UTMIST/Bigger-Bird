"""Exp 34: summarize run_vllm.py / our_greedy.py JSONL outputs: ms/token, tau, and agreement with a reference.

For each arm (one JSONL file): token-weighted ms/token over requests (TPOT, prefill excluded), mean tau, and against
the reference arm (default: our own greedy decode) the fraction of requests whose output is identical, the mean
length of the common prefix as a fraction of the reference length, and the position-wise match rate over the
shorter output. vLLM (BF16 or FP8 KV, its own kernels) is not bit-exact with our 4-bit-KV decoder, so this measures
how far apart the greedy texts drift, not correctness.

  python -m experiments.exp_34_vllm_baseline.compare --ref ours_131072.jsonl --arms ar_bf16=ar.jsonl fold=fold.jsonl
"""
import argparse
import json
from pathlib import Path


def load(p):
    return {r["id"]: r for r in (json.loads(x) for x in Path(p).open() if x.strip())}


def summarize(recs, ref=None, cut=None):
    """cut: only the first `cut` output tokens count for agreement (e.g. 256 of a 1024-token run)."""
    dec = [(r["tpot"] * (r["output_tokens"] - 1), r["output_tokens"] - 1) for r in recs.values() if r.get("tpot")]
    rounds = sum(r.get("rounds") or 0 for r in recs.values())
    out = {"n": len(recs), "tokens": sum(r["output_tokens"] for r in recs.values()),
           "ms_per_token": round(1e3 * sum(s for s, _ in dec) / max(sum(n for _, n in dec), 1), 3),
           "tau": round(1 + sum(r.get("accepted") or 0 for r in recs.values()) / rounds, 3) if rounds else None,
           "ttft_s": round(sum(r["ttft"] for r in recs.values()) / max(len(recs), 1), 2)}
    if ref is not None:
        same, prefix, pos = 0, [], []
        for k, r in recs.items():
            if k not in ref:
                continue
            c = cut or r.get("max_new_tokens")             # a 256-token arm is compared with the reference's first 256
            a, b = r["output_ids"][:c], ref[k]["output_ids"][:c]
            same += a == b
            p = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            prefix.append(p / max(len(b), 1))
            m = min(len(a), len(b))
            pos.append(sum(x == y for x, y in zip(a[:m], b[:m])) / max(m, 1))
        out.update(identical=f"{same}/{len(prefix)}", common_prefix_frac=round(sum(prefix) / max(len(prefix), 1), 3),
                   positionwise_match=round(sum(pos) / max(len(pos), 1), 3))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--arms", nargs="+", required=True, help="name=path.jsonl")
    ap.add_argument("--cut", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ref = load(a.ref) if a.ref else None
    res = {}
    for spec in a.arms:
        name, path = spec.split("=", 1)
        if not Path(path).exists():
            res[name] = {"missing": path}
            continue
        res[name] = summarize(load(path), ref, a.cut)
        print(f"{name:28s} {res[name]}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
