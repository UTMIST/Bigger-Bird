"""Quality of the bit-plane views on real K / V: vector MSE and attention-output error vs the FP16 cache.

Inputs are capture_raw.py files (Llama-3.2-1B, 32K needle prompts; 16 layers x 8 KV heads, d = 64; 12 decode-like
queries each: the last 4 prompt positions and 8 greedy steps). Each query at position p attends to [0, p].

Arms (all share TurboKV's rotation and per-vector FP16 norm):
  4-bit                     the full code (evenly spaced unless named)
  3-bit nested              code >> 1 (hi plane + top bit of lo)
  2.5-bit nested            3 bits for half the rotated coordinates, 2 for the rest
  2-bit nested (recon)      hi plane only; recon = affine (kernel), centroid, mid (mean of the 4 levels = 4 s (hi-1.5)),
                            or K unbiased (keys scaled so logits are not shrunk; bitplane.py)
  2/3-bit standalone        bigger_bird.attention.turbo_kv's own best evenly spaced 2- / 3-bit quantizer (not nested): the cost of nesting
  lloyd / residual          Lloyd-Max 4-bit and its nested 2-bit; residual c4 = a (hi-1.5) + b (lo-1.5)
  +W                        the last W positions before the query exact (FP16), KIVI-style
Metrics per (layer, query, head): output rel-L2 and cosine vs FP16 attention; per (layer, KV head) relative vector
MSE |x_hat - x|^2 / |x|^2 for K and V; needle mass ratio = quantized / FP16 attention mass on the needle digits, over
heads that put >= 5% of their FP16 mass there; and rel-L2 of the 2-bit output vs the 4-bit output (draft vs target).

  python -m experiments.exp_28_kv_bitplane.eval_quality --caps <dir> [--out experiments/exp_28_kv_bitplane/results/quality.json]
"""
import argparse
import glob
import json
import os

import torch

from experiments.exp_24_landmark_sparse.quant import quantizer
from experiments.exp_28_kv_bitplane.bitplane import BitplaneQuantizer, NestedCodebook

D = 64


def arms():
    uni = BitplaneQuantizer(D)
    lm = BitplaneQuantizer(D, codebook=NestedCodebook("lloyd"))
    res = BitplaneQuantizer(D, codebook=NestedCodebook("residual", 1.26, 0.325))
    out = {
        "4-bit": (uni, 4, "affine", 0),
        "3-bit nested": (uni, 3, "affine", 0),
        "2.5-bit nested": (uni, 2.5, "affine", 0),
        "2-bit nested (affine, kernel)": (uni, 2, "affine", 0),
        "2-bit nested (centroid)": (uni, 2, "centroid", 0),
        "2-bit nested (mid = 4s(hi-1.5))": (uni, 2, "mid", 0),
        "2-bit nested (K unbiased, V affine)": (uni, 2, ("unbiased", "affine"), 0),
        "2-bit nested (K unbiased, V affine) +W128": (uni, 2, ("unbiased", "affine"), 128),
        "2-bit nested +W128": (uni, 2, "affine", 128),
        "2-bit nested +W1024": (uni, 2, "affine", 1024),
        "4-bit +W128": (uni, 4, "affine", 128),
        "lloyd 4-bit": (lm, 4, "affine", 0),
        "lloyd 2-bit nested": (lm, 2, "affine", 0),
        "lloyd 2-bit nested (K unbiased)": (lm, 2, ("unbiased", "affine"), 0),
        "residual(1.26,0.325) 4-bit": (res, 4, "affine", 0),
        "residual(1.26,0.325) 2-bit nested": (res, 2, "affine", 0),
    }
    return out


def standalone(bits):
    tq = quantizer(D, bits)
    def deq(x):
        packed, norm = tq.encode(x)
        return tq.decode(packed, norm, torch.float32)
    return deq


def attend(q, k, v, scale):
    """q [Hk, G, d], k / v [Hk, m, d] -> (out [Hk, G, d], probs [Hk, G, m])."""
    p = torch.softmax(torch.einsum("hgd,hnd->hgn", q, k) * scale, -1)
    return torch.einsum("hgn,hnd->hgd", p, v), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", required=True)
    ap.add_argument("--layers", default=None, help="comma list (default all)")
    ap.add_argument("--out", default="experiments/exp_28_kv_bitplane/results/quality.json")
    a = ap.parse_args()
    cfg = arms()
    alone = {"2-bit standalone uniform": standalone(2), "3-bit standalone uniform": standalone(3)}
    names = list(cfg) + list(alone)
    stats = {n: {"rel": [], "cos": [], "kmse": [], "vmse": [], "needle": [], "vs4": []} for n in names}
    for f in sorted(glob.glob(os.path.join(a.caps, "raw_*.pt"))):
        cap = torch.load(f)
        nl, hk, ntot, d = cap["k"].shape
        h = cap["q"].shape[1]
        g = h // hk
        scale = d ** -0.5
        lo, hi = cap["needle"]
        layers = range(nl) if a.layers is None else map(int, a.layers.split(","))
        print(f"{os.path.basename(f)}: {ntot} tokens, needle {lo}-{hi}", flush=True)
        for li in layers:
            k, v = cap["k"][li].float(), cap["v"][li].float()
            qs = cap["q"][li].float()                                         # [H, T, d]
            deq = {}
            codes = {}
            for name, (bq, bits, recon, w) in cfg.items():
                key = id(bq)
                if key not in codes:
                    codes[key] = (bq.encode(k), bq.encode(v))
                (ck, kn), (cv, vn) = codes[key]
                kr, vr = recon if isinstance(recon, tuple) else (recon, recon)
                deq[name] = (bq.decode(ck, kn, bits, kr), bq.decode(cv, vn, bits, vr), w)
            for name, fn in alone.items():
                deq[name] = (fn(k), fn(v), 0)
            for name, (kh, vh, _) in deq.items():
                stats[name]["kmse"] += ((kh - k).pow(2).sum(-1) / k.pow(2).sum(-1)).mean(1).tolist()
                stats[name]["vmse"] += ((vh - v).pow(2).sum(-1) / v.pow(2).sum(-1)).mean(1).tolist()
            for t, pos in enumerate(cap["positions"]):
                m = pos + 1
                q = qs[:, t].view(hk, g, d)
                ref, pr = attend(q, k[:, :m], v[:, :m], scale)
                nmass = pr[..., lo:hi].sum(-1).flatten()
                focus = nmass >= 0.05
                o4 = None
                for name, (kh, vh, w) in deq.items():
                    kk, vv = kh[:, :m], vh[:, :m]
                    if w:
                        kk, vv = kk.clone(), vv.clone()
                        kk[:, -w:], vv[:, -w:] = k[:, m - w:m], v[:, m - w:m]
                    out, p = attend(q, kk, vv, scale)
                    if name == "4-bit":
                        o4 = out
                    st = stats[name]
                    st["rel"] += ((out - ref).norm(dim=-1) / ref.norm(dim=-1)).flatten().tolist()
                    st["cos"] += torch.nn.functional.cosine_similarity(out, ref, dim=-1).flatten().tolist()
                    st["needle"] += (p[..., lo:hi].sum(-1).flatten()[focus] / nmass[focus]).tolist()
                    st["vs4"] += ((out - o4).norm(dim=-1) / o4.norm(dim=-1)).flatten().tolist()
            print(f"  layer {li} done", flush=True)
    summary = {}
    for name, st in stats.items():
        r, c = torch.tensor(st["rel"]), torch.tensor(st["cos"])
        nd = torch.tensor(st["needle"]) if st["needle"] else torch.tensor([float("nan")])
        summary[name] = {"k_rel_mse": float(torch.tensor(st["kmse"]).mean()),
                         "v_rel_mse": float(torch.tensor(st["vmse"]).mean()),
                         "rel_l2_median": float(r.median()), "rel_l2_p90": float(r.quantile(0.9)),
                         "cos_mean": float(c.mean()), "cos_p1": float(c.quantile(0.01)),
                         "needle_mass_ratio_mean": float(nd.mean()), "needle_mass_ratio_p10": float(nd.quantile(0.1)),
                         "needle_heads": len(st["needle"]),
                         "vs_4bit_rel_l2_median": float(torch.tensor(st["vs4"]).median())}
    gauss = {k: v for k, v in [("uniform 4", NestedCodebook().mse(4)), ("uniform nested 2 affine", NestedCodebook().mse(2))]}
    print(f"{'arm':36s} {'K mse':>7} {'V mse':>7} {'relL2 med':>9} {'p90':>6} {'cos':>6} {'cos p1':>6} "
          f"{'needle':>6} {'p10':>5} {'vs4 med':>7}")
    for name, s in summary.items():
        print(f"{name:36s} {s['k_rel_mse']:7.4f} {s['v_rel_mse']:7.4f} {s['rel_l2_median']:9.3f} {s['rel_l2_p90']:6.3f} "
              f"{s['cos_mean']:6.3f} {s['cos_p1']:6.3f} {s['needle_mass_ratio_mean']:6.3f} "
              f"{s['needle_mass_ratio_p10']:5.2f} {s['vs_4bit_rel_l2_median']:7.3f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"caps": sorted(glob.glob(os.path.join(a.caps, "raw_*.pt"))), "gaussian_mse": gauss,
                   "summary": summary}, fh, indent=1)


if __name__ == "__main__":
    main()
