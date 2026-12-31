"""How many lm_head rows survive the certified bound on real hidden states, and how many bytes the head then costs.

Input: capture.py `hidden` output (final-norm hidden states of R1-Distill-Llama-8B at every generated position of
the exp 22 traces). Head: the checkpoint's BF16 lm_head (128256 x 4096). For each quantized copy it reports the
shortlist size per step, checks the shortlist argmax against the full BF16 argmax on every step, and the bytes read:
scan (codes + scales + per-row coef) + optional second plane for stage-1 survivors + BF16 rows of the final
shortlist.

  SCRATCH=~/scratch python -m experiments.exp_27_lm_head.analyze --hidden ~/scratch/bb-a5/out/hidden.pt \
      --out ~/scratch/bb-a5/out/survivors.json
"""
import argparse
import json
import os
import time

import torch

from experiments.exp_27_lm_head.shortlist import argmax_lowest, bounds, gamma, plane2, quantize, rbf, shortlist


def load_head(model_dir):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(model_dir, idx["lm_head.weight"]), "pt", device="cuda") as f:
        return f.get_tensor("lm_head.weight")


def stats(x):
    x = x.float()
    q = torch.quantile(x, torch.tensor([0.5, 0.9, 0.99], device=x.device)).tolist()
    return {"mean": x.mean().item(), "p50": q[0], "p90": q[1], "p99": q[2], "max": x.max().item()}


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--model", default=os.path.expanduser("~/scratch/models/DeepSeek-R1-Distill-Llama-8B"))
    ap.add_argument("--schemes", default="int4g128,int4g32,int4g128_block,int8g128,int4g128+p2")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = torch.load(os.path.expanduser(a.hidden))
    h_all, tok = d["h"].cuda(), d["tok"].cuda()
    w = load_head(a.model)
    v, k = w.shape
    full_bytes = v * k * 2
    hn = h_all.float().norm(dim=-1)
    wn = torch.cat([w[j:j + 16384].float().norm(dim=-1) for j in range(0, v, 16384)])
    z_top, ref, zs = [], [], []
    for c in range(0, len(h_all), a.chunk):
        z = torch.cat([rbf(h_all[c:c + a.chunk].float() @ w[j:j + 16384].float().T) for j in range(0, v, 16384)], 1)
        zs.append(z.bfloat16().cpu())               # exact: rbf values are BF16
        ref.append(argmax_lowest(z))
        t2 = z.topk(2, dim=-1).values
        z_top.append(t2)
    ref = torch.cat(ref)
    z_top = torch.cat(z_top)
    res = {"steps": len(h_all), "V": v, "K": k, "full_bf16_bytes": full_bytes,
           "ref_eq_trace_token": (ref == tok).float().mean().item(),
           "h_norm": stats(hn), "top1_logit": stats(z_top[:, 0]), "top1_top2_gap": stats(z_top[:, 0] - z_top[:, 1]),
           "w_row_norm": stats(wn), "schemes": {}}
    print(json.dumps({k_: res[k_] for k_ in list(res)[:9]}, indent=1), flush=True)
    # PCA basis of the hidden states, fit on the even-numbered traces only (held out: the odd ones)
    lens = d["lengths"]
    fit = torch.cat([torch.arange(sum(lens[:i]), sum(lens[:i + 1])) for i in range(0, len(lens), 2)]).cuda()
    hfit = h_all[fit].float()
    evals, evecs = torch.linalg.eigh(hfit.T @ hfit / len(hfit))
    evals, evecs = evals.flip(0), evecs.flip(1)
    energy = (evals.cumsum(0) / evals.sum())
    res["pca_energy"] = {r_: energy[r_ - 1].item() for r_ in (1, 4, 16, 64, 256, 1024)}
    heldout = torch.ones(len(h_all), dtype=torch.bool, device="cuda")
    heldout[fit] = False
    print("pca energy (fit half)", res["pca_energy"], flush=True)

    for name in a.schemes.split(","):
        t0 = time.time()
        base, p2 = name.split("+") if "+" in name else (name, None)
        lowrank = 0
        if "_lr" in base:
            base, lowrank = base.split("_lr")[0], int(base.split("_lr")[1])
        block = base.endswith("_block")
        base = base.replace("_block", "")
        bits, group = int(base[3]), int(base.split("g")[1])
        qh = quantize(w, bits=bits, group=group, with_groups=block)
        q2 = plane2(w, qh) if p2 else None
        deq2 = q2.dequant() if p2 else None
        deq = qh.dequant()
        rel_err = (qh.coef / wn).median().item()
        if lowrank:
            # e = W - Q = E P^T + e'; radius = ||e'|| ||h - P c|| + ||e' P|| ||c|| + slack, c = P^T h (any P is valid)
            P = evecs[:, :lowrank].contiguous()
            E = torch.empty(v, lowrank, device="cuda")
            a_, b_ = torch.empty(v, device="cuda"), torch.empty(v, device="cuda")
            for j in range(0, v, 8192):
                e = w[j:j + 8192].double() - deq[j:j + 8192].double()
                E[j:j + 8192] = (e @ P.double()).float()
                ep = e - E[j:j + 8192].double() @ P.double().T
                a_[j:j + 8192] = (ep.norm(dim=-1) * (1 + 1e-9)).float()
                b_[j:j + 8192] = ((ep @ P.double()).norm(dim=-1) * (1 + 1e-9)).float()
            # FP32 evaluation of z~, Q h and E c (||c|| <= ||h|| up to rounding): gamma (||W|| + ||Q|| + ||E||)
            slack = gamma(k + lowrank + 4) * (wn + deq.norm(dim=-1) + E.norm(dim=-1)) * (1 + 2.0 ** -10)
        for probe in (0, 1, 8):
            kept1, kept2, ok = [], [], 0
            for ci, c in enumerate(range(0, len(h_all), a.chunk)):
                h = h_all[c:c + a.chunk]
                hf = h.float()
                q = hf @ deq.T
                hn = hf.norm(dim=-1, keepdim=True) * (1 + 2.0 ** -10)
                if block:
                    q_, r = bounds(qh, h, blockwise=True)
                elif lowrank:
                    cc = hf @ P
                    q = q + cc @ E.T
                    perp = (hf - cc @ P.T).norm(dim=-1, keepdim=True) * (1 + 2.0 ** -10) + hn * 2.0 ** -18
                    r = perp * a_[None] + cc.norm(dim=-1, keepdim=True) * (1 + 2.0 ** -10) * b_[None] \
                        + hn * slack[None]
                    r = r * (1 + 2.0 ** -18) + q.abs() * 2.0 ** -20
                else:
                    r = hn * qh.coef[None]
                    r = r * (1 + 2.0 ** -18) + q.abs() * 2.0 ** -20
                z = zs[ci].cuda().float()
                t_extra = None
                if probe:
                    t_extra = z.gather(1, q.topk(probe, dim=-1).indices).amax(-1, keepdim=True)
                keep = shortlist(q, r, t_extra=t_extra)
                kept1.append(keep.sum(-1))
                if p2:                               # stage 2 on the stage-1 survivors only (dense here, same mask)
                    q_2 = q + hf @ deq2.T
                    r2 = hn * q2.coef[None]
                    r2 = r2 * (1 + 2.0 ** -18) + q_2.abs() * 2.0 ** -20
                    lo2 = torch.where(keep, q_2 - r2, -float("inf")).amax(-1, keepdim=True)
                    if probe:
                        lo2 = torch.maximum(lo2, t_extra)
                    keep2 = keep & (rbf(q_2 + r2) >= rbf(lo2))
                    kept2.append(keep2.sum(-1))
                    keep = keep2
                got = argmax_lowest(torch.where(keep, z, -float("inf")))
                ok += (got == ref[c:c + a.chunk]).sum().item()
            kept1 = torch.cat(kept1)
            row_bytes = k * 2
            scan = qh.bytes_scan() + (v * lowrank * 2 + v * 8 if lowrank else 0)
            if p2:
                kept2 = torch.cat(kept2)
                p2_row = k * q2.bits // 8 + (k // group) * 2 + 4
                bytes_ = scan + kept1.float() * p2_row + kept2.float() * row_bytes
            else:
                bytes_ = scan + kept1.float() * row_bytes
            bytes_ = bytes_ + probe * row_bytes
            r = {"bits": bits, "group": group, "blockwise": block, "lowrank": lowrank, "probe": probe,
                 "median_rel_coef": rel_err, "scan_bytes": scan, "survivors": stats(kept1),
                 "survivors_heldout_mean": kept1[heldout].float().mean().item(), "exact": ok / len(h_all),
                 "bytes": stats(bytes_), "bytes_frac_of_bf16": bytes_.mean().item() / full_bytes,
                 "frac_steps_le_64": (kept1 <= 64).float().mean().item(),
                 "frac_steps_le_1024": (kept1 <= 1024).float().mean().item()}
            if p2:
                r["survivors_stage2"] = stats(kept2)
            res["schemes"][f"{name}/probe{probe}"] = r
            print(f"{name}/probe{probe}", json.dumps(r), f"{time.time() - t0:.0f}s", flush=True)
        del qh, deq, deq2, q2
        torch.cuda.empty_cache()
    json.dump(res, open(os.path.expanduser(a.out), "w"), indent=1)


if __name__ == "__main__":
    main()
