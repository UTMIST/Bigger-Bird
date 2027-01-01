"""Exp 33: far-context oracle run (H100). Per eval-v2 document at 128K / 512K / 1M:

  1. prefill exactly as gen_data.doc_job (chat prefix + document minus its last TAIL tokens, FastSpecDecoder.from_prefill,
     'vs' prefill attention above 140K) with far.FarCollector hooked on the tapped layers -> the drafter's K / V for
     every prompt row;
  2. teacher-force tail + question + header and greedy-decode (TapSession, same kernels as gen_data) with
     far.FarScorer harvesting the target's per-page attention share at every layer for every row;
  3. free the target cache, run the acceptance sim (far.far_accept) for each variant on the recorded trajectory.

Writes per-doc dumps (trajectory, page scores, optionally far K / V) and a JSON with pooled tokens / verify per
length and variant. Variants: "W,mode,P" (window, select_pages mode, pages of 128 tokens; mode 'std' = sim.py's
plain drafter_accept, the number accept_v2 reports).

  python -m experiments.exp_33_long_drafter.far_dump --drafter CKPT --out DIR [--lengths 131072,524288,1048576]
"""
import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from experiments.exp_33_long_drafter import data as D
from experiments.exp_33_long_drafter.gen_data import EOS, TAIL, ids_of

VARIANTS = ("1024,std,0;1024,none,0;1024,prev,4;1024,prev,8;1024,fut,8;1024,frozen,8;1024,rand,8;"
            "512,none,0;512,prev,4;512,fut,4")


def parse_variants(s):
    out = []
    for v in s.split(";"):
        if v:
            w, mode, p = v.split(",")
            out.append((int(w), mode, int(p)))
    return out


def vname(w, mode, p):
    return f"W{w}_{mode}" + (f"_F{p * 128}" if p else "")


@torch.no_grad()
def sim_doc(m, traj, scores, k_far, v_far, variants, tree, lims, back):
    from experiments.exp_33_long_drafter.far import far_accept
    from experiments.exp_33_long_drafter.sim import drafter_accept, rounds_tpv
    k, Dp, T = tree
    seg = traj["segs"][0]
    i0, i_last = seg
    res = {}
    for w, mode, p in variants:
        if mode == "std":
            A, _ = drafter_accept(m, traj, seg, window=w, top_k=k, depth=Dp, total=T)
        else:
            A = far_accept(m, traj, seg, scores, k_far, v_far, window=w, top_k=k, depth=Dp, total=T, n_pages=p,
                           mode=mode, back=back)
        row = {}
        for lim in lims:
            il = i_last if lim == 0 else min(i_last, i0 + lim - 1)
            row[str(lim)] = rounds_tpv(A[:il - i0 + 1], i0, il)
        res[vname(w, mode, p)] = row
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="131072,524288,1048576")
    ap.add_argument("--docs", default="", help="comma list of doc indices within each length (default all)")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--variants", default=VARIANTS)
    ap.add_argument("--tree", default="8,6,15")
    ap.add_argument("--back", type=int, default=4, help="'prev' selection: rows p-back .. p-1")
    ap.add_argument("--layers", default="", help="harvested target layers (default all)")
    ap.add_argument("--lims", default="256,0")
    ap.add_argument("--save-kv", action="store_true")
    ap.add_argument("--read-kernel", default="cuda")
    ap.add_argument("--minutes", type=float, default=170)
    a = ap.parse_args(argv)
    t_start = time.time()
    deadline = t_start + 60 * a.minutes
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.drafter import LongDrafter
    from experiments.exp_33_long_drafter.far import FarCollector, FarScorer
    from experiments.exp_33_long_drafter.taps import TapSession, tap_layers_for
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8
    tok = load_tok()
    model = load_model()
    install_fp8(model)
    m = LongDrafter.from_eagle(a.drafter, embed=model.model.embed_tokens, device="cuda", dtype=torch.bfloat16)
    pre_t, suf_t, end_t, turn_t = D.chat_template_parts(tok)
    pre_ids, suf_ids, sep = ids_of(tok, pre_t), ids_of(tok, suf_t), ids_of(tok, "\n\n")
    lengths = [int(x) for x in a.lengths.split(",")]
    variants = parse_variants(a.variants)
    tree = tuple(int(x) for x in a.tree.split(","))
    lims = [int(x) for x in a.lims.split(",")]
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    want = {int(x) for x in a.docs.split(",") if x}
    tasks = [t for t in D.eval_plan_v2(tok, max_len=max(lengths), max_new=a.max_new) if t.target_len in lengths]
    log = {"args": vars(a), "docs": []}
    rd_on = False
    seen = defaultdict(int)
    for task in sorted(tasks, key=lambda t: t.target_len):
        L = task.target_len
        di = seen[L]
        seen[L] += 1
        if want and di not in want:
            continue
        if time.time() > deadline:
            print("deadline reached", flush=True)
            break
        t0 = time.time()
        body = pre_ids + task.doc_ids
        cut = max(1, len(body) - TAIL)
        pre, tail = body[:cut], body[cut:]
        if len(pre) > 140000 and not rd_on:
            rd.install(model, "vs", **PREFILL_ATTN)
            rd_on = True
        q0, max_new = task.convs[0].turns[0]
        ext0 = tail + sep + ids_of(tok, q0) + suf_ids
        budget = len(ext0) + max_new + 64
        coll = FarCollector(model, m, tap_layers_for(model.config.num_hidden_layers),
                            torch.tensor(pre[1:] + ext0[:1], dtype=torch.long), store="cpu")
        try:
            ids_t = torch.tensor(pre, dtype=torch.long, device="cuda")[None]
            dec, prefill_s = FastSpecDecoder.from_prefill(
                model, ids_t, budget, gammas=(1,), k_ws=16, sink=128, window=256, ema_decay=0.85, rb=64,
                read_kernel=a.read_kernel, tile_mode="v8" if a.read_kernel == "cuda" else "auto",
                fp8_draft_head=True, residual_tail=True)
        finally:
            coll.remove()
        n_far = len(pre) // 128
        scorer = FarScorer(dec.L, dec.hk, dec.capacity, n_far, budget, "cuda", layers=layers)
        sess = TapSession(dec, budget, scorer=scorer)
        sess.extend(ext0)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gen0 = sess.decode(max_new, EOS)
        torch.cuda.synchronize()
        dec_ms = 1000 * (time.perf_counter() - t1) / max(len(gen0), 1)
        fed, pred, taps = sess.rows()
        scores = scorer.rows(sess.n)
        traj = {"fed": fed, "pred": pred, "taps": taps[:, :3].contiguous(), "segs": list(sess.segs),
                "pos0": len(pre), "meta": {"source": task.source, "L": L, "doc": di, "n_pre": len(pre),
                                           "prefill_s": round(prefill_s, 2), "harvest_decode_ms": round(dec_ms, 2)}}
        del sess, scorer, dec
        gc.collect()
        torch.cuda.empty_cache()
        k_far, v_far = coll.k.cuda(), coll.v.cuda()
        name = f"far_{L}_{di}"
        torch.save({**traj, "scores": scores.half()}, out / f"{name}.pt")
        if a.save_kv:
            torch.save({"k": coll.k, "v": coll.v}, out / f"{name}_kv.pt")
        del coll
        t2 = time.time()
        res = sim_doc(m, traj, scores, k_far, v_far, variants, tree, lims, a.back)
        del k_far, v_far
        torch.cuda.empty_cache()
        gen = traj["segs"][0][1] - traj["segs"][0][0] + 1
        rec = {**traj["meta"], "gen": gen, "rows": len(fed), "sim_s": round(time.time() - t2, 1),
               "s": round(time.time() - t0, 1), "res": res}
        log["docs"].append(rec)
        print(f"[{(time.time() - t_start) / 60:6.1f} min] L={L} doc={di} {task.source} gen={gen} "
              f"prefill={prefill_s:.1f}s decode={dec_ms:.1f}ms/tok sim={rec['sim_s']}s "
              + " ".join(f"{k}={v['0'][0] / max(v['0'][1], 1):.3f}" for k, v in res.items()), flush=True)
        Path(out, "far_oracle.json").write_text(json.dumps(summarize(log), indent=1))
    Path(out, "far_oracle.json").write_text(json.dumps(summarize(log), indent=1))
    print(json.dumps(summarize(log)["pooled"], indent=1), flush=True)


def summarize(log):
    pooled = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in log["docs"]:
        for v, row in d["res"].items():
            for lim, (g, r) in row.items():
                acc = pooled[f"{lim}:{d['L']}"][v]
                acc[0] += g
                acc[1] += r
    tab = {k: {v: round(x[0] / max(x[1], 1), 3) for v, x in vs.items()} for k, vs in sorted(pooled.items())}
    return {**log, "pooled": tab}


if __name__ == "__main__":
    main()
