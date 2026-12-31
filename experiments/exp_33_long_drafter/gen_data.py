"""Exp 33: self-distillation trajectories from Nemotron-8B-UltraLong-1M (FP8 weights, 4-bit TurboKV, greedy), with
the EAGLE-3 hidden-state taps recorded by the exact plain-step kernels (taps.py).

Per document: one prefill of (chat prefix + document minus its last TAIL tokens) with FastSpecDecoder.from_prefill,
then for each conversation: rewind to the prefill, teacher-force (document tail + question + assistant header) with
taps, greedy-decode with taps, optionally a follow-up turn. One trajectory = one conversation:
  fed [n] int32, pred [n] int32, taps [n, 3, 4096] bf16, segs [(i0, i_last)], pos0 (absolute position of row 0),
  meta. Eval trajectories also keep prompt_ids (everything before the first generated token) for the lookup sim and
  exp 31's lossless self-draft reference (`ref`: tokens/verify, ms/token, token match vs our plain decode).

  python -m experiments.exp_33_long_drafter.gen_data --mode train --part 0 --nparts 2 --minutes 150 --out DIR
  python -m experiments.exp_33_long_drafter.gen_data --mode eval --out DIR
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.exp_33_long_drafter import data as D

TAIL = 256
EOS = (128009, 128001)
TRAIN_LENGTHS = [(2048, 0.08), (4096, 0.10), (8192, 0.15), (16384, 0.15), (32768, 0.20), (65536, 0.17),
                 (131072, 0.15)]
TRAIN_SOURCES = {"pg19": 0.30, "arxiv": 0.20, "govreport": 0.15, "wiki": 0.12, "code": 0.23}
NIAH_DOCS = [(131072, 2), (524288, 2), (1048576, 1)]          # exp 25 / exp 31 doc prompts (n file, take first)


class ShardWriter:
    def __init__(self, out, tag, per_shard=32):
        self.out, self.tag, self.per, self.buf, self.k = Path(out), tag, per_shard, [], 0
        self.out.mkdir(parents=True, exist_ok=True)
        self.n_traj = self.n_rows = self.n_gen = 0

    def add(self, traj):
        self.buf.append(traj)
        self.n_traj += 1
        self.n_rows += len(traj["fed"])
        self.n_gen += sum(b - a + 1 for a, b in traj["segs"])
        if len(self.buf) >= self.per:
            self.flush()

    def flush(self):
        if self.buf:
            torch.save(self.buf, self.out / f"{self.tag}_{self.k:04d}.pt")
            self.k += 1
            self.buf = []


def ids_of(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]




@torch.inference_mode()
def _poison_drafts(dec):
    """Exp 31's hierarchical round reads drafts from out[S0:S0 + gamma] even where this round's draft forwards wrote
    nothing; those slots must not hold tokens from an earlier decode of the same continuation (the plain reference,
    an earlier arm, or graph-capture warmup), which would be read as perfect drafts."""
    s = int(dec.step_i)
    poison = int(dec.model.config.vocab_size) - 1          # last (padding) row of the lm_head: a valid embedding, never a greedy output
    for b in (dec.out, getattr(dec, "out2", None)):
        if b is not None:
            b[s:].fill_(poison)


@torch.inference_mode()
def ref_arm(dec, tables1, ext0, fed, gen0, g, nd, n_max):
    """One leak-free exp 31 reference run: graphs captured (and their warmup rounds discarded) first, then lookup
    tables restored to the post-prompt state, decoder rewound, future draft slots poisoned, timed generate."""
    def reset():
        for t, t1 in zip((dec.tr_next, dec.bi_next, dec.tri_next), tables1):
            t.copy_(t1)
        dec.rewind_to(len(ext0), int(fed[len(ext0)]), prev2=int(ext0[-2]), prev1=int(ext0[-1]))
        _poison_drafts(dec)
    reset()
    dec.generate(8, eos=EOS, gamma=g, n_dfwd=nd, hier_k=4, graph=True)      # capture + warmup (discarded)
    reset()
    toks, info = dec.generate(n_max, eos=EOS, gamma=g, n_dfwd=nd, hier_k=4, graph=True)
    return {"tpv": round(info["emitted"] / max(info["rounds"], 1), 3), "rounds": info["rounds"],
            "emitted": info["emitted"], "n_max": n_max,
            "ms_per_token": round(1000 * info["seconds"] / max(len(toks), 1), 3),
            "match": toks == gen0[:len(toks)] and len(toks) == min(n_max, len(gen0))}


@torch.inference_mode()
def run_doc(model, tok, parts, pre_ids, convs, args, meta, writer, ref_arms=(), keep_prompt=False):
    """pre_ids: prefilled ids. convs: list of [(ext_ids_or_question, max_new)] turns; the first turn's ids are given
    in full (tail + question + header), later turns are question texts."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import TapSession
    pre, suf, end, turn = parts
    budget = max(sum(len(t[0]) if isinstance(t[0], list) else len(ids_of(tok, t[0])) + 32 for t in c) +
                 sum(t[1] for t in c) for c in convs) + 64
    ids_t = torch.tensor(pre_ids, dtype=torch.long, device="cuda")[None]
    gammas = tuple(sorted({g for g, _ in ref_arms})) or (1,)
    dec, prefill_s = FastSpecDecoder.from_prefill(model, ids_t, budget, gammas=gammas, k_ws=16, sink=128,
                                                  window=256, ema_decay=0.85, rb=64, read_kernel=args.read_kernel,
                                                  tile_mode="v8" if args.read_kernel == "cuda" else "auto",
                                                  fp8_draft_head=True, residual_tail=True)
    first = int(dec.token)
    p2, p1 = (int(pre_ids[-2]) if len(pre_ids) >= 2 else 0), int(pre_ids[-1])
    tables0 = tuple(t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next))
    extra = tuple(int(x) for x in getattr(args, "extra_taps", "").split(",") if x)
    sess = TapSession(dec, budget, topk=getattr(args, "topk", 0), extra_taps=extra)
    logs = []
    for ci, conv in enumerate(convs):
        for t, t0 in zip((dec.tr_next, dec.bi_next, dec.tri_next), tables0):
            t.copy_(t0)
        dec.rewind_to(0, first, prev2=p2, prev1=p1)
        sess.reset()
        ext0 = conv[0][0]
        sess.extend(ext0)
        tables1 = tuple(t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen0 = sess.decode(conv[0][1], EOS)
        torch.cuda.synchronize()
        plain_ms = 1000 * (time.perf_counter() - t0) / max(len(gen0), 1)
        questions = [conv[0][0]]
        for q, mx in conv[1:]:
            sess.extend(ids_of(tok, end + turn.replace("<<Q>>", q)))
            sess.decode(mx, EOS, block=16)              # untimed follow-up turns
            questions.append(q)
        fed, pred, taps = sess.rows()
        traj = {"fed": fed, "pred": pred, "taps": taps, "tap_layers": list(sess.tap_layers), "segs": list(sess.segs),
                "pos0": len(pre_ids),
                "meta": {**meta, "conv": ci, "questions": [q for q in questions if isinstance(q, str)],
                         "prefill_s": round(prefill_s, 2), "plain_ms": round(plain_ms, 3)}}
        if sess.topk:
            traj["topv"], traj["topi"] = sess.top_rows()
        if keep_prompt:
            traj["prompt_ids"] = torch.tensor(list(pre_ids) + list(ext0), dtype=torch.int32)
        ref = {}
        for g, nd in ref_arms:                  # exp 31 lossless self-draft on the same first turn
            for n_max in sorted({min(256, len(gen0)), len(gen0)}):
                ref[f"hier_g{g}_d{nd}" + ("" if n_max == len(gen0) else f"_n{n_max}")] = ref_arm(
                    dec, tables1, ext0, fed, gen0, g, nd, n_max)
        if ref:
            traj["ref"] = ref
        writer.add(traj)
        logs.append({"conv": ci, "rows": len(fed), "gen": [b - a + 1 for a, b in sess.segs],
                     "plain_ms": round(plain_ms, 2), **({"ref": ref} if ref else {})})
    del sess
    dec.graphs.clear()
    del dec
    gc.collect()
    torch.cuda.empty_cache()
    return prefill_s, logs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3300)
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--read-kernel", default="cuda")
    ap.add_argument("--no-niah", action="store_true")
    ap.add_argument("--eval-plan", choices=["v1", "v2"], default="v1")
    ap.add_argument("--topk", type=int, default=0, help="also record the target's top-k logits per row")
    ap.add_argument("--extra-taps", default="", help="more tapped layers after EAGLE-3's (e.g. 9,23,30 for DFlash)")
    ap.add_argument("--max-new", type=int, default=1024, help="eval v2 generation length")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t_start = time.time()
    deadline = t_start + 60 * a.minutes

    from experiments.exp_21_kascade.common import load_model, load_tok
    from bigger_bird.runtime.fp8 import install_fp8
    from bigger_bird.attention import attention as rd
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    tok = load_tok()
    model = load_model()
    install_fp8(model)
    parts = D.chat_template_parts(tok)
    pre_t, suf_t, end_t, turn_t = parts
    pre_ids, suf_ids = ids_of(tok, pre_t), ids_of(tok, suf_t)
    sep = ids_of(tok, "\n\n")
    tag = f"{a.mode}{a.part}" if a.mode == "train" else ("eval" if a.eval_plan == "v1" else "evalv2")
    writer = ShardWriter(a.out, tag, per_shard=32 if a.mode == "train" else 8)
    log = {"args": vars(a), "docs": [], "licenses": D.package_licenses(D.CODE_TRAIN + D.CODE_EVAL)}
    rd_on = False

    def doc_job(task_ids, convs_q, meta, ref_arms=(), keep_prompt=False):
        nonlocal rd_on
        body = pre_ids + task_ids
        cut = max(1, len(body) - TAIL)
        pre, tail = body[:cut], body[cut:]
        if len(pre) > 140000 and not rd_on:
            rd.install(model, "vs", **PREFILL_ATTN)
            rd_on = True
        convs = []
        for turns in convs_q:
            q0, m0 = turns[0]
            convs.append([(tail + sep + ids_of(tok, q0) + suf_ids, m0)] + list(turns[1:]))
        return run_doc(model, tok, parts, pre, convs, a, meta, writer, ref_arms, keep_prompt)

    if a.mode == "train":
        plan = D.train_plan(tok, a.seed, a.part, a.nparts, TRAIN_LENGTHS, TRAIN_SOURCES)
        for item in plan:
            if time.time() > deadline:
                break
            t0 = time.time()
            if item[0] == "chat":
                _, cid, users = item
                turns = [(users[0], 700)] + ([(users[1], 500)] if len(users) > 1 else [])
                ext = pre_ids + ids_of(tok, users[0]) + suf_ids
                convs = [[(ext[1:], 700)] + turns[1:]]
                ps, logs = run_doc(model, tok, parts, ext[:1], convs, a, {"source": "chat", "id": cid, "L": 0},
                                   writer)
                log["docs"].append({"source": "chat", "id": cid, "logs": logs, "s": round(time.time() - t0, 1)})
            else:
                task = item[1]
                convs_q = [c.turns for c in task.convs]
                meta = {"source": task.source, "L": task.target_len, "doc_tokens": len(task.doc_ids),
                        "names": task.doc_names[:4]}
                ps, logs = doc_job(task.doc_ids, convs_q, meta)
                log["docs"].append({**meta, "prefill_s": round(ps, 1), "logs": logs, "s": round(time.time() - t0, 1)})
            d = log["docs"][-1]
            print(f"[{(time.time() - t_start) / 60:6.1f} min] {d.get('source')} L={d.get('L')} "
                  f"traj={writer.n_traj} gen_tokens={writer.n_gen} rows={writer.n_rows} "
                  f"{[(x['gen'], x['plain_ms']) for x in d['logs']]} {d['s']}s", flush=True)
    else:
        arms = ((11, 4), (7, 2))
        tasks = D.eval_plan(tok, max_len=a.max_len) if a.eval_plan == "v1" else \
            D.eval_plan_v2(tok, max_len=a.max_len, max_new=a.max_new)
        niah = []
        if not a.no_niah:
            from experiments.exp_25_self_spec.bench_turbo_self_spec import build_prompts
            for L, nfile in NIAH_DOCS:
                if a.max_len and L > a.max_len:
                    continue
                ids = build_prompts(tok, L, nfile, 4.0, "experiments/exp_25_self_spec/results/prompts")[0].tolist()
                niah.append((L, ids))
        jobs = [("doc", t.target_len, t) for t in tasks] + [("niah", L, ids) for L, ids in niah]
        jobs.sort(key=lambda j: j[1])
        for kind, L, obj in jobs:
            if time.time() > deadline:
                break
            t0 = time.time()
            if kind == "doc":
                meta = {"source": obj.source, "L": L, "doc_tokens": len(obj.doc_ids), "names": obj.doc_names[:20]}
                ps, logs = doc_job(obj.doc_ids, [c.turns for c in obj.convs], meta, arms, keep_prompt=True)
            else:
                meta = {"source": "niah_doc", "L": L, "doc_tokens": len(obj)}
                cut = len(obj) - TAIL - 40
                if cut > 140000 and not rd_on:
                    rd.install(model, "vs", **PREFILL_ATTN)
                    rd_on = True
                ps, logs = run_doc(model, tok, parts, obj[:cut], [[(obj[cut:], 256)]], a, meta, writer, arms,
                                   keep_prompt=True)
            log["docs"].append({**meta, "prefill_s": round(ps, 1), "logs": logs, "s": round(time.time() - t0, 1)})
            print(f"[{(time.time() - t_start) / 60:6.1f} min] {meta['source']} L={L} n={meta['doc_tokens']} "
                  f"prefill={ps:.1f}s {logs}", flush=True)
    writer.flush()
    log.update({"n_traj": writer.n_traj, "n_rows": writer.n_rows, "n_gen": writer.n_gen,
                "minutes": round((time.time() - t_start) / 60, 1)})
    Path(a.out, f"{tag}_log.json").write_text(json.dumps(log, indent=1))
    print(f"done: {writer.n_traj} trajectories, {writer.n_gen} generated tokens, {writer.n_rows} rows, "
          f"{log['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
