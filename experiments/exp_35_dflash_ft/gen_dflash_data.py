"""Exp 35: resumable 5-layer-tap training data generator for DFlash fine-tuning.

Why this exists:
  Existing exp 33 training shards (/scratch/dwjj/results/exp_33/train, 79 shards, 2,471 conversations) store only
  EAGLE-3's 3 entering-layer taps (2, 16, 29). DFlash conditions on 5 entering-layer taps: (2, 9, 16, 23, 30).
  Existing evalv2 shards (/scratch/dwjj/results/exp_33/evalv2) ALREADY contain all 6 layers [2, 16, 29, 9, 23, 30].

Two resumable modes (both enforce disjointness against evalv2 and eval_facts.py via `disjoint.py`):
  1. `--mode replay` (RECOMMENDED, ~1.0 H100-h total for all 2,471 conversations):
     Replays the exact deterministic exp 33 `train_plan` against existing `/scratch/dwjj/results/exp_33/train` shards,
     verifying `pos0` and `ext0` token-for-token, then teacher-forces the already-recorded `fed` tokens in 16-row
     chunks through `TapSession(..., extra_taps=(9, 23, 30)).extend(...)` with `--read-kernel cuda`, the kernel the
     exp 33 recording used (its train{0,1}_log.json args). Its reads and FP8 linears are row-invariant, so a 16-row
     extend recomputes exactly what the recording's 1-row decode steps computed. The saved `fed` / `pred` are the
     RECORDED tensors (the training targets never come from the replay). Each trajectory is gated: the replay's argmax
     must agree with the recorded `pred` on >= `--min-agree` of the rows, and its layer 2 / 16 / 29 taps are compared
     with the recorded taps (`tap_exact`, `tap_max_diff` in the log).
     Saves ~4-5x H100-hours vs autoregressive 1-token-at-a-time generation while producing the exact same 2,471
     conversations for an apples-to-apples comparison against exp 33's EAGLE-3 fine-tune.
  2. `--mode generate` (~2.0 H100-h for ~1,000 convs / ~5.0 H100-h for ~2,471 convs):
     Standalone resumable self-distillation (like exp 33's gen_data.py with `--extra-taps 9,23,30`), saving only
     DFlash's 5 entering layers [2, 9, 16, 23, 30] (or all 6 with `--keep-all-taps`).

  python -m experiments.exp_35_dflash_ft.gen_dflash_data --mode replay \\
      --src-dir /scratch/dwjj/results/exp_33/train --part 0 --nparts 2 \\
      --out /scratch/dwjj/results/exp_35/train --minutes 160 --resume
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Optional

import torch

from experiments.exp_33_long_drafter import data as D
from experiments.exp_33_long_drafter import gen_data as G
from experiments.exp_33_long_drafter.dflash_sim import DFLASH_ENTER
from experiments.exp_35_dflash_ft.disjoint import (
    DEFAULT_EVALV2_LOG,
    check_doc_meta,
    check_facts_and_ruler_blocked,
    is_clean_text,
    load_evalv2_doc_names,
)

EXTRA_TAPS_DFLASH = (9, 23, 30)


def slice_dflash_taps(taps: torch.Tensor, tap_layers: list[int], keep_all: bool = False) -> tuple[torch.Tensor, list[int]]:
    """Slice 6-layer taps [n, 6, H] down to DFlash's 5 entering layers [2, 9, 16, 23, 30] (saves 17% disk/RAM)."""
    if keep_all:
        return taps, list(tap_layers)
    idx = [tap_layers.index(e) for e in DFLASH_ENTER]
    return taps[:, idx].contiguous(), list(DFLASH_ENTER)


def _write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


class ResumableShardWriter:
    """ShardWriter with atomic writes and resume-from-state support."""

    def __init__(self, out: str | Path, tag: str, per_shard: int = 32, resume: bool = False, on_flush=None):
        self.on_flush = on_flush  # e.g. a Modal Volume commit, called after each shard + state write
        self.out = Path(out)
        self.tag = tag
        self.per = per_shard
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / f"{tag}_state.json"
        self.buf: list[dict] = []
        self.k = 0
        self.n_traj = 0
        self.n_rows = 0
        self.n_gen = 0
        self.items_done = 0
        self.src_traj_done = 0
        self.rd_on = False
        self.docs_log: list[dict] = []

        if resume and self.state_path.exists():
            st = json.loads(self.state_path.read_text())
            self.k = int(st["k"])
            self.n_traj = int(st["n_traj"])
            self.n_rows = int(st["n_rows"])
            self.n_gen = int(st["n_gen"])
            self.items_done = int(st["items_done"])
            self.src_traj_done = int(st.get("src_traj_done", 0))
            self.rd_on = bool(st.get("rd_on", False))
            self.docs_log = list(st.get("docs_log", []))

    def add(self, traj: dict) -> None:
        self.buf.append(traj)
        self.n_traj += 1
        self.n_rows += len(traj["fed"])
        self.n_gen += sum(b - a + 1 for a, b in traj["segs"])

    def flush(self) -> None:
        if self.buf:
            dest = self.out / f"{self.tag}_{self.k:04d}.pt"
            tmp = dest.with_suffix(".pt.tmp")
            torch.save(self.buf, tmp)
            os.replace(tmp, dest)
            self.k += 1
            self.buf = []

    def commit_item(self, items_done: int, src_traj_done: int, doc_entry: dict) -> None:
        self.items_done = items_done
        self.src_traj_done = src_traj_done
        self.docs_log.append(doc_entry)
        # Flush only at doc/item boundaries so saved state always matches an empty buffer on disk.
        if len(self.buf) >= self.per:
            self.flush()
            self.save_state()
            if self.on_flush is not None:
                self.on_flush()

    def save_state(self) -> None:
        _write_json_atomic(
            self.state_path,
            {
                "k": self.k,
                "n_traj": self.n_traj,
                "n_rows": self.n_rows,
                "n_gen": self.n_gen,
                "items_done": self.items_done,
                "src_traj_done": self.src_traj_done,
                "rd_on": self.rd_on,
                "docs_log": self.docs_log,
            },
        )


def _load_source_trajs(src_dir: str | Path, part: int) -> list[dict]:
    """Load existing exp 33 train shards for `part` in sorted shard order (only lightweight fields needed)."""
    p = Path(src_dir)
    files = sorted(p.glob(f"train{part}_*.pt"))
    if not files:
        raise FileNotFoundError(f"No train{part}_*.pt shards found in {src_dir}")
    out: list[dict] = []
    for f in files:
        for j, t in enumerate(torch.load(f, weights_only=False)):
            # Drop old 3-layer taps immediately to keep host RAM tiny (< 50 MB for all 1,410 trajs);
            # SourceTaps reloads them one shard at a time for the replay check.
            out.append(
                {
                    "fed": t["fed"],
                    "pred": t["pred"],
                    "segs": list(t["segs"]),
                    "pos0": int(t["pos0"]),
                    "meta": dict(t["meta"]),
                    "src_file": str(f),
                    "src_idx": j,
                    "src_tap_layers": list(t.get("tap_layers", [2, 16, 29])),
                }
            )
    return out


class SourceTaps:
    """Recorded taps of a source trajectory, loading one exp 33 shard (~0.7 GB) at a time."""

    def __init__(self):
        self.file: Optional[str] = None
        self.trajs: list[dict] = []

    def get(self, src_t: dict) -> Optional[torch.Tensor]:
        f = src_t.get("src_file")
        if f is None:
            return None
        if f != self.file:
            self.trajs = []
            gc.collect()
            self.trajs = torch.load(f, weights_only=False)
            self.file = f
        return self.trajs[int(src_t["src_idx"])]["taps"]


def recording_budget(tok, convs) -> int:
    """exp 33 gen_data.run_doc's max_new budget for a doc's conversations ([(ids or question, max_new), ...])."""
    return max(sum(len(t[0]) if isinstance(t[0], list) else len(G.ids_of(tok, t[0])) + 32 for t in c)
               + sum(t[1] for t in c) for c in convs) + 64


def replay_check(src_t: dict, pred_new: torch.Tensor, taps_all: torch.Tensor, tap_layers: list[int],
                 rec_taps: Optional[torch.Tensor]) -> dict:
    """Compare a replayed trajectory with its recording: argmax agreement (all rows and generated rows) and taps."""
    pred_rec = src_t["pred"]
    if pred_new.shape != pred_rec.shape:
        raise RuntimeError(f"replay produced {pred_new.shape[0]} rows, recording has {pred_rec.shape[0]}")
    eq = pred_new.long() == pred_rec.long()
    gen = torch.zeros_like(eq)
    for a, b in src_t["segs"]:
        gen[a:b + 1] = True
    out = {
        "agree": float(eq.float().mean()),
        "mismatch": int((~eq).sum()),
        "gen_mismatch": int((~eq & gen).sum()),
        "gen_rows": int(gen.sum()),
    }
    if rec_taps is not None:
        idx = [tap_layers.index(x) for x in src_t["src_tap_layers"]]
        new = taps_all[:, idx]
        if new.shape != rec_taps.shape:
            raise RuntimeError(f"replay taps {tuple(new.shape)} != recorded taps {tuple(rec_taps.shape)}")
        out["tap_exact"] = bool(torch.equal(new, rec_taps))
        d = new.float() - rec_taps.float()
        out["tap_max_diff"] = float(d.abs().max())
        out["tap_rel_l2"] = float(d.norm() / rec_taps.float().norm().clamp_min(1e-12))
        out["tap_rows_exact"] = float((d.abs().amax(dim=(1, 2)) == 0).float().mean())
    return out


@torch.inference_mode()
def replay_doc(
    model,
    pre_ids: list[int],
    src_trajs: list[dict],
    expected_ext0s: Optional[list[list[int]]],
    args,
    writer: ResumableShardWriter,
    src_taps: Optional[SourceTaps] = None,
    budget: Optional[int] = None,
    collect: Optional[list] = None,
) -> tuple[float, list[dict]]:
    """Prefill `pre_ids` once, then teacher-force each recorded trajectory's `fed` in 16-row chunks with 5-layer taps.
    Saves the recorded fed / pred with the new taps; raises if the replay's argmax disagrees with the recording.
    collect: append every trajectory (pass or fail, its check in meta["replay"]) to this list instead of writing it,
    so the caller can decide (plan_main's capacity search)."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import TapSession

    # The KV capacity (and with it the read kernel's split plan, i.e. its reduction order) depends on the decoder's
    # max_new budget, so the replay must use the recording's budget (`recording_budget`), not one fitted to `fed`.
    need = max(len(t["fed"]) for t in src_trajs) + 1  # TapSession: rows + 1 <= max_rows (= budget)
    if budget is None:
        budget = need + 63
    if budget < need:
        raise RuntimeError(f"recording budget {budget} < replay rows {need}")
    ids_t = torch.tensor(pre_ids, dtype=torch.long, device="cuda")[None]
    dec, prefill_s = FastSpecDecoder.from_prefill(
        model,
        ids_t,
        budget,
        gammas=(1,),
        k_ws=16,
        sink=128,
        window=256,
        ema_decay=0.85,
        rb=64,
        read_kernel=args.read_kernel,
        tile_mode="v8" if args.read_kernel == "cuda" else "auto",
        fp8_draft_head=True,
        residual_tail=True,
    )
    first = int(dec.token)
    p2 = int(pre_ids[-2]) if len(pre_ids) >= 2 else 0
    p1 = int(pre_ids[-1])
    tables0 = tuple(t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next))
    sess = TapSession(dec, budget, topk=0, extra_taps=EXTRA_TAPS_DFLASH)
    logs = []
    if expected_ext0s is None:  # checked when the plan was exported (export_replay_plan.py)
        expected_ext0s = [None] * len(src_trajs)
    for ci, (src_t, exp_ext0) in enumerate(zip(src_trajs, expected_ext0s)):
        if int(src_t["pos0"]) != len(pre_ids):
            raise RuntimeError(
                f"Replay mismatch on conv {ci}: recorded pos0={src_t['pos0']} != reconstructed len(pre_ids)={len(pre_ids)}"
            )
        fed_list = src_t["fed"].tolist()
        if exp_ext0 is not None and fed_list[: len(exp_ext0)] != exp_ext0:
            raise RuntimeError(f"Replay mismatch on conv {ci}: recorded fed[:len(ext0)] != reconstructed ext0")

        for tb, tb0 in zip((dec.tr_next, dec.bi_next, dec.tri_next), tables0):
            tb.copy_(tb0)
        dec.rewind_to(0, first, prev2=p2, prev1=p1)
        sess.reset()

        t0 = time.perf_counter()
        sess.extend(fed_list)
        torch.cuda.synchronize()
        ext_s = time.perf_counter() - t0

        fed_new, pred_new, taps_all = sess.rows()
        if not torch.equal(fed_new.long(), src_t["fed"].long()):
            raise RuntimeError(f"Replay mismatch on conv {ci}: fed rows differ from the recording")
        rec_taps = src_taps.get(src_t) if (src_taps is not None and args.check_taps) else None
        chk = replay_check(src_t, pred_new, taps_all, list(sess.tap_layers), rec_taps)
        del rec_taps
        if collect is None and chk["agree"] < args.min_agree:
            dropped = getattr(args, "dropped", None)
            if dropped is None or len(dropped) >= getattr(args, "max_drop", 0):
                raise RuntimeError(f"Replay argmax disagrees with the recording on conv {ci} of {src_t['meta']}: {chk}")
            # A recording that this replay cannot reproduce (e.g. made while the recording process was still
            # autotuning a kernel for a new shape) is left out of the training data, not trained on approximately.
            dropped.append({"meta": src_t["meta"], **chk})
            logs.append({"conv": ci, "rows": len(fed_new), "ext_s": round(ext_s, 2), "dropped": True, **chk})
            print(f"dropped trajectory {src_t['meta']}: {chk}", flush=True)
            continue
        taps_out, tl_out = slice_dflash_taps(taps_all, list(sess.tap_layers), keep_all=args.keep_all_taps)
        traj = {
            "fed": src_t["fed"],
            "pred": src_t["pred"],
            "taps": taps_out,
            "tap_layers": tl_out,
            "segs": list(src_t["segs"]),
            "pos0": len(pre_ids),
            "meta": {**src_t["meta"], "replay": {k: (round(v, 5) if isinstance(v, float) else v)
                                                 for k, v in chk.items()}, "replay_ext_s": round(ext_s, 3)},
        }
        if collect is not None:
            collect.append(traj)
        else:
            writer.add(traj)
        logs.append({"conv": ci, "rows": len(fed_new), "ext_s": round(ext_s, 2), **chk})

    del sess
    dec.graphs.clear()
    del dec
    gc.collect()
    torch.cuda.empty_cache()
    return prefill_s, logs


@torch.inference_mode()
def generate_doc(
    model,
    tok,
    parts,
    pre_ids: list[int],
    convs,
    args,
    meta: dict,
    writer: ResumableShardWriter,
) -> tuple[float, list[dict]]:
    """Fresh self-distillation for one doc/chat with DFlash's 5 entering-layer taps."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import TapSession

    _, _, end, turn = parts
    budget = (
        max(
            sum(len(t[0]) if isinstance(t[0], list) else len(G.ids_of(tok, t[0])) + 32 for t in c)
            + sum(t[1] for t in c)
            for c in convs
        )
        + 64
    )
    ids_t = torch.tensor(pre_ids, dtype=torch.long, device="cuda")[None]
    dec, prefill_s = FastSpecDecoder.from_prefill(
        model,
        ids_t,
        budget,
        gammas=(1,),
        k_ws=16,
        sink=128,
        window=256,
        ema_decay=0.85,
        rb=64,
        read_kernel=args.read_kernel,
        tile_mode="v8" if args.read_kernel == "cuda" else "auto",
        fp8_draft_head=True,
        residual_tail=True,
    )
    first = int(dec.token)
    p2 = int(pre_ids[-2]) if len(pre_ids) >= 2 else 0
    p1 = int(pre_ids[-1])
    tables0 = tuple(t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next))
    sess = TapSession(dec, budget, topk=0, extra_taps=EXTRA_TAPS_DFLASH)
    logs = []
    for ci, conv in enumerate(convs):
        for tb, tb0 in zip((dec.tr_next, dec.bi_next, dec.tri_next), tables0):
            tb.copy_(tb0)
        dec.rewind_to(0, first, prev2=p2, prev1=p1)
        sess.reset()
        sess.extend(conv[0][0])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen0 = sess.decode(conv[0][1], G.EOS)
        torch.cuda.synchronize()
        plain_ms = 1000 * (time.perf_counter() - t0) / max(len(gen0), 1)
        questions = []
        for q, mx in conv[1:]:
            sess.extend(G.ids_of(tok, end + turn.replace("<<Q>>", q)))
            sess.decode(mx, G.EOS, block=16)
            questions.append(q)
        fed, pred, taps_all = sess.rows()
        taps_out, tl_out = slice_dflash_taps(taps_all, list(sess.tap_layers), keep_all=args.keep_all_taps)
        traj = {
            "fed": fed,
            "pred": pred,
            "taps": taps_out,
            "tap_layers": tl_out,
            "segs": list(sess.segs),
            "pos0": len(pre_ids),
            "meta": {
                **meta,
                "conv": ci,
                "questions": questions,
                "prefill_s": round(prefill_s, 2),
                "plain_ms": round(plain_ms, 3),
            },
        }
        writer.add(traj)
        logs.append({"conv": ci, "rows": len(fed), "gen": [b - a + 1 for a, b in sess.segs], "plain_ms": round(plain_ms, 2)})

    del sess
    dec.graphs.clear()
    del dec
    gc.collect()
    torch.cuda.empty_cache()
    return prefill_s, logs


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Generate or replay 5-layer-tap DFlash training shards (exp 35).")
    ap.add_argument("--mode", choices=["replay", "generate"], default="replay")
    ap.add_argument("--src-dir", default="/scratch/dwjj/results/exp_33/train", help="Existing exp 33 train dir (replay)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None, help="Defaults to 3300 + part (matches exp 33 train0/train1)")
    ap.add_argument("--minutes", type=float, default=160.0)
    ap.add_argument("--max-trajs", type=int, default=0, help="Optional cap on total trajectories for this part")
    ap.add_argument("--read-kernel", default="cuda",
                    help="cuda = the exp 33 recording's kernel (replay must use it to reproduce the recording)")
    ap.add_argument("--min-agree", type=float, default=0.999,
                    help="replay: minimum per-trajectory argmax agreement with the recorded pred")
    ap.add_argument("--no-check-taps", dest="check_taps", action="store_false",
                    help="replay: skip comparing layer 2 / 16 / 29 taps with the recorded ones")
    ap.add_argument("--per-shard", type=int, default=32)
    ap.add_argument("--keep-all-taps", action="store_true", help="Store all 6 layers instead of slicing to DFlash's 5")
    ap.add_argument("--evalv2-log", default=str(DEFAULT_EVALV2_LOG))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    seed = a.seed if a.seed is not None else (3300 + a.part)
    # Fail fast if disjointness invariants are broken before spending GPU time.
    block_errs = check_facts_and_ruler_blocked()
    if block_errs:
        raise RuntimeError(f"Disjointness pre-check failed: {block_errs}")
    eval_names = load_evalv2_doc_names(a.evalv2_log)

    t_start = time.time()
    deadline = t_start + 60.0 * a.minutes

    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    tok = load_tok()
    model = load_model()
    install_fp8(model)
    parts = D.chat_template_parts(tok)
    pre_t, suf_t, _, _ = parts
    pre_ids, suf_ids = G.ids_of(tok, pre_t), G.ids_of(tok, suf_t)
    sep = G.ids_of(tok, "\n\n")

    tag = f"dflash_train{a.part}"
    writer = ResumableShardWriter(a.out, tag, per_shard=a.per_shard, resume=a.resume)
    src_trajs = _load_source_trajs(a.src_dir, a.part) if a.mode == "replay" else []

    plan = D.train_plan(tok, seed, a.part, a.nparts, G.TRAIN_LENGTHS, G.TRAIN_SOURCES)
    # Fast-forward deterministic plan past already-completed items on resume.
    for _ in range(writer.items_done):
        next(plan)
    item_idx = writer.items_done
    src_idx = writer.src_traj_done
    # The recording installed the sparse prefill once (first prefill > 140K) and kept it for every later doc.
    rd_on = writer.rd_on
    if rd_on:
        rd.install(model, "vs", **PREFILL_ATTN)
    src_taps = SourceTaps() if a.mode == "replay" else None
    logged_tune = False

    print(
        f"exp35 gen_dflash_data mode={a.mode} part={a.part}/{a.nparts} seed={seed} "
        f"resume_item={item_idx} resume_traj={writer.n_traj} eval_names={len(eval_names)}",
        flush=True,
    )

    for item in plan:
        if time.time() > deadline:
            break
        if a.max_trajs > 0 and writer.n_traj >= a.max_trajs:
            break
        if a.mode == "replay" and src_idx >= len(src_trajs):
            break

        t0 = time.time()
        if item[0] == "chat":
            _, cid, users = item
            meta = {"source": "chat", "id": cid, "L": 0}
            errs = check_doc_meta(meta, eval_names)
            if errs:
                raise RuntimeError(f"Disjointness violation on chat {cid}: {errs}")
            if not is_clean_text(" ".join(users)):
                n_skip = 1 if (a.mode == "replay" and src_idx < len(src_trajs)) else 0
                src_idx += n_skip
                item_idx += 1
                writer.commit_item(item_idx, src_idx, {**meta, "skipped": ["user turns"], "skipped_trajs": n_skip,
                                                       "logs": [], "s": 0.0})
                print(f"skipped chat {cid}: forbidden eval text in its user turns", flush=True)
                continue
            ext = pre_ids + G.ids_of(tok, users[0]) + suf_ids
            if a.mode == "replay":
                turns = [(users[0], 700)] + ([(users[1], 500)] if len(users) > 1 else [])
                bud = recording_budget(tok, [[(ext[1:], 700)] + turns[1:]])
                ps, logs = replay_doc(model, ext[:1], [src_trajs[src_idx]], [ext[1:]], a, writer, src_taps, bud)
                src_idx += 1
            else:
                turns = [(users[0], 700)] + ([(users[1], 500)] if len(users) > 1 else [])
                convs = [[(ext[1:], 700)] + turns[1:]]
                ps, logs = generate_doc(model, tok, parts, ext[:1], convs, a, meta, writer)
            entry = {"source": "chat", "id": cid, "logs": logs, "s": round(time.time() - t0, 1)}
        else:
            task = item[1]
            meta = {
                "source": task.source,
                "L": task.target_len,
                "doc_tokens": len(task.doc_ids),
                "names": task.doc_names[:4],
            }
            errs = check_doc_meta(meta, eval_names)
            if errs:
                raise RuntimeError(f"Disjointness violation on doc {meta}: {errs}")
            convs_q = [c.turns for c in task.convs]
            body = pre_ids + task.doc_ids
            cut = max(1, len(body) - G.TAIL)
            pre, tail = body[:cut], body[cut:]
            if len(pre) > 140000 and not rd_on:  # as the recording did, before any skip below
                rd.install(model, "vs", **PREFILL_ATTN)
                rd_on = True
                writer.rd_on = True
            # Full-text check: no eval_facts template / question or RULER filler anywhere in the document or its
            # questions. exp 33 built its documents with data.clean(); this also applies exp 35's extra NIAH / facts
            # question prefixes, so a hit drops the document (and, in replay, its recorded trajectories).
            dirty = [] if is_clean_text(tok.decode(task.doc_ids)) else ["document text"]
            dirty += [f"question {t[0][:60]!r}" for turns in convs_q for t in turns
                      if isinstance(t[0], str) and not is_clean_text(t[0])]
            if dirty:
                n_skip = min(len(convs_q), len(src_trajs) - src_idx) if a.mode == "replay" else 0
                src_idx += n_skip
                item_idx += 1
                entry = {**meta, "skipped": dirty, "skipped_trajs": n_skip, "logs": [], "s": 0.0}
                writer.commit_item(item_idx, src_idx, entry)
                print(f"skipped doc {meta['names']}: forbidden eval text in {dirty}", flush=True)
                continue
            ext0s = [tail + sep + G.ids_of(tok, turns[0][0]) + suf_ids for turns in convs_q]
            if a.mode == "replay":
                n_c = len(convs_q)
                batch_src = src_trajs[src_idx : src_idx + n_c]
                bud = recording_budget(tok, [[(e0, turns[0][1])] + list(turns[1:]) for e0, turns in zip(ext0s, convs_q)])
                ps, logs = replay_doc(model, pre, batch_src, ext0s[: len(batch_src)], a, writer, src_taps, bud)
                src_idx += len(batch_src)
            else:
                convs = [[(e0, turns[0][1])] + list(turns[1:]) for e0, turns in zip(ext0s, convs_q)]
                ps, logs = generate_doc(model, tok, parts, pre, convs, a, meta, writer)
            entry = {**meta, "prefill_s": round(ps, 1), "logs": logs, "s": round(time.time() - t0, 1)}

        if not logged_tune:
            entry["autotune"] = _autotune_choices()
            logged_tune = True
        item_idx += 1
        writer.commit_item(item_idx, src_idx, entry)
        print(
            f"[{(time.time() - t_start) / 60:6.1f} min] {entry.get('source')} L={entry.get('L', 0)} "
            f"traj={writer.n_traj} rows={writer.n_rows} {entry['s']}s {entry['logs']}",
            flush=True,
        )

    writer.flush()
    writer.save_state()
    log = {
        "args": vars(a),
        "seed": seed,
        "tap_layers": list(DFLASH_ENTER) if not a.keep_all_taps else [2, 16, 29, 9, 23, 30],
        "n_traj": writer.n_traj,
        "n_rows": writer.n_rows,
        "n_gen": writer.n_gen,
        "items_done": writer.items_done,
        "src_traj_done": writer.src_traj_done,
        "completed": (a.mode == "replay" and src_idx >= len(src_trajs)),
        "minutes": round((time.time() - t_start) / 60.0, 2),
        "replay_summary": replay_summary(writer.docs_log) if a.mode == "replay" else None,
        "docs": writer.docs_log,
    }
    _write_json_atomic(Path(a.out) / f"{tag}_log.json", log)
    print(
        f"done: {writer.n_traj} trajectories, {writer.n_gen} gen tokens, {writer.n_rows} rows, {log['minutes']} min, "
        f"replay {log['replay_summary']}",
        flush=True,
    )
    if a.mode == "replay" and not log["completed"]:
        # Non-zero exit so a dependent training job (afterok) never starts on partial data; resubmit to resume.
        print(f"replay incomplete: {src_idx}/{len(src_trajs)} source trajectories", flush=True)
        raise SystemExit(3)


AUTOTUNED_MODULES = ("bigger_bird.kernels.fp8_gemv", "experiments.exp_31_fast_spec.fused_rows")


def _autotuners():
    import importlib

    for mod in AUTOTUNED_MODULES:
        m = importlib.import_module(mod)
        for name in sorted(dir(m)):
            k = getattr(m, name)
            if isinstance(getattr(k, "cache", None), dict) and hasattr(k, "configs"):
                yield f"{mod}.{name}", k


def autotune_state() -> dict:
    """The configs Triton's autotuner picked in this process, per kernel and key. They are chosen by timing, so two
    processes can pick different ones; fp8_gemv's (the one-token BOS prefill of chats) change the arithmetic."""
    return {name: dict(k.cache) for name, k in _autotuners()}


def pin_autotune(state: dict) -> int:
    """Install recorded autotune choices (autotune_state of a process that reproduced the recording)."""
    n = 0
    for name, k in _autotuners():
        for key, cfg in state.get(name, {}).items():
            k.cache[key] = cfg
            n += 1
    return n


def _autotune_choices() -> dict:
    """Configs Triton's autotuner picked for exp 31's fused row kernels in this process (timing-dependent, so they can
    differ between processes and change the reduction order)."""
    out = {}
    try:
        for name, cache in autotune_state().items():
            if cache:
                out[name] = {str(key): str(cfg) for key, cfg in cache.items()}
    except Exception as e:  # diagnostics only
        out["error"] = repr(e)
    return out


def replay_summary(docs_log: list[dict]) -> dict:
    """Totals of the per-trajectory replay checks over all logged docs."""
    rows = [x for d in docs_log for x in d.get("logs", [])]
    return {
        "trajs": len(rows),
        "dropped": sum(1 for x in rows if x.get("dropped")),
        "budget_retried_docs": sum(1 for d in docs_log if len(d.get("budget_tried") or []) > 1),
        "budget_offsets_used": sorted({int(d["budget_used"]) - int(d["budget"]) for d in docs_log
                                       if d.get("budget_used") is not None}),
        "rows": sum(int(x.get("rows", 0)) for x in rows),
        "mismatch": sum(int(x.get("mismatch", 0)) for x in rows),
        "gen_mismatch": sum(int(x.get("gen_mismatch", 0)) for x in rows),
        "gen_rows": sum(int(x.get("gen_rows", 0)) for x in rows),
        "tap_checked": sum(1 for x in rows if "tap_exact" in x),
        "tap_exact": sum(1 for x in rows if x.get("tap_exact")),
        "tap_max_diff": max((float(x.get("tap_max_diff", 0.0)) for x in rows), default=0.0),
    }


# Budget offsets tried, in order, until every trajectory of a document reproduces the recording. The KV capacity
# (prompt + budget + slack) sets the read kernel's number of 256-key splits, i.e. the order its partial results are
# merged in, so the replay must land in the recording's capacity bucket. The rebuilt budget is >= 26 tokens too high
# for some documents (consistent with the recording-time exp 33 budget lacking a +32 per follow-up question); -32 is
# tried first since it leaves every capacity bucket observed to match unchanged.
BUDGET_DELTAS = (-32, 0, -64, 32, -96, -128, 64, 128, -192, -256, -320, 192, 256)


def replay_search(model, it: dict, src: list[dict], a, writer, taps) -> tuple[float, list[dict], Optional[int], list]:
    """Replay a plan item, searching the decoder budget (capacity bucket) that reproduces the recording. Writes the
    trajectories of the first budget whose every trajectory has agreement >= --min-agree; if none does, keeps the
    passing trajectories of the best try and drops (or, past --max-drop, raises on) the rest."""
    best, tried = None, []
    # A recording whose generation ran into the budget has rows close to it, so the budget can be as low as rows + 1
    # (TapSession's max_rows check); offsets that would go below that are clamped to it (once).
    floor = max(len(t["fed"]) for t in src) + 1
    cands = []
    for dlt in BUDGET_DELTAS if not a.no_search else (0,):
        bud = max(int(it["budget"]) + dlt, floor)
        if bud not in cands:
            cands.append(bud)
    for bud in cands:
        dlt = bud - int(it["budget"])
        got: list = []
        ps, logs = replay_doc(model, it["pre"].tolist(), src, None, a, writer, taps, bud, collect=got)
        score = min(x["agree"] for x in logs)
        tried.append([dlt, round(score, 5)])
        if best is None or score > best[0]:
            best = (score, ps, logs, got, bud)
        if score >= a.min_agree:
            break
    score, ps, logs, got, bud = best
    keep = getattr(a, "keep_src", None)
    for st, traj, lg in zip(src, got, logs):
        if keep is not None and st.get("src_index") not in keep:
            lg["skipped_redo"] = True  # already written by an earlier pass
            continue
        if lg["agree"] >= a.min_agree:
            writer.add(traj)
            continue
        if len(a.dropped) >= a.max_drop:
            raise RuntimeError(f"no budget in {tried} reproduces {traj['meta']}: {lg}")
        a.dropped.append({"meta": traj["meta"], **lg})
        lg["dropped"] = True
        print(f"dropped trajectory {traj['meta']}: {lg}", flush=True)
    return ps, logs, (bud if score >= a.min_agree else None), tried


class DictTaps:
    """Recorded taps of the exported tap sample (export_replay_plan.py), keyed by source trajectory index."""

    def __init__(self, taps: dict):
        self.taps = taps

    def get(self, src_t: dict) -> Optional[torch.Tensor]:
        return self.taps.get(src_t.get("src_index"))


def plan_main(argv: Optional[list[str]] = None, on_flush=None) -> dict:
    """Replay an exported plan (export_replay_plan.py) on any H100 box: no datasets or tokenizer needed, only the
    target weights. --items selects plan items (diag); otherwise the whole plan, resumable from --out."""
    ap = argparse.ArgumentParser(description="Replay an exported exp 35 plan with DFlash's 5-layer taps.")
    ap.add_argument("--plan-dir", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--items", default="", help="comma list of plan item indices, or 'taps' for the tap-sample items")
    ap.add_argument("--minutes", type=float, default=600.0)
    ap.add_argument("--read-kernel", default="cuda")
    ap.add_argument("--min-agree", type=float, default=0.999)
    ap.add_argument("--no-check-taps", dest="check_taps", action="store_false")
    ap.add_argument("--keep-all-taps", action="store_true")
    ap.add_argument("--per-shard", type=int, default=32)
    ap.add_argument("--no-save", action="store_true", help="diag: check only, write no shards")
    ap.add_argument("--pin-autotune", default="", help="torch file of autotune_state() to install before any kernel runs")
    ap.add_argument("--save-autotune", default="", help="write this process's autotune_state() here at the end")
    ap.add_argument("--keep-src", default="", help="redo pass: write only these source trajectory indices")
    ap.add_argument("--tag-suffix", default="", help="shard tag suffix (e.g. 'r' for a redo pass over dropped items)")
    ap.add_argument("--no-search", action="store_true", help="use the plan's budget only (no capacity search)")
    ap.add_argument("--budget-deltas", default="", help="diag: replay each item once per budget offset (comma list)")
    ap.add_argument("--max-drop", type=int, default=0,
                    help="leave out up to this many trajectories that fail --min-agree (logged), then fail hard")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t_start = time.time()
    deadline = t_start + 60.0 * a.minutes
    a.dropped = []
    a.keep_src = {int(x) for x in a.keep_src.split(",") if x.strip()} if a.keep_src else None

    pdir = Path(a.plan_dir)
    plan = torch.load(pdir / f"plan{a.part}.pt", weights_only=False)
    tp = pdir / f"taps_sample{a.part}.pt"
    taps = DictTaps(torch.load(tp, weights_only=False) if tp.exists() else {})
    items, trajs = plan["items"], plan["trajs"]
    for i, t in enumerate(trajs):
        t["src_index"] = i
        t["src_tap_layers"] = t.get("tap_layers", [2, 16, 29])
    if a.items == "taps":
        sel = [i for i, r in enumerate(items) if r.get("tap_sample")]
    elif a.items:
        sel = [int(x) for x in a.items.split(",")]
    else:
        sel = list(range(len(items)))

    from experiments.exp_21_kascade.common import load_model
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    model = load_model()
    install_fp8(model)
    if a.pin_autotune:
        print(f"pinned {pin_autotune(torch.load(a.pin_autotune, weights_only=False))} autotune choices", flush=True)
    tag = f"dflash_train{a.part}{a.tag_suffix}"
    writer = ResumableShardWriter(a.out, tag, per_shard=a.per_shard, resume=a.resume, on_flush=on_flush)
    if a.no_save:
        writer.add = lambda traj: None
    rd_on = False
    print(f"exp35 plan replay part={a.part} items={len(sel)} resume_at={writer.items_done} kernel={a.read_kernel}",
          flush=True)
    pos = writer.items_done
    while pos < len(sel):
        if time.time() > deadline:
            break
        it = items[sel[pos]]
        t0 = time.time()
        if it["rd"] and not rd_on:
            rd.install(model, "vs", **PREFILL_ATTN)
            rd_on = True
        if it["skipped"]:
            entry = {**it["meta"], "item": sel[pos], "skipped": it["skipped"], "skipped_trajs": len(it["src"]),
                     "logs": [], "s": 0.0}
        else:
            src = [trajs[i] for i in it["src"]]
            for dlt in [int(x) for x in a.budget_deltas.split(",") if x.strip()]:
                _, lg = replay_doc(model, it["pre"].tolist(), src, None, a, writer, taps, int(it["budget"]) + dlt,
                                   collect=[])
                print(f"  budget {int(it['budget']) + dlt:6d} (delta {dlt:+d}): "
                      f"{[(x['agree'], x['mismatch']) for x in lg]}", flush=True)
            ps, logs, used, tried = replay_search(model, it, src, a, writer, taps)
            entry = {**it["meta"], "item": sel[pos], "prefill_s": round(ps, 1), "logs": logs,
                     "budget": int(it["budget"]), "budget_used": used, "budget_tried": tried,
                     "s": round(time.time() - t0, 1)}
            if pos == 0 or not writer.docs_log:
                entry["autotune"] = _autotune_choices()
        pos += 1
        writer.commit_item(pos, it["src"][-1] + 1 if it["src"] else writer.src_traj_done, entry)
        print(f"[{(time.time() - t_start) / 60:6.1f} min] item {sel[pos - 1]} {entry.get('source')} "
              f"L={entry.get('L', 0)} traj={writer.n_traj} {entry['s']}s tried={entry.get('budget_tried')} "
              f"{[(x['agree'], x['gen_mismatch'], x.get('tap_exact'), x.get('tap_rel_l2'), x.get('dropped')) for x in entry['logs']]}",
              flush=True)
    writer.flush()
    writer.save_state()
    log = {"args": vars(a), "items": len(sel), "items_done": writer.items_done, "n_traj": writer.n_traj,
           "n_rows": writer.n_rows, "completed": writer.items_done >= len(sel),
           "minutes": round((time.time() - t_start) / 60.0, 2), "replay_summary": replay_summary(writer.docs_log),
           "docs": writer.docs_log}
    _write_json_atomic(Path(a.out) / f"{tag}_log.json", log)
    if a.save_autotune:
        torch.save(autotune_state(), a.save_autotune)
    if on_flush is not None:
        on_flush()
    print(f"done: {log['items_done']}/{len(sel)} items, {writer.n_traj} trajectories, replay {log['replay_summary']}",
          flush=True)
    return log


if __name__ == "__main__":
    main()
