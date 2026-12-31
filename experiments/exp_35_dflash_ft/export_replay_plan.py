"""Exp 35: export a self-contained replay plan from exp 33's training data (CPU only; runs where the data lives).

The replay (gen_dflash_data.py --mode plan) teacher-forces exp 33's recorded trajectories through the target with
DFlash's extra taps. It needs, per exp 33 train_plan item: the prefill ids (chat prefix + document minus its last
TAIL tokens), the recording's decoder budget (the KV capacity, hence the read kernel's split plan, depends on it),
and the recorded trajectories (fed / pred / segs / pos0 / meta). Rebuilding the prefill ids needs the exp 33 source
datasets and the CODE_TRAIN packages' installed sources, so this export runs on Fir; the plan itself is ~100 MB per
part and is all a remote GPU (Modal) needs besides the public model weights.

Checks done here (the GPU side does not need the datasets): every item is structurally in the train split
(disjoint.check_doc_meta) and free of eval_facts / RULER text (dirty items are kept as `skipped`); each recorded
trajectory's pos0 equals the rebuilt prefill length and its fed starts with the rebuilt first-turn ids.

  python -m experiments.exp_35_dflash_ft.export_replay_plan --part 0 --out /scratch/dwjj/results/exp_35/plan
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.exp_33_long_drafter import data as D
from experiments.exp_33_long_drafter import gen_data as G
from experiments.exp_35_dflash_ft.disjoint import (
    check_doc_meta,
    check_facts_and_ruler_blocked,
    is_clean_text,
    load_evalv2_doc_names,
)
from experiments.exp_35_dflash_ft.gen_dflash_data import recording_budget

RD_THRESHOLD = 140000  # gen_data installs the sparse prefill at the first prefill longer than this


def _src_shards(src_dir: Path, part: int) -> list[Path]:
    files = sorted(src_dir.glob(f"train{part}_*.pt"))
    if not files:
        raise FileNotFoundError(f"no train{part}_*.pt in {src_dir}")
    return files


def export(part: int, nparts: int, seed: int, src_dir: Path, out: Path, tap_items: dict, evalv2_log: str) -> dict:
    errs = check_facts_and_ruler_blocked()
    if errs:
        raise RuntimeError(f"disjointness pre-check failed: {errs}")
    eval_names = load_evalv2_doc_names(evalv2_log)
    from experiments.exp_21_kascade.common import load_tok

    tok = load_tok()
    parts = D.chat_template_parts(tok)
    pre_t, suf_t, _, _ = parts
    pre_ids, suf_ids = G.ids_of(tok, pre_t), G.ids_of(tok, suf_t)
    sep = G.ids_of(tok, "\n\n")

    # recorded trajectories (taps dropped; a few kept for the replay's tap check)
    trajs, where = [], []
    for f in _src_shards(src_dir, part):
        for j, t in enumerate(torch.load(f, weights_only=False)):
            trajs.append({"fed": t["fed"].int(), "pred": t["pred"].int(), "segs": [tuple(s) for s in t["segs"]],
                          "pos0": int(t["pos0"]), "meta": dict(t["meta"]),
                          "tap_layers": list(t.get("tap_layers", [2, 16, 29]))})
            where.append((f, j))
    print(f"part {part}: {len(trajs)} recorded trajectories", flush=True)

    plan = D.train_plan(tok, seed, part, nparts, G.TRAIN_LENGTHS, G.TRAIN_SOURCES)
    items, src_idx, rd_on = [], 0, False
    n_chat = n_short = n_long = 0
    tap_src: list[int] = []
    for item in plan:
        if src_idx >= len(trajs):
            break
        if item[0] == "chat":
            _, cid, users = item
            meta = {"source": "chat", "id": cid, "L": 0}
            e = check_doc_meta(meta, eval_names)
            if e:
                raise RuntimeError(f"disjointness violation on chat {cid}: {e}")
            ext = pre_ids + G.ids_of(tok, users[0]) + suf_ids
            turns = [(users[0], 700)] + ([(users[1], 500)] if len(users) > 1 else [])
            convs = [[(ext[1:], 700)] + turns[1:]]
            pre, ext0s = ext[:1], [ext[1:]]
            dirty = [] if is_clean_text(" ".join(users)) else ["user turns"]
        else:
            task = item[1]
            meta = {"source": task.source, "L": task.target_len, "doc_tokens": len(task.doc_ids),
                    "names": task.doc_names[:4]}
            e = check_doc_meta(meta, eval_names)
            if e:
                raise RuntimeError(f"disjointness violation on doc {meta}: {e}")
            convs_q = [c.turns for c in task.convs]
            body = pre_ids + task.doc_ids
            cut = max(1, len(body) - G.TAIL)
            pre, tail = body[:cut], body[cut:]
            ext0s = [tail + sep + G.ids_of(tok, turns[0][0]) + suf_ids for turns in convs_q]
            convs = [[(e0, turns[0][1])] + list(turns[1:]) for e0, turns in zip(ext0s, convs_q)]
            dirty = [] if is_clean_text(tok.decode(task.doc_ids)) else ["document text"]
            dirty += [f"question {t[0][:60]!r}" for turns in convs_q for t in turns
                      if isinstance(t[0], str) and not is_clean_text(t[0])]
        if len(pre) > RD_THRESHOLD and not rd_on:  # the recording switched before running (or skipping) this item
            rd_on = True
        n_src = min(len(ext0s), len(trajs) - src_idx)
        src = list(range(src_idx, src_idx + n_src))
        for k, si in enumerate(src):
            t = trajs[si]
            if t["pos0"] != len(pre):
                raise RuntimeError(f"item {len(items)}: recorded pos0 {t['pos0']} != rebuilt prefill {len(pre)}")
            if t["fed"][: len(ext0s[k])].tolist() != list(ext0s[k]):
                raise RuntimeError(f"item {len(items)}: recorded fed does not start with the rebuilt first turn")
        rec = {"kind": item[0], "meta": meta, "pre": torch.tensor(pre, dtype=torch.int32),
               "budget": recording_budget(tok, convs), "src": src, "rd": rd_on, "skipped": dirty or None}
        # tap sample: the first few chat items, short docs and one long doc (all of an item's convs, at most 2)
        if not dirty:
            L = int(meta.get("L", 0))
            pick = (item[0] == "chat" and n_chat < tap_items["chat"]) or \
                   (item[0] != "chat" and L <= 16384 and n_short < tap_items["short"]) or \
                   (item[0] != "chat" and L >= 65536 and n_long < tap_items["long"])
            if pick:
                n_chat += item[0] == "chat"
                n_short += item[0] != "chat" and L <= 16384
                n_long += item[0] != "chat" and L >= 65536
                rec["tap_sample"] = True
                tap_src += src[:2]
        items.append(rec)
        src_idx += n_src

    # recorded taps for the sample, loaded one shard at a time
    taps = {}
    by_file: dict = {}
    for si in tap_src:
        by_file.setdefault(where[si][0], []).append(si)
    for f, sis in by_file.items():
        shard = torch.load(f, weights_only=False)
        for si in sis:
            taps[si] = shard[where[si][1]]["taps"].clone()
        del shard

    out.mkdir(parents=True, exist_ok=True)
    torch.save({"part": part, "seed": seed, "items": items, "trajs": trajs}, out / f"plan{part}.pt")
    torch.save(taps, out / f"taps_sample{part}.pt")
    summary = {"part": part, "seed": seed, "items": len(items), "trajs": len(trajs), "src_used": src_idx,
               "skipped_items": sum(1 for r in items if r["skipped"]),
               "skipped_trajs": sum(len(r["src"]) for r in items if r["skipped"]),
               "prefill_tokens": sum(int(r["pre"].numel()) for r in items),
               "rows": sum(int(t["fed"].numel()) for t in trajs), "rd_items": sum(1 for r in items if r["rd"]),
               "tap_sample_trajs": sorted(taps), "tap_sample_items": [i for i, r in enumerate(items)
                                                                      if r.get("tap_sample")]}
    (out / f"plan{part}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if src_idx != len(trajs):
        raise RuntimeError(f"plan ran out after {src_idx}/{len(trajs)} recorded trajectories")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--nparts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None, help="default 3300 + part (exp 33's train0 / train1)")
    ap.add_argument("--src-dir", default="/scratch/dwjj/results/exp_33/train")
    ap.add_argument("--evalv2-log", default=None)
    ap.add_argument("--tap-chat", type=int, default=3)
    ap.add_argument("--tap-short", type=int, default=3)
    ap.add_argument("--tap-long", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    from experiments.exp_35_dflash_ft.disjoint import DEFAULT_EVALV2_LOG
    s = export(a.part, a.nparts, a.seed if a.seed is not None else 3300 + a.part, Path(a.src_dir), Path(a.out),
               {"chat": a.tap_chat, "short": a.tap_short, "long": a.tap_long}, a.evalv2_log or str(DEFAULT_EVALV2_LOG))
    print(json.dumps(s), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
