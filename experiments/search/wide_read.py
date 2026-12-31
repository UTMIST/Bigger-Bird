"""Paired Stage R pilot on the 40 BABILong 1M development prompts (qa1–5, indices 48–55).

Measure retrieval before choosing which first reads to run. Never use fact
positions or target answers to rank text. Keep all final reads dense at 2K.
"""
import argparse
import hashlib
import os
from pathlib import Path
import random
from statistics import mean
import threading
from time import perf_counter

import numpy as np

from experiments.dual_memory import dual_memory as dm
from experiments.search import keyword

WIDTHS = (16, 64, 128)
JOBS = [(f"qa{t}", i) for i in range(48, 56) for t in range(1, 6)]


def coverage(rows, width):
    counts = [r["retrieved"][str(width)]["hits"] for r in rows]
    return (mean(k / r["facts"] for k, r in zip(counts, rows)),
            sum(k == r["facts"] for k, r in zip(counts, rows)))


def choose(rows):
    """Five percentage points in mean inserted-token recall or two extra complete stories."""
    def improves(a, b):
        x, m = coverage(rows, a)
        y, n = coverage(rows, b)
        return x - y >= 0.05 - 1e-12 or m - n >= 2

    if not improves(128, 16) and not improves(64, 16):
        return []
    arms = [("dense", 16)]
    if improves(64, 16):
        arms.extend([("v3", 64), ("dense", 64)])
        if improves(128, 64):
            arms.append(("v3", 128))
    else:
        arms.extend([("v3", 128), ("dense", 128)])
    return arms


def retrieve(reader, item):
    t = perf_counter()
    _, _, lists, _, _ = dm.ranked_lists(reader, item)
    shared = perf_counter() - t
    cuts, info = {}, {}
    for w in WIDTHS:
        t = perf_counter()
        sel = keyword.in_turn(len(item.ids), item.head, item.tail, lists, w * 1024)
        seconds = shared + perf_counter() - t
        if cuts and not np.isin(cuts[max(cuts)], sel, assume_unique=True).all():
            raise ValueError("retrieval must be nested")
        cuts[w] = sel
        info[str(w)] = dict(hits=int(np.isin(item.gold_pos, sel).sum()), tokens=len(sel), search_s=seconds)
    return cuts, info


def probe(reader, ids, mode):
    """Both signals in one pass. Layers after 23 cannot affect the selection."""
    import torch
    from bigger_bird.attention.lean_prefill import lean_prefill
    from experiments.prefill import scale_1m as s1
    from experiments.search.zoom_r1 import MIDL

    dense = mode == "dense"
    s1.set_arm(reader.model, s1.ARMS["dense" if dense else "v3_evict"])
    z = {"r": dm.ROWS, "r1": True}
    lean_prefill(reader.model, torch.from_numpy(ids).cuda()[None], dense=dense, zoom=z, upto=MIDL[1])
    scores = [z[key][slice(*MIDL)].sum(0).cpu().numpy() for key in ("r1", "scores")]
    if not np.isfinite(scores).all():
        raise ValueError("invalid attention scores")
    return scores


def evaluate(reader, item, sel, mode):
    import torch
    torch.cuda.synchronize()
    t = perf_counter()
    pair = probe(reader, item.ids[sel], mode)
    kept, _, _ = reader.narrow(item, sel, *pair, dm.READ)
    torch.cuda.synchronize()
    middle = perf_counter()
    log, _ = reader.read(item.ids[kept], item.max_new)
    torch.cuda.synchronize()
    elapsed = perf_counter() - middle
    assert len(kept) <= dm.READ + item.head + len(item.ids) - item.tail
    assert np.isin(kept, sel).all()
    return dict(hits=int(np.isin(item.gold_pos, kept).sum()), tokens=len(kept),
                score=int(item.score(log["response"])), response=log["response"],
                select_s=middle - t, answer_s=elapsed, capture_included=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--hard-seconds", type=int, default=900, choices=range(1, 1201), metavar="1..1200")
    args = p.parse_args()
    start = perf_counter()
    timer = threading.Timer(args.hard_seconds, os._exit, args=(3,))
    timer.daemon = True
    timer.start()
    import torch
    from bigger_bird.runtime.model_config import model_metadata, NEMOTRON4M_ID, REVISIONS
    from experiments.dual_memory.stage_u_run import setup
    from experiments.prefill import scale_1m as s1
    from experiments.search import longmem_run as lr
    from experiments.search.attn_hop import Item

    torch.set_grad_enabled(False)
    folder = Path("/vol/results/wide_read") / args.tag
    folder.mkdir(parents=True, exist_ok=False)
    model = model_metadata()
    assert model["model_id"] == NEMOTRON4M_ID and model["resolved_revision"] == REVISIONS[NEMOTRON4M_ID]
    assert model["prompt_format"] == "chat"
    rows = []
    run = dict(model=model, rows=rows, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               embed=lr.EMBED, v3=s1.ARMS["v3_evict"], runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def save(msg):
        run["seconds"] = perf_counter() - start
        lr.write_json(folder / "pilot.json", run)
        print(f"{run['seconds']:.1f}s {msg}", flush=True)

    reader, table = setup()
    run["kernel"] = s1.KERNEL
    warm = Item.babilong(reader.tok, table, "qa1", 63, 1048576)
    retrieve(reader, warm)
    save("search warm")
    batch = []
    for task, idx in JOBS:
        item = Item.babilong(reader.tok, table, task, idx, 1048576)
        cuts, info = retrieve(reader, item)
        rows.append(dict(name=item.name, n=len(item.ids), facts=len(item.gold_pos), retrieved=info, arms={},
                         sha256=hashlib.sha256(item.ids.tobytes()).hexdigest()))
        del item.texts
        batch.append((item, cuts))
        save(f"search {len(rows)} {item.name}")
    arms = choose(rows)
    run["arms"] = arms
    save(f"coverage {[(w, coverage(rows, w)) for w in WIDTHS]}, arms {arms}")
    if not arms:
        return
    short = np.r_[0:warm.head + 1800, warm.tail:len(warm.ids)]
    run["gate"] = lr.gate(reader.model, torch.from_numpy(warm.ids[short]).cuda(), reader.eos)
    assert run["gate"]["ok"], run["gate"]
    # Confirm both ranking signals against the existing Stage R implementation.
    ref = reader.probe(warm.ids[short], None, "dense")
    pair = probe(reader, warm.ids[short], "dense")
    cos = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(pair, ref)]
    assert min(cos) > .98, cos
    run["cosine"] = cos
    for mode in ("dense", "v3"):
        evaluate(reader, warm, np.r_[0:warm.head + 32768, warm.tail:len(warm.ids)], mode)
    save(f"reader checks passed {cos}")
    for i, (item, cuts) in enumerate(batch):
        for mode, w in random.Random(item.name).sample(arms, len(arms)):
            rec = evaluate(reader, item, cuts[w], mode)
            rec["seconds"] = rows[i]["retrieved"][str(w)]["search_s"] + rec["select_s"] + rec["answer_s"]
            rows[i]["arms"][f"{mode}{w}"] = rec
        save(f"read {i+1} {item.name}")
    save("complete")


if __name__ == "__main__":
    main()
