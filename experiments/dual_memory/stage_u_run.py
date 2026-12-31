"""Paired 4M Stage U pilot. Only use the earlier seed for smoke tests."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time

import numpy as np

from experiments.dual_memory import dual_memory as dm
from bigger_bird.eval import ruler_pieces as rp
from experiments.atlas.atlas_blocks import attention_scores, selfcheck
from bigger_bird.runtime.model_config import NEMOTRON4M_ID, REVISIONS, model_metadata

CHUNK, SAMPLES, TOKENS = 200, 8, 4_194_304
COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
DATA = Path("/vol/ruler")
OUT = Path("/vol/results/stage_u")
SOURCES = (
    "experiments/dual_memory/dual_memory.py", "experiments/dual_memory/stage_u_run.py", "bigger_bird/eval/ruler_data.py",
    "bigger_bird/eval/ruler_pieces.py", "experiments/search/hybrid.py", "experiments/search/keyword.py", "experiments/search/attn_hop.py",
    "experiments/search/ruler_loop.py", "experiments/search/longmem_run.py", "bigger_bird/attention/lean_prefill.py",
    "experiments/atlas/atlas_blocks.py", "experiments/atlas/atlas_t.py", "bigger_bird/kernels/article_flash.py",
)


def arm_order(task, idx):
    return random.Random(f"stage-u:{task}:{idx}").sample(["r", "full", "shared"], 3)


def load(folder, task, idx, table, validation):
    stem = f"{task}_{idx}"
    meta = json.loads((folder / "ready" / f"{stem}.json").read_text())
    with np.load(folder / "ready" / f"{stem}.npz") as data:
        ids, pieces = data["ids"].astype(np.int64), data["small"].astype(np.int64)
    assert meta["ruler"] == COMMIT and meta["task"] == task and meta["idx"] == idx
    assert meta["n"] == len(ids) <= meta["tokens"] and meta["outputs"]
    assert 0 < meta["head"] == pieces[0, 0] < pieces[-1, 1] == meta["tail"] < len(ids)
    assert len(pieces) == len(meta["small_texts"]) and np.all(pieces[:-1, 1] == pieces[1:, 0])
    if validation:
        assert (meta["chunk_idx"], meta["chunk_size"], meta["seed"]) == (CHUNK, SAMPLES, 42 + CHUNK)
        assert meta["tokens"] == TOKENS and meta["source_index"] == CHUNK * SAMPLES + idx
        manifest = json.loads((folder / f"{task}.manifest.json").read_text())
        assert len(manifest) == SAMPLES and manifest[idx]["sha256"] == meta["sha256"]
    item = dm.Prompt(ids, meta["head"], meta["tail"], meta["question"], table[ids], pieces, meta["small_texts"])
    record = {k: meta[k] for k in ("idx", "task", "n", "sha256", "question", "outputs", "official_length")}
    record["frame"] = item.head + len(ids) - item.tail
    return item, record


def setup():
    import torch
    from experiments.search import longmem_run as lr
    from experiments.search.ezoom import QUERY
    from bigger_bird.eval.eval_niah import eos_ids
    from experiments.search.hybrid import HyRunner
    from bigger_bird.eval.niah import load_tokenizer
    from experiments.search.ruler_loop import Embedder
    from experiments.search.zoom_r1 import MIDL

    class Reader(HyRunner):
        def embedding_order(self, item):
            vec = self.emb.vectors(item.texts)
            query = self.emb.vectors([QUERY + item.question])[0]
            return torch.argsort(vec @ query, descending=True, stable=True)[:dm.LIMIT].cpu().numpy()

        def probe(self, ids, bounds, mode):
            a = attention_scores(self.model, ids, bounds, mode, layers=MIDL[1], dual_rows=dm.ROWS)
            pair = a[slice(*MIDL)].sum(0)
            if not np.isfinite(pair).all():
                raise ValueError("non-finite selection signal")
            return pair

    tok, model = load_tokenizer(), lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(x) for x in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    reader = Reader(model, tok, eos, Embedder())
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    return reader, table


def preflight(reader, table):
    """Check the new two-signal pass against both Stage R reads and a masked oracle."""
    import torch
    from experiments.search import longmem_run as lr
    from experiments.search.zoom_r1 import MIDL

    item, _ = load(DATA / "131072", "niah_single_1", 0, table, False)
    sel = np.r_[0:item.head + 1536, item.tail:len(item.ids)]
    sel, bounds = dm.pack(sel, item.head, len(item.ids) - item.tail, item.head)
    ids = item.ids[sel]
    gate = lr.gate(reader.model, torch.from_numpy(ids).cuda(), reader.eos)
    assert gate["ok"], gate
    checks = dict(decoder=gate, mask_errors=selfcheck())
    reference = np.stack([reader.read(ids, 1, rows=r)[1][slice(*MIDL)].sum(0) for r in (1, dm.ROWS)])
    for mode in ("dense", "full", "sparse"):
        pair = reader.probe(ids, bounds, mode)
        ref = reader.probe(ids, bounds, "oracle") if mode == "sparse" else reference
        cosine = [float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(pair, ref)]
        assert min(cosine) > 0.98, (mode, cosine)
        checks[mode] = cosine
    return checks


def save(out, run, started):
    run["seconds"] = time.perf_counter() - started
    tmp = out / "partial.gz"
    with gzip.open(tmp, "wt", compresslevel=1) as f:
        json.dump(run, f, ensure_ascii=False, allow_nan=False)
    tmp.replace(out / "results.json.gz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--hard-seconds", type=int, required=True)
    args = p.parse_args()
    if not (0 <= args.start < args.start + args.count <= SAMPLES and 0 < args.hard_seconds <= 1500):
        p.error("invalid sample range or time limit")
    if args.smoke and (args.start, args.count) != (0, 1):
        p.error("smoke uses only the old 128K index 0")
    started = time.perf_counter()
    timer = threading.Timer(args.hard_seconds, os._exit, args=(3,))
    timer.daemon = True
    timer.start()
    import torch
    from experiments.search import longmem_run as lr
    from experiments.search.attn_hop import RULER_TASKS
    from experiments.search.ruler_loop import NEW

    torch.set_grad_enabled(False)
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=False)
    folder = DATA / "131072" if args.smoke else DATA / str(TOKENS) / f"chunk_{CHUNK}x{SAMPLES}"
    if not args.smoke:
        for task in RULER_TASKS:
            assert (folder / f"{task}.manifest.json").is_file(), f"missing {task}"
    model = model_metadata()
    assert model["model_id"] == NEMOTRON4M_ID and model["resolved_revision"] == REVISIONS[NEMOTRON4M_ID]
    assert model["prompt_format"] == "chat"
    root = Path(__file__).resolve().parents[2]
    run = dict(args=vars(args), model=model, embedding=lr.EMBED, gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, ruler=COMMIT, data=str(folder), tasks=RULER_TASKS, caps=NEW,
               seed=42 if args.smoke else 42 + CHUNK, rows=[],
               source={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCES})
    reader, table = setup()
    run["check"] = preflight(reader, table)
    print("preflight", run["check"], flush=True)
    save(out, run, started)
    for idx in range(args.start, args.start + args.count):
        for task in RULER_TASKS:
            item, record = load(folder, task, idx, table, not args.smoke)
            cap = NEW[rp.family(task)]
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = dm.evaluate(reader, item, cap, arm_order(task, idx))
            torch.cuda.synchronize()
            record.update(result, wall_s=time.perf_counter() - t)
            for arm in record["arms"].values():
                arm["score"] = rp.score(task, arm["response"], record["outputs"])
            run["rows"].append(record)
            save(out, run, started)
            print(len(run["rows"]), task, idx, round(run["seconds"], 1), flush=True)
            del item


if __name__ == "__main__":
    main()
