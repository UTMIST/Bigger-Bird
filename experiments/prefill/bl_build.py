"""Build BABILong prompts on the CPU into /vol/babilong_cache (attn_hop.Item.babilong reads them from there), so GPU jobs
do not wait a minute per 1M+ prompt.

  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module experiments.prefill.bl_build \
    --args "--tokens 1048576 --tasks qa1,qa2,qa3,qa4,qa5 --start 48 --count 8"
Before the real prompts, a 32K prompt is built twice (saved, then read back) and every field compared.
"""
import argparse
import time

import numpy as np

from bigger_bird.eval import ruler_pieces as rp
from experiments.search.attn_hop import Item


def main():
    from bigger_bird.eval.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--tasks", default="qa1,qa2,qa3,qa4,qa5")
    p.add_argument("--start", type=int, default=48)
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    tok = load_tokenizer()
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    x = Item.babilong(tok, table, "qa2", 0, 32768, save=True)
    y = Item.babilong(tok, table, "qa2", 0, 32768)
    same = (np.array_equal(x.ids, y.ids) and np.array_equal(x.ps, y.ps) and x.gold_pos == y.gold_pos and x.gold == y.gold
            and x.texts == y.texts and all(getattr(x, k) == getattr(y, k) for k in Item.SAVED if k != "need_frame")
            and tuple(x.need_frame) == tuple(y.need_frame) and np.array_equal(x.breaks, y.breaks))
    print("cache round trip", "ok" if same else "MISMATCH", flush=True)
    if not same:
        raise SystemExit(1)
    for i in range(a.start, a.start + a.count):
        for qa in a.tasks.split(","):
            if (Item.CACHE / str(a.tokens) / f"{qa}_{i}.json").exists():
                continue
            t0 = time.time()
            it = Item.babilong(tok, table, qa, i, a.tokens, save=True)
            print(f"{it.name} n={len(it.ids)} pieces={len(it.ps)} facts={it.n_facts} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
