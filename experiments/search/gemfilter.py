"""GemFilter (Shi et al., arXiv 2409.17422) on our prompts and model: the published baseline closest to cut + pick.

  bash experiments/search/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-start 48 --bl-count 16" experiments.search.gemfilter

As in the authors' code (SalesforceAIResearch/GemFilter, gem_filter_utils.py and my_generation.py, read 2026-12-29): full
attention runs layers 0-13 of the whole prompt (13 = their filter layer for Llama 3.1 8B, which our checkpoint is); each
token's score is the last query's inner product with its key, summed over heads, average-pooled over 5 tokens; the best
1,024 tokens, in order, are the new prompt, and the whole model reads it and answers greedily.
  gem1k       exactly that
  gem2k       2,048 tokens (cut + pick's budget)
  gem2k_f     2,048 tokens and always the instruction and the question, as every other method here has them
Files in /vol/results/gemfilter/<tag>/.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.search import longmem_run as lr
from experiments.prefill import scale_1m as s1
from bigger_bird.attention.lean_prefill import lean_prefill
from experiments.search.zoom_r1 import ZRunner, main

OUT = Path("/vol/results/gemfilter")
LAYER = lr.GEM_LAYER


def choose(score, k, always=()):
    """Sorted positions of the `k` best pooled scores, plus `always`."""
    pooled = F.avg_pool1d(score[None, None].float(), 5, stride=1, padding=2)[0, 0].clone()
    keep = torch.zeros(len(score), dtype=torch.bool, device=score.device)
    for a, b in always:
        keep[a:b] = True
        pooled[a:b] = -float("inf")
    keep[pooled.topk(min(k, int((~keep).sum()))).indices] = True
    return torch.nonzero(keep).flatten().cpu().numpy()


class GRunner(ZRunner):
    def run(self, it, dense=False):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "question": it.question, "n_facts": it.n_facts,
               "arms": {}, "diag": {}, "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        gold_pos = np.asarray(sorted(getattr(it, "gold_pos", ())), dtype=np.int64)
        s1.free_decoders()
        s1.set_arm(self.model, s1.ARMS["dense"])
        torch.cuda.reset_peak_memory_stats()
        zoom = {"r": 1, "extra": True}
        _, _, sec = lean_prefill(self.model, torch.from_numpy(it.ids).cuda()[None], chunk=lr.CHUNK, dense=True, zoom=zoom,
                                 upto=LAYER + 1)
        score = zoom["last"][LAYER].clone()
        del zoom
        out["diag"].update(filter_s=round(sec, 2), peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        frame = ((0, it.head), (it.tail, len(it.ids)))
        for name, k, always in (("gem1k", 1024, ()), ("gem2k", 2048, ()), ("gem2k_f", 2048, frame)):
            sel = choose(score, k, always)
            log, _ = self.read(it.ids[sel], it.max_new)
            log.update(score=it.score(log["response"]), seconds=round(sec + log["prefill_s"] + log["gen_s"], 3),
                       fact_tokens=round(float(np.isin(gold_pos, sel).mean()), 3) if len(gold_pos) else None)
            out["arms"][name] = log
            lr.say(f"  {name:8s} {log['score']:.2f} facts={log['fact_tokens']} read={log['n_read']} "
                   f"{log['seconds']:.2f}s | {log['response'][:90]!r}")
        return out


if __name__ == "__main__":
    main(GRunner, OUT, {"layer": LAYER})
