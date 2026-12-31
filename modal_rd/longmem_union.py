"""LongMemEval, H.3: Bigger Bird's skim and embedding search both pick pieces, then the check keeps the best.

Same questions as a finished run (--src), whose saved skims and embedding rankings are reused, so no skim is paid for
again. Every check is recomputed here, so its time is real.
  uc2k      (main) the union of both top 96s, each piece checked, best 2K tokens read to answer
  uc2k_48   the union of both top 48s: no more checking than one method alone
  u2k       no check: the two rankings fused (reciprocal rank), best 2K tokens
  c2k, ec2k the earlier methods again, to confirm that the saved rankings give the saved answers
"""
import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

from modal_rd import longmem_run as lr
from modal_rd import longmemeval as lme
from modal_rd.batch_forward import last_logits

READS = {"uc2k": ("union", True), "uc2k_48": ("union48", True), "c2k": ("fixed", True), "ec2k": ("embed", True),
         "u2k": ("rrf", False)}


def merge(a, b):
    """Both rankings taken in turn, without repeats."""
    return list(dict.fromkeys(x for pair in zip(a, b) for x in pair))


def rrf(a, b, k=60):
    s = {}
    for o in (a, b):
        for i, x in enumerate(o):
            s[x] = s.get(x, 0) + 1 / (k + 1 + i)
    return sorted(s, key=s.get, reverse=True)


class Union(lr.Prompt):
    def use(self, old):
        self.old = old
        top = {r: [tuple(x[:3]) for x in old["check"][r]["top"]] for r in ("fixed", "embed")}
        assert set(top["fixed"] + top["embed"]) <= set(map(tuple, self.pieces)), "pieces changed"
        self.tops = {**top, "union": merge(top["fixed"], top["embed"]), "rrf": rrf(top["fixed"], top["embed"]),
                     "union48": merge(top["fixed"][:48], top["embed"][:48])}

    def select(self, name):
        ranker, check = READS[name]
        ps = self.tops[ranker]
        return lme.sel_pieces(self.item, self.vet(ranker, ps) if check else ps, 2048)

    def vet(self, ranker, ps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        seqs = lme.check_prompts(self.tok, self.item, ps)
        rows = last_logits(self.model, seqs, self.yes_no()).tolist()
        yes = {x: float(np.logaddexp(*v[0:2]) - np.logaddexp(*v[2:4])) for x, v in zip(ps, rows)}
        out = sorted(ps, key=yes.get, reverse=True)
        self.check_log[ranker] = {"check_s": time.perf_counter() - t0, "check_prompts": len(ps),
                                  "check_tokens": sum(map(len, seqs)), "top": [[*x, round(yes[x], 4)] for x in out]}
        return out


def main():
    from modal_rd.eval_niah import eos_ids
    from modal_rd.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--src", default="lme_h2_90")
    p.add_argument("--limit", type=int, default=1000)
    a = p.parse_args()
    stamp, out = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), lr.OUT / a.tag
    (out / "q").mkdir(parents=True, exist_ok=True)
    (out / "arrays").mkdir(exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    sampler = lr.sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": time.time(), "reads": READS, "errors": [], **lr.environment(root)}
    lr.say("start")
    tok, entries = load_tokenizer(), {e["question_id"]: e for e in lme.load("s")}
    files = sorted((lr.OUT / a.src / "q").glob("*.json"))[:a.limit]
    model = lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    lr.say("model loaded", len(files), "questions")
    warm = True
    for f in files:
        old = json.loads(f.read_text())
        try:
            t0 = time.time()
            item = lme.make_item(tok, entries[old["qid"]], old["style"])
            assert lme.describe(item)["sha256"] == old["sha256"], "prompt changed"
            if warm:
                pr = Union(model, tok, item, 8, eos, [])
                pr.use(old)
                for name in READS:
                    pr.run(name)
                run["gate"] = lr.gate(model, torch.from_numpy(item["ids"][pr.sel["uc2k"]]).cuda(), eos)
                lr.say("gate", run["gate"])
                warm = False
            pr = Union(model, tok, item, lme.STYLES[old["style"]][1], eos, [])
            pr.use(old)
            for name in READS:
                pr.run(name)
            same = {n: pr.reads[n]["response"] == old["reads"][n]["response"] for n in ("c2k", "ec2k")}
            lr.write_json(out / "q" / f.name, {"idx": old["idx"], "seconds": time.time() - t0, "same": same,
                                               "src": a.src, **pr.record()})
            np.savez(out / "arrays" / f"{f.stem}.npz", **pr.arrays)
            lr.say(old["idx"], same, {n: (x["auto"], x["coverage"].get("evidence_recall")) for n, x in pr.reads.items()},
                   "| A:", old["answer"], "|", pr.reads["uc2k"]["response"][-80:])
        except Exception as e:                             # noqa: BLE001
            import traceback
            run["errors"].append([f.stem, traceback.format_exc()])
            lr.say("ERROR", f.stem, traceback.format_exc())
            if warm:
                raise
    if sampler:
        sampler.terminate()
    run["finished"] = time.time()
    lr.write_json(out / f"run_{stamp}.json", run)
    lr.say("finished", len(run["errors"]), "errors", round((time.time() - run["started"]) / 60, 1), "min")


if __name__ == "__main__":
    main()
