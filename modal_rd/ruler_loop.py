"""Official RULER prompts (made by ruler_data.py) read by Bigger Bird + loop and by embedding search + loop
(BUDGET_RD.md stage I).

  bash modal_rd/launch_longmem.sh <tag> "--tokens 4194304 --start 0 --count 1" modal_rd.ruler_loop

The loop, as fixed in stage H: something ranks the text's pieces (at most 256 tokens each); the model re-reads the top
96 one by one ("does this help answer the question?"); the best 2K tokens are read to answer.
  c2k     Bigger Bird + loop: its question attention ranks the pieces
  ec2k    embedding + loop: bge-base ranks them
  uc2k    both rankings' top 96 checked together;   kc2k   keyword search (BM25) + loop
  c2k_s, ec2k_s   (the main pair at 4M) the two loops over pieces of at most 64 tokens, a quarter the size;   uc2k_s
  m2k, e2k, m2k_s, e2k_s   the two rankings without the check
  fixed   Bigger Bird's own answer after reading everything;   dense   full attention (128K only)
  z16k_2k the older 3-pass loop: fixed's attention -> 16K tokens -> their attention -> 2K, no check

Files in /vol/results/ruler/<tag>/: run_*.json, source_*.tar.gz, stdout_*.txt, gpu_*.txt, q/<tokens>_<task>_<i>.json (per
read: the answer, RULER's score, every time, memory, what was kept) and arrays/*.npz (both rankings' scores, per layer
for Bigger Bird; what each read kept).
"""
import argparse
import json
import sys
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from modal_rd import longmem_run as lr
from modal_rd import ruler_pieces as rp
from modal_rd import scale_1m as s1
from modal_rd.batch_forward import last_logits
from modal_rd.lean_prefill import zoom_select

DATA, OUT = Path("/vol/ruler"), Path("/vol/results/ruler")
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
NEW = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}             # RULER's tokens_to_generate
TOP, BUDGET, MID = 96, 2048, (8, 24)
CHECKED = {"c2k": "fixed", "ec2k": "embed", "uc2k": "union", "kc2k": "bm25", "c2k_s": "fixed_s", "ec2k_s": "embed_s",
           "uc2k_s": "union_s"}
RANKED = {"m2k": "fixed", "e2k": "embed", "m2k_s": "fixed_s", "e2k_s": "embed_s"}
READS = "fixed,c2k_s,ec2k_s,c2k,ec2k,uc2k_s,kc2k,m2k_s,e2k_s,z16k,z16k_2k"
MARK = "@@@@"
CHECK = ("Here is one part of a long text:\n" + MARK + "\n\nQuestion: {q}\nDoes this part contain information that helps "
         "answer the question? Reply with only Yes or No.")


class Embedder:
    """bge-base-en-v1.5 in FP16 with SDPA, batched by length: the same vectors as longmem_run's, about as fast as it goes."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(lr.EMBED[0], revision=lr.EMBED[1])
        self.model = AutoModel.from_pretrained(lr.EMBED[0], revision=lr.EMBED[1], attn_implementation="sdpa",
                                               dtype=torch.float16).cuda().eval()

    @torch.inference_mode()
    def vectors(self, texts, batch_tokens=65536):
        ids = self.tok(texts, truncation=True, max_length=512)["input_ids"]
        self.truncated = sum(len(x) == 512 for x in ids)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out, s = torch.empty(len(ids), self.model.config.hidden_size, device="cuda"), 0
        while s < len(order):
            e = s + 1                                       # sorted, so the batch pads to its last prompt
            while e < len(order) and len(ids[order[e]]) * (e - s + 1) <= batch_tokens:
                e += 1
            rows = [ids[i] for i in order[s:e]]
            x = np.zeros((len(rows), len(rows[-1])), dtype=np.int64)
            for j, r in enumerate(rows):
                x[j, :len(r)] = r
            x = torch.from_numpy(x).cuda()
            mask = torch.arange(x.shape[1], device="cuda")[None] < torch.tensor([len(r) for r in rows], device="cuda")[:, None]
            h = self.model(input_ids=x, attention_mask=mask.long()).last_hidden_state[:, 0]
            out[torch.tensor(order[s:e], device="cuda")] = F.normalize(h.float(), dim=-1)
            s = e
        return out

    def scores(self, texts, query):
        q = self.vectors(["Represent this sentence for searching relevant passages: " + query])[0]
        return (self.vectors(texts) @ q).cpu().numpy()


def on_pieces(ps, score, top=16):
    """[..., pieces]: `ruler_pieces.piece_scores` of score [..., n], on the GPU."""
    a = torch.from_numpy(ps[:, 0]).cuda()
    size = torch.from_numpy(ps[:, 1] - ps[:, 0]).cuda()
    width = int(size.max())
    off = torch.arange(width, device="cuda")[None]
    idx = (a[:, None] + off).clamp_max(score.shape[-1] - 1)
    v = score[..., idx].masked_fill(off >= size[:, None], -float("inf")).topk(min(top, width), -1).values
    ok = v.isfinite()
    return torch.where(ok, v, 0).sum(-1) / ok.sum(-1)


class Prompt:
    def __init__(self, model, tok, stem, tokens, eos, embedder, max_new=None):
        self.model, self.tok, self.eos, self.embedder = model, tok, eos, embedder
        self.meta = json.loads((DATA / str(tokens) / "ready" / f"{stem}.json").read_text())
        z = np.load(DATA / str(tokens) / "ready" / f"{stem}.npz")
        self.ids = z["ids"].astype(np.int64)
        self.task, self.q, self.refs = self.meta["task"], self.meta["question"], self.meta["outputs"]
        self.max_new = max_new or NEW[rp.family(self.task)]
        self.ps = {"": z["pieces"], "_s": z["small"]}
        self.texts = {"": self.meta.pop("texts"), "_s": self.meta.pop("small_texts")}
        self.rank, self.cost = {}, {}
        self.arrays = {"pieces": z["pieces"].astype(np.uint32), "small": z["small"].astype(np.uint32), "bm25": z["bm25"]}
        self.rank["bm25"] = np.argsort(-z["bm25"], kind="stable")
        self.cost["bm25"] = {"rank_s": self.meta["bm25_s"]}
        self.sel, self.score, self.passed, self.reads = {}, {}, {}, {}
        # pieces that hold each reference answer (for qa, which lists several wordings of one answer, any of them)
        refs = list(dict.fromkeys(r.lower() for r in self.refs))
        self.gold = {}
        for k, texts in self.texts.items():
            low = [t.lower() for t in texts]
            self.gold[k] = [{i for i, t in enumerate(low) if r in t} for r in refs]
            if rp.family(self.task) == "qa":
                self.gold[k] = [set().union(*self.gold[k])]

    # ---- ranking and checking pieces ----

    def ranked(self, name):
        if name not in self.rank:
            k = name[5:]                                    # "" or "_s"
            if name.startswith("union"):
                self.rank[name] = np.array(rp.merge(self.ranked("fixed" + k)[:TOP], self.ranked("embed" + k)[:TOP]))
                return self.rank[name]
            assert name.startswith("embed"), name           # fixed's rankings are made by its read
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            v = self.embedder.scores(self.texts[k], self.q)
            self.rank[name] = np.argsort(-v, kind="stable")
            self.cost[name] = {"rank_s": time.perf_counter() - t0, "truncated": self.embedder.truncated}
            self.arrays[name] = v.astype(np.float32)
        return self.rank[name]

    def check(self, name):
        """The ranking's top pieces, re-read one by one: the ones that help answer the question come first."""
        k = "_s" if name.endswith("_s") else ""
        top = self.ranked(name)[:2 * TOP if name.startswith("union") else TOP]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        from modal_rd.model_config import render_prompt
        text = CHECK.format(q=self.q.replace(MARK, " "))
        pre, post = (self.tok(x, add_special_tokens=False)["input_ids"] for x in render_prompt(self.tok, text).split(MARK))
        seqs = [pre + self.ids[a:b].tolist() + post for a, b in self.ps[k][top]]
        yn = [self.tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", " Yes", "No", " No")]
        rows = last_logits(self.model, seqs, yn).numpy()
        yes = np.logaddexp(rows[:, 0], rows[:, 1]) - np.logaddexp(rows[:, 2], rows[:, 3])
        out = top[np.argsort(-yes, kind="stable")]
        self.cost.setdefault(name, {}).update(
            check_s=time.perf_counter() - t0, check_prompts=len(seqs), check_tokens=sum(map(len, seqs)),
            checked=[[int(p), *map(int, self.ps[k][p]), round(float(y), 3)] for p, y in zip(top, yes)])
        self.passed[name] = out
        return out

    def found(self, pieces, k):
        """Share of the reference answers that some of these pieces hold."""
        have = set(int(x) for x in pieces)
        return sum(bool(g & have) for g in self.gold[k]) / len(self.gold[k])

    def first(self, pieces, k):
        """For each reference answer, the place (0 = best) of the first piece that holds it; -1 if none does."""
        pos = {int(p): i for i, p in enumerate(pieces)}
        return [min((pos[x] for x in g if x in pos), default=-1) for g in self.gold[k]]

    # ---- reads ----

    def select(self, name):
        m = self.meta
        if name == "z16k":
            return zoom_select(self.score["fixed"], 16384, block=32).numpy()
        if name == "z16k_2k":
            return self.sel["z16k"][zoom_select(self.score["z16k"], BUDGET, block=32).numpy()]
        ranker = CHECKED.get(name) or RANKED[name]
        k = "_s" if ranker.endswith("_s") else ""
        order = self.check(ranker) if name in CHECKED else self.ranked(ranker)[:2000]
        sel, taken = rp.pick(m["n"], m["head"], m["tail"], self.ps[k], order, BUDGET)
        self.kept = {"kept_pieces": len(taken), "found_top": self.found(self.ranked(ranker)[:TOP], k),
                     "found_kept": self.found(taken, k), "place_ranked": self.first(self.ranked(ranker), k),
                     "place_checked": self.first(order, k), "ranker": ranker}
        return sel

    def run(self, name):
        self.kept = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        whole = name in ("dense", "fixed")
        sel = np.arange(self.meta["n"]) if whole else self.select(name)
        select_s = time.perf_counter() - t0
        if not whole:
            self.sel[name] = sel
            self.arrays[f"sel_{name}"] = sel.astype(np.uint32)
        s1.set_arm(self.model, s1.ARMS["v3_evict" if name == "fixed" else "dense"])
        ids = torch.from_numpy(self.ids[sel]).cuda()
        log, _, zoom = lr.read(self.model, ids, name != "fixed", self.max_new, self.eos,
                               {} if name in ("fixed", "z16k") else None)
        if name == "fixed":
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            mid = zoom["scores"][MID[0]:MID[1]].sum(0)
            v = on_pieces(self.ps[""], mid)
            self.rank["fixed"] = torch.argsort(v, descending=True, stable=True).cpu().numpy()
            self.cost["fixed"] = {"rank_s": time.perf_counter() - t0}
            t0 = time.perf_counter()
            vs = on_pieces(self.ps["_s"], mid)
            self.rank["fixed_s"] = torch.argsort(vs, descending=True, stable=True).cpu().numpy()
            self.cost["fixed_s"] = {"rank_s": time.perf_counter() - t0}
            self.arrays["fixed"] = v.cpu().numpy()
            self.arrays["fixed_s"] = vs.cpu().numpy()
            self.arrays["fixed_layers"] = torch.stack([on_pieces(self.ps[""], x) for x in zoom["scores"]]).clamp_min(
                1e-12).log().half().cpu().numpy()
            self.score["fixed"] = zoom["scores"].sum(0).cpu()
        elif zoom is not None:
            self.score[name] = zoom["scores"].sum(0).cpu()
        del zoom
        text = self.tok.decode(log["ids"], skip_special_tokens=True).strip()
        log.update(select_s=select_s, response=text, score=rp.score(self.task, text, self.refs), **self.kept)
        self.reads[name] = log
        return log

    def times(self):
        """Seconds each method takes from the text to the answer, measured parts added up."""
        out, r, skim = {}, self.reads, self.reads["fixed"]["prefill_s"]
        rank = {"fixed": lambda: skim + self.cost["fixed"]["rank_s"], "embed": lambda: self.cost["embed"]["rank_s"],
                "fixed_s": lambda: skim + self.cost["fixed_s"]["rank_s"], "embed_s": lambda: self.cost["embed_s"]["rank_s"],
                "bm25": lambda: self.cost["bm25"]["rank_s"],
                "union": lambda: skim + self.cost["fixed"]["rank_s"] + self.cost["embed"]["rank_s"],
                "union_s": lambda: skim + self.cost["fixed_s"]["rank_s"] + self.cost["embed_s"]["rank_s"]}
        for x in r:
            t = r[x]["prefill_s"] + r[x]["gen_s"]
            if x in CHECKED or x in RANKED:
                who = CHECKED.get(x) or RANKED[x]
                t += rank[who]() + (self.cost[who]["check_s"] if x in CHECKED else 0)
            elif x.startswith("z16k"):
                t += skim + (r["z16k"]["prefill_s"] if x == "z16k_2k" else 0)
            out[x] = round(t, 3)
        return out

    def record(self):
        return {**self.meta, "max_new": self.max_new, "reads": self.reads, "cost": self.cost, "seconds_to_answer": self.times(),
                "n_pieces": {k or "256": len(v) for k, v in self.ps.items()},
                "gold_pieces": {k or "256": [sorted(g)[:50] for g in v] for k, v in self.gold.items()}}


def main():
    from modal_rd.eval_niah import eos_ids
    from modal_rd.model_config import model_metadata
    from modal_rd.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--tokens", type=int, default=4194304)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--reads", default=READS)
    p.add_argument("--max-minutes", type=float, default=90, help="start no new prompt after this long")
    a = p.parse_args()
    stamp, out, t_start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), OUT / a.tag, time.time()
    for d in ("q", "arrays"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    sampler = lr.sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": t_start, "arm_fixed": s1.ARMS["v3_evict"], "zoom_rows": s1.ZOOM_R, "top": TOP,
           "budget": BUDGET, "mid": MID, "check": CHECK, "checked": CHECKED, "ranked": RANKED, "embed": lr.EMBED,
           "timeline": [], "errors": [], **model_metadata(), **lr.environment(root)}

    def event(name):
        run["timeline"].append([name, time.time()])
        lr.write_json(out / f"run_{stamp}.json", run)
        lr.say(name)

    event("start")
    tok, model = load_tokenizer(), lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    run.update(eos=sorted(eos), kernel=s1.KERNEL)
    embedder = Embedder()
    slow = lr.Embedder()
    event("models loaded")
    names = a.reads.split(",")
    warm = Prompt(model, tok, "niah_multikey_1_0", 131072, eos, embedder, 8)      # untimed: kernel compiles
    for name in names:
        warm.run(name)
    texts = warm.texts[""][:64]
    cos = float((embedder.vectors(texts) * slow.vectors(texts)).sum(-1).min())
    cpu = rp.piece_scores(warm.ps[""], np.arange(warm.meta["n"], dtype=np.float32) % 977)
    gpu = on_pieces(warm.ps[""], torch.arange(warm.meta["n"], device="cuda").float() % 977).cpu().numpy()
    run["gate"] = {**lr.gate(model, torch.from_numpy(warm.ids[warm.sel["c2k"]]).cuda(), eos), "embed_cos_min": cos,
                   "piece_score_diff": float(np.abs(cpu - gpu).max())}
    del warm, slow
    event(f"warm, gate {run['gate']}")
    if not (run["gate"]["ok"] and cos > 0.998 and run["gate"]["piece_score_diff"] < 0.1):
        raise RuntimeError("a check failed")

    for i in range(a.start, a.start + a.count):
        for task in a.tasks.split(","):
            stem = f"{task}_{i}"
            path = out / "q" / f"{a.tokens}_{stem}.json"
            if path.exists():
                continue
            if time.time() - t_start > 60 * a.max_minutes:
                run["errors"].append([stem, "not started: out of time"])
                continue
            t0 = time.time()
            try:
                pr = Prompt(model, tok, stem, a.tokens, eos, embedder)
                load_s = time.time() - t0
                lr.say(f"{stem} n={pr.meta['n']} Q: {pr.q[:200]} | A: {pr.refs}")
                for name in names:
                    log = pr.run(name)
                    lr.say(f"  {name:8s} score={log['score']:.2f} read={log['n_read']} prefill={log['prefill_s']:.2f}s "
                           f"gen={log['gen_s']:.2f}s found top/kept={log.get('found_top')}/{log.get('found_kept')} "
                           f"place={log.get('place_ranked')}->{log.get('place_checked')} | {log['response'][:160]!r}")
                lr.write_json(path, {"started": t0, "load_s": load_s, "seconds": time.time() - t0, **pr.record()})
                np.savez(out / "arrays" / f"{a.tokens}_{stem}.npz", **pr.arrays)
                lr.say("  seconds to answer", pr.times(), {k: {x: y for x, y in v.items() if x != "checked"} for k, v in pr.cost.items()})
            except Exception:                               # noqa: BLE001 (log it, keep the other prompts)
                run["errors"].append([stem, traceback.format_exc()])
                lr.say("ERROR", stem, traceback.format_exc())
                s1.free_decoders()
            event(f"done {stem} {time.time() - t0:.1f}s")
    if sampler:
        sampler.terminate()
    event("finished" if not run["errors"] else f"finished with {len(run['errors'])} errors")


if __name__ == "__main__":
    main()
