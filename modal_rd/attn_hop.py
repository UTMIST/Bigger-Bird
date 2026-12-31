"""Stage K (BUDGET_RD.md): the attention-guided hop, against the other ways to search a second time.

  bash modal_rd/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-start 0 --bl-count 16" modal_rd.attn_hop

Round 1 is embedding + check (`ec2k_s`): bge-base ranks 64-token pieces by the question, the 8B checks the top 96
(Yes/No), the best 2K tokens are read and answered, with the 8B's question attention recorded (last 64 rows, layers 8-23).
A hop searches again with a new query, checks the new top 96 (pieces already read left out) with the same prompt (its
question field = the new query) and reads round 1's pieces plus up to 1K tokens of the new ones. Queries:
  ah       question + the 3 most-attended 32-token blocks of the read that are not mostly question words (main)
  rand     question + 3 random blocks of the read (is it the attention?)
  prf      question + the 3 best-checked pieces of round 1 (plain feedback, no attention)
  dragin   question + the 16 most-attended content tokens, in order (DRAGIN's query, Su et al. 2024)
  need     question + the 8B's own answer to NEED after reading round 1 (the text version of the loop)
`ah` hops twice (rounds 2 and 3, 3K and 4K tokens); the others once. Controls: `ec3k` / `ec4k` read more of round 1's
checked list with no hop; `dense` reads everything (128K only). The stop rule is chosen afterwards from the logged
answer confidences, so every arm is run for every prompt here. `sweep` logs, for other block sizes / counts, how many
fact pieces the new search finds (no reads).

Prompts: BABILong (babilong.py, any length) and stage I's RULER prompts (/vol/ruler/<tokens>/ready). Files in
/vol/results/attn_hop/<tag>/: run_*.json, stdout, gpu, source tar, q/<name>.json.
"""
import argparse
import json
import re
import sys
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from modal_rd import babilong as bl
from modal_rd import hop_pieces as hp
from modal_rd import longmem_run as lr
from modal_rd import ruler_pieces as rp
from modal_rd import scale_1m as s1
from modal_rd.batch_forward import last_logits
from modal_rd.model_config import render_prompt, tokenize_prompt
from modal_rd.ruler_loop import CHECK, MARK, NEW, Embedder

RULER, OUT = Path("/vol/ruler"), Path("/vol/results/attn_hop")
TOP, R1, HOP, MID = 96, 2048, 1024, (8, 24)
# k1 (dev) used the last 64 rows, layers 8-23, max over 32-token blocks: its blocks held a fact 28% of the time on
# BABILong. The single last position (the one that predicts the first answer token), mean over 16-token blocks: 78%.
BLOCK, K, DRAGIN_N, ROWS, AGG = 16, 3, 16, 1, "mean"
LAYERS = {"early": (0, 8), "mid": (8, 24), "late": (24, 32), "all": (0, 32)}
NEED = ("Do not answer yet. What information is still missing from the text above to answer the question? Reply with "
        "only a short search query.")
RULER_TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
               "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]


def clean(s):
    """RULER's text with the Llama-3 template tokens removed."""
    s = s.replace("<|begin_of_text|>", "").replace("<|eot_id|>", "")
    return re.sub(r"<\|start_header_id\|>\w+<\|end_header_id\|>\n\n", "", s)


class Item:
    """One prompt: token ids, where the context starts / ends, its 64-token pieces and their texts, the question, the
    gold pieces, how to score an answer and how to word the NEED prompt."""

    CACHE = Path("/vol/babilong_cache")
    SAVED = ("head", "tail", "question", "answer", "vocab", "max_new", "name", "kind", "task", "n_facts", "need_frame")

    @classmethod
    def babilong(cls, tok, table, qa, idx, tokens, save=False):
        """A BABILong prompt; read from CACHE when `bl_build` made it there (same fields as building it here)."""
        stem = cls.CACHE / str(tokens) / f"{qa}_{idx}"
        if not save and stem.with_suffix(".json").exists():
            meta = json.loads(stem.with_suffix(".json").read_text())
            z = np.load(stem.with_suffix(".npz"))
            it = cls()
            for k in cls.SAVED:
                setattr(it, k, meta[k])
            it.need_frame, it.texts = tuple(meta["need_frame"]), meta["texts"]
            it.ids, it.ps, it.gold_pos = z["ids"].astype(np.int64), z["ps"].astype(np.int64), z["gold_pos"].astype(np.int64).tolist()
            it.gold, it.breaks = hp.pieces_of(it.gold_pos, it.ps), table[it.ids]
            # caches made before 2026-12-29 took the question from the first "Question: " anywhere, which can be in the
            # filler book: read it again from the text after the context
            it.question = bl.question_after(tok.decode(it.ids[it.tail:].tolist()))
            it.need_frame = (it.need_frame[0], "\n</context>\n\nQuestion: " + it.question + "\n" + NEED)
            return it
        it = cls._babilong(tok, table, qa, idx, tokens)
        if save:
            stem.parent.mkdir(parents=True, exist_ok=True)
            np.savez(stem.with_suffix(".npz"), ids=it.ids.astype(np.int32), ps=it.ps.astype(np.int64),
                     gold_pos=np.asarray(it.gold_pos, dtype=np.int64))
            stem.with_suffix(".json").write_text(json.dumps({**{k: getattr(it, k) for k in cls.SAVED}, "texts": it.texts}))
        return it

    @classmethod
    def _babilong(cls, tok, table, qa, idx, tokens):
        row = bl.prepare_babilong(tok, f"babilong_{qa}", tokens, 1, start=idx)[0]
        it, text = cls(), row["text"]
        enc = tokenize_prompt(tok, text, truncation=False)
        it.ids = np.array(enc["input_ids"], dtype=np.int64)
        a = text.index("<context>\n") + len("<context>\n")
        b = text.index("\n</context>")
        it.head, it.tail = enc.char_to_token(a), enc.char_to_token(b)
        it.ps = rp.cut(table[it.ids], it.head, it.tail, 64)
        it.texts = tok.batch_decode([it.ids[x:y].tolist() for x, y in it.ps])
        it.question = bl.question_after(text[b:])
        it.gold_pos = bl.fact_positions(tok, text, row["facts"])
        it.gold = hp.pieces_of(it.gold_pos, it.ps)
        it.breaks = table[it.ids]
        it.answer, it.vocab, it.max_new = row["answer"], row["vocab"], 16
        it.name, it.kind, it.task = f"{tokens}_babilong_{qa}_{idx}", "babilong", f"babilong_{qa}"
        it.n_facts = len(row["facts"])
        it.need_frame = (bl.INSTRUCTIONS[qa] + "\n\n<context>\n", "\n</context>\n\nQuestion: " + it.question + "\n" + NEED)
        return it

    @classmethod
    def ruler(cls, tokens, stem):
        meta = json.loads((RULER / str(tokens) / "ready" / f"{stem}.json").read_text())
        z = np.load(RULER / str(tokens) / "ready" / f"{stem}.npz")
        it = cls()
        it.ids, it.ps, it.texts = z["ids"].astype(np.int64), z["small"].astype(np.int64), meta["small_texts"]
        it.head, it.tail, it.question, it.refs, it.task = meta["head"], meta["tail"], meta["question"], meta["outputs"], meta["task"]
        refs = list(dict.fromkeys(r.lower() for r in it.refs))
        low = [t.lower() for t in it.texts]
        per = [{i for i, t in enumerate(low) if r in t} for r in refs]
        it.gold = set().union(*per)
        it.max_new, it.name, it.kind, it.n_facts = NEW[rp.family(it.task)], f"{tokens}_{stem}", "ruler", len(refs)
        it.need_frame = (clean(meta["head_text"]), "\n\nQuestion: " + it.question + "\n" + NEED)
        return it

    def score(self, text):
        if self.kind == "babilong":
            return float(bl.score_vocab(text, self.answer, self.vocab))
        return rp.score(self.task, text, self.refs)


class Runner:
    def __init__(self, model, tok, eos, embedder):
        self.model, self.tok, self.eos, self.emb = model, tok, eos, embedder
        self.yn = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", " Yes", "No", " No")]

    def check(self, it, cand, q):
        """`cand` (piece indices) best first by the 8B's Yes-minus-No log-odds for CHECK with question field `q`."""
        pre, post = (self.tok(x, add_special_tokens=False)["input_ids"]
                     for x in render_prompt(self.tok, CHECK.format(q=q.replace(MARK, " "))).split(MARK))
        rows = last_logits(self.model, [pre + it.ids[a:b].tolist() + post for a, b in it.ps[cand]], self.yn).numpy()
        yes = np.logaddexp(rows[:, 0], rows[:, 1]) - np.logaddexp(rows[:, 2], rows[:, 3])
        o = np.argsort(-yes, kind="stable")
        return [int(x) for x in np.asarray(cand)[o]], [round(float(x), 3) for x in yes[o]]

    def read(self, ids, max_new, rows=0):
        """Dense read and greedy answer. rows > 0: also the question attention of the last `rows` positions, per layer
        ([layers, n] numpy, `query_mass`)."""
        s1.set_arm(self.model, s1.ARMS["dense"])
        log, _, zoom = lr.read(self.model, torch.from_numpy(ids).cuda(), True, max_new, self.eos,
                               {"r": rows} if rows else None)
        att = None if zoom is None else zoom["scores"].cpu().numpy()
        del zoom
        text = self.tok.decode(log["ids"], skip_special_tokens=True).strip()
        keep = {k: log[k] for k in ("n_read", "prefill_s", "gen_s", "new_tokens", "peak_gb", "logp", "margin", "entropy")}
        return {**keep, "response": text}, att

    def search(self, vec, q, exclude):
        """Embedding search with query `q`, pieces in `exclude` left out; returns (top TOP, seconds)."""
        t0 = time.perf_counter()
        qv = self.emb.vectors(["Represent this sentence for searching relevant passages: " + q])[0]
        s = (vec @ qv).cpu().numpy()
        if exclude:
            s[np.fromiter(exclude, dtype=np.int64)] = -np.inf
        top = np.argsort(-s, kind="stable")[:TOP]
        return [int(x) for x in top], time.perf_counter() - t0

    def run(self, it, dense, rng):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "n_pieces": len(it.ps), "question": it.question,
               "gold_pieces": sorted(it.gold)[:200], "n_gold": len(it.gold), "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, tok, arms, diag = len(it.ids), self.tok, out["arms"], out["diag"]

        def arm(name, sel, taken, cost, rows=0, **extra):
            log, att = self.read(it.ids[sel], it.max_new, rows)
            log.update(score=it.score(log["response"]), kept_pieces=len(taken), fact_recall=hp.recall(taken, it.gold),
                       seconds=round(cost + log["prefill_s"] + log["gen_s"], 3), **extra)
            arms[name] = log
            lr.say(f"  {name:9s} {log['score']:.2f} recall={log['fact_recall']} read={log['n_read']} "
                   f"{log['seconds']:.2f}s | {log['response'][:100]!r}")
            return att

        def frame(sel):
            """Read positions [lo, hi) of the context in a read of token positions `sel` (head and tail are whole)."""
            return it.head, len(sel) - (n - it.tail)

        def text_of(sel):
            return lambda s, e: tok.decode(it.ids[sel[s:e]])

        def block_query(sel, blocks):
            texts = [tok.decode(it.ids[sel[s:e]]) for s, e, _ in blocks]
            return it.question + "\n" + "\n".join(texts), texts

        def block_facts(sel, blocks):
            return [bool(hp.pieces_of(sel[s:e], it.ps) & it.gold) for s, e, _ in blocks]

        def hop(name, taken, query, cost, rows=0, **extra):
            new, s_s = self.search(vec, query, set(taken))
            t0 = time.perf_counter()
            order, _ = self.check(it, new, query)
            c_s = time.perf_counter() - t0
            sel2, taken2 = hp.extend(n, it.head, it.tail, it.ps, taken, order, HOP)
            added = taken2[len(taken):]
            att = arm(name, sel2, taken2, cost + s_s + c_s, rows, query=query[:2000],
                      new_top_recall=hp.recall(new, it.gold - set(taken)), added=len(added),
                      added_facts=len(set(added) & it.gold), **extra)
            return sel2, taken2, att

        def ah(prefix, sel1, taken1, att1, cost):
            """Two attention-guided hops from a round-1 read (positions sel1, pieces taken1, attention [layers, n])."""
            lo, hi = frame(sel1)
            a1 = att1[MID[0]:MID[1]].sum(0)
            t0 = time.perf_counter()
            b1 = hp.attended_blocks(a1, lo, hi, BLOCK, K, text_of(sel1), it.question, agg=AGG)
            q1, t1 = block_query(sel1, b1)
            pick_s = time.perf_counter() - t0
            used = set(int(sel1[p]) for s, e, _ in b1 for p in range(s, e))
            sel2, taken2, att2 = hop(prefix + "ah", taken1, q1, cost + pick_s, rows=ROWS, blocks=t1,
                                     block_has_fact=block_facts(sel1, b1))
            lo2, hi2 = frame(sel2)
            b2 = hp.attended_blocks(att2[MID[0]:MID[1]].sum(0), lo2, hi2, BLOCK, K, text_of(sel2), it.question,
                                    skip=lambda s, e: any(int(sel2[p]) in used for p in range(s, e)), agg=AGG)
            q2, t2 = block_query(sel2, b2)
            hop(prefix + "ah_r3", taken2, q2, arms[prefix + "ah"]["seconds"], blocks=t2, block_has_fact=block_facts(sel2, b2))

        # ---- round 1 by embedding search ----
        t0 = time.perf_counter()
        vec = self.emb.vectors(it.texts)
        index_s = time.perf_counter() - t0
        top1, q_s = self.search(vec, it.question, ())
        t0 = time.perf_counter()
        order1, yes1 = self.check(it, top1, it.question)
        base = index_s + q_s + time.perf_counter() - t0
        diag.update(index_s=index_s, top1_recall=hp.recall(top1, it.gold),
                    checked_gold_yes=[y for p, y in zip(order1, yes1) if p in it.gold][:20])
        sel1, taken1 = rp.pick(n, it.head, it.tail, it.ps, order1, R1)
        att1 = arm("ec2k", sel1, taken1, base, rows=ROWS)
        for name, budget in (("ec3k", R1 + HOP), ("ec4k", R1 + 2 * HOP)):
            sel, taken = rp.pick(n, it.head, it.tail, it.ps, order1, budget)
            arm(name, sel, taken, base)
        ah("", sel1, taken1, att1, base)
        lo, hi = frame(sel1)

        br = hp.random_blocks(lo, hi, BLOCK, K, rng)
        qr, tr = block_query(sel1, br)
        hop("rand", taken1, qr, base, blocks=tr, block_has_fact=block_facts(sel1, br))
        best = [p for p in order1 if p in set(taken1)][:K]
        hop("prf", taken1, it.question + "\n" + "\n".join(it.texts[p] for p in best), base)
        a1 = att1[MID[0]:MID[1]].sum(0)
        tk = hp.top_tokens(a1, lo, hi, DRAGIN_N, lambda i: tok.decode([int(it.ids[sel1[i]])]), it.question)
        words = tok.decode(it.ids[sel1[tk]]) if tk else ""
        hop("dragin", taken1, it.question + "\n" + words, base, words=words)
        ctx = tok.decode(it.ids[sel1[lo:hi]])
        need_ids = np.array(tokenize_prompt(tok, render_prompt(tok, it.need_frame[0] + ctx + it.need_frame[1]),
                                            truncation=False)["input_ids"], dtype=np.int64)
        nlog, _ = self.read(need_ids, 32)
        hop("need", taken1, it.question + "\n" + nlog["response"], base + nlog["prefill_s"] + nlog["gen_s"],
            need=nlog["response"])

        # ---- which attention points at facts? (retrieval only: no check, no read) ----
        _, q64 = self.read(it.ids[sel1], 1, rows=64)        # the last 64 rows (k1's signal), for comparison
        last = att1
        gold_left = it.gold - set(taken1)
        sw = {}
        for rname, att in (("q64", q64), ("last", last)):
            for lname, (l0, l1) in LAYERS.items():
                a = att[l0:l1].sum(0)
                for agg in ("max", "mean"):
                    for size in (16, 32):
                        b = hp.attended_blocks(a, lo, hi, size, K, text_of(sel1), it.question, agg=agg)
                        new, _ = self.search(vec, block_query(sel1, b)[0], set(taken1))
                        sw[f"{rname}_{lname}_{agg}_{size}"] = [float(np.mean(block_facts(sel1, b))) if b else None,
                                                               hp.recall(new, gold_left)]
        for m in (8, 16, 32):
            t = hp.top_tokens(a1, lo, hi, m, lambda i: tok.decode([int(it.ids[sel1[i]])]), it.question)
            new, _ = self.search(vec, it.question + "\n" + (tok.decode(it.ids[sel1[t]]) if t else ""), set(taken1))
            sw[f"dragin_{m}"] = [None, hp.recall(new, gold_left)]
        # attention mass on facts inside the round-1 read: mean token score of fact tokens / of other context tokens
        ctx_pos = sel1[lo:hi]
        is_fact = np.isin(ctx_pos, np.asarray(sorted(getattr(it, "gold_pos", ())), dtype=np.int64))
        if is_fact.any() and (~is_fact).any():
            for rname, att in (("q64", q64), ("last", last)):
                for lname, (l0, l1) in LAYERS.items():
                    a = att[l0:l1].sum(0)[lo:hi]
                    sw[f"lift_{rname}_{lname}"] = float(a[is_fact].mean() / max(a[~is_fact].mean(), 1e-12))
        diag["sweep"] = sw

        # ---- round 1 piece size (BABILong): embedding recall of the facts ----
        if hasattr(it, "gold_pos"):
            ps_sw = {}
            for size in (16, 32):
                ps = rp.cut(it.breaks, it.head, it.tail, size)
                gold = hp.pieces_of(it.gold_pos, ps)
                v = self.emb.vectors(tok.batch_decode([it.ids[x:y].tolist() for x, y in ps]))
                qv = self.emb.vectors(["Represent this sentence for searching relevant passages: " + it.question])[0]
                order = np.argsort(-(v @ qv).cpu().numpy(), kind="stable")
                fit = R1 // size
                ps_sw[size] = [hp.recall(order[:TOP], gold), hp.recall(order[:fit], gold), len(ps)]
            ps_sw[64] = [hp.recall(top1, it.gold), hp.recall(top1[:R1 // 64], it.gold), len(it.ps)]
            diag["piece_size"] = ps_sw

        # ---- round 1 by the 8B's own attention over the whole text (128K): dense skim, check, read ----
        if dense:
            log, att = self.read(it.ids, it.max_new, rows=64)
            log.update(score=it.score(log["response"]), fact_recall=1.0, seconds=round(log["prefill_s"] + log["gen_s"], 3))
            arms["dense"] = log
            lr.say(f"  dense     {log['score']:.2f} read={log['n_read']} {log['seconds']:.2f}s | {log['response'][:100]!r}")
            t0 = time.perf_counter()
            pscore = rp.piece_scores(it.ps, att[MID[0]:MID[1]].sum(0), 16)
            del att
            topd = [int(x) for x in np.argsort(-pscore, kind="stable")[:TOP]]
            orderd, _ = self.check(it, topd, it.question)
            based = log["prefill_s"] + time.perf_counter() - t0
            diag["dense_top_recall"] = hp.recall(topd, it.gold)
            seld, takend = rp.pick(n, it.head, it.tail, it.ps, orderd, R1)
            attd = arm("dc2k", seld, takend, based, rows=ROWS)
            for name, budget in (("dc3k", R1 + HOP), ("dc4k", R1 + 2 * HOP)):
                sel, taken = rp.pick(n, it.head, it.tail, it.ps, orderd, budget)
                arm(name, sel, taken, based)
            ah("d", seld, takend, attd, based)
        return out


def main():
    from modal_rd.eval_niah import eos_ids
    from modal_rd.model_config import model_metadata
    from modal_rd.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--bl-tasks", default="")
    p.add_argument("--bl-tokens", type=int, default=131072)
    p.add_argument("--bl-start", type=int, default=0)
    p.add_argument("--bl-count", type=int, default=0)
    p.add_argument("--ruler-tokens", type=int, default=4194304)
    p.add_argument("--ruler-start", type=int, default=0)
    p.add_argument("--ruler-count", type=int, default=0, help="prompts per RULER task (cwe: 1)")
    p.add_argument("--no-dense", action="store_true")
    p.add_argument("--max-minutes", type=float, default=100)
    a = p.parse_args()
    stamp, out, t_start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), OUT / a.tag, time.time()
    (out / "q").mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    sampler = lr.sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": t_start, "top": TOP, "r1": R1, "hop": HOP, "mid": MID, "block": BLOCK, "k": K,
           "dragin_n": DRAGIN_N, "rows": ROWS, "agg": AGG, "layers": LAYERS, "check": CHECK, "need": NEED, "embed": lr.EMBED, "timeline": [],
           "errors": [], **model_metadata(), **lr.environment(root)}

    def event(name):
        run["timeline"].append([name, time.time()])
        lr.write_json(out / f"run_{stamp}.json", run)
        lr.say(name)

    event("start")
    tok, model = load_tokenizer(), lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    runner = Runner(model, tok, eos, Embedder())
    run.update(eos=sorted(eos), kernel=s1.KERNEL)
    event("models loaded")

    jobs = [("babilong", qa, i) for i in range(a.bl_start, a.bl_start + a.bl_count) for qa in a.bl_tasks.split(",") if qa]
    jobs += [("ruler", t, i) for i in range(a.ruler_start, a.ruler_start + a.ruler_count) for t in RULER_TASKS
             if t != "cwe" or i == a.ruler_start]

    def make(kind, task, i):
        if kind == "babilong":
            return Item.babilong(tok, table, task, i, a.bl_tokens)
        return Item.ruler(a.ruler_tokens, f"{task}_{i}")

    warm = make(*jobs[0])                                   # untimed: kernels compile; then the decoder gate
    runner.run(warm, False, np.random.default_rng(0))
    sel, _ = rp.pick(len(warm.ids), warm.head, warm.tail, warm.ps, list(range(len(warm.ps))), R1)
    run["gate"] = lr.gate(model, torch.from_numpy(warm.ids[sel]).cuda(), eos)
    event(f"warm, gate {run['gate']}")
    if not run["gate"]["ok"]:
        raise RuntimeError("decoder gate failed")
    del warm

    for kind, task, i in jobs:
        t0 = time.time()
        try:
            it = make(kind, task, i)
            path = out / "q" / f"{it.name}.json"
            if path.exists():
                continue
            if time.time() - t_start > 60 * a.max_minutes:
                run["errors"].append([it.name, "not started: out of time"])
                continue
            lr.say(f"{it.name} n={len(it.ids)} pieces={len(it.ps)} gold={len(it.gold)} Q: {it.question[:160]} | "
                   f"A: {getattr(it, 'answer', None) or it.refs}")
            rec = runner.run(it, kind == "babilong" and not a.no_dense and len(it.ids) <= 140000,
                             np.random.default_rng(1000 + i))
            rec.update(started=t0, seconds=time.time() - t0)
            lr.write_json(path, rec)
        except Exception:                                   # noqa: BLE001 (log it, keep the other prompts)
            run["errors"].append([f"{kind} {task} {i}", traceback.format_exc()])
            lr.say("ERROR", kind, task, i, traceback.format_exc())
            s1.free_decoders()
        event(f"done {kind} {task} {i} {time.time() - t0:.1f}s")
    if sampler:
        sampler.terminate()
    event("finished" if not run["errors"] else f"finished with {len(run['errors'])} errors")


if __name__ == "__main__":
    main()
