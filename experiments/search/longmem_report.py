"""Grade and report a LongMemEval run (experiments.search.longmem_run, BUDGET_RD.md stage H). <dir> holds q/*.json.

  python -m experiments.search.longmem_report sheet <dir> [--reads ...]   grading.txt: each question, its answer, and the distinct
                                                    responses in random order under random ids (no method names), and
                                                    grading_key.json: which read and style gave each id
  python -m experiments.search.longmem_report report <dir>    accuracy from <dir>/grades.json {id: 0 or 1}, else the automatic
                                                    marks, with tokens read, evidence kept and times
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from experiments.prefill.budget_factorial import sign_p

# A read and the reads whose question attention chose its text, first to last (their prefills are part of its cost).
CHAIN = {"z16k": ["fixed"], "z16k_2k": ["fixed", "z16k"], "z16k_2k_512": ["fixed", "z16k", "z16k_2k"],
         "z16k_2k_512_128": ["fixed", "z16k", "z16k_2k", "z16k_2k_512"], "z16k_x2": ["fixed"], "z16k_x4": ["fixed"],
         "z16k_h": ["fixed"], "z16k_2k_h": ["fixed", "z16k"], "d16k": ["dense"], "d16k_2k": ["dense", "d16k"],
         "b16k_2k": ["b16k"], "gem1k": ["dense"], "z16k_4k_h": ["fixed", "z16k"], "z16k_8k_h": ["fixed", "z16k"],
         "c1k": ["fixed"], "c2k": ["fixed"], "c4k": ["fixed"], "m2k": ["fixed"], "dc2k": ["dense"]}
NAMES = {"dense": "full attention", "fixed": "Bigger Bird (pass 1)", "z16k": "loop, 2 passes (16K)",
         "z16k_2k": "loop, 3 passes (2K), main", "z16k_2k_512": "loop, 4 passes (512)",
         "z16k_2k_512_128": "loop, 5 passes (128)", "z16k_h": "2 passes + date lines",
         "z16k_2k_h": "3 passes + date lines", "z16k_x2": "16K read twice", "z16k_x4": "16K read four times",
         "d16k": "full attention + loop, 2 passes", "d16k_2k": "full attention + loop, 3 passes",
         "b16k": "block keyword search 16K", "b16k_2k": "block keyword search + re-read 2K",
         "b2k": "block keyword search 2K", "r2k": "keyword search 2K", "r16k": "keyword search 16K",
         "c2k": "skim, check, answer (2K), main of H.2", "c1k": "skim, check, answer (1K)",
         "c4k": "skim, check, answer (4K)", "m2k": "skim, answer (2K), no check", "dc2k": "full attention, check, answer (2K)",
         "kc2k": "keyword search, check, answer (2K)", "ec2k": "embedding search, check, answer (2K)",
         "e2k": "embedding search (2K)", "z16k_4k_h": "3 passes, 4K + date lines", "z16k_8k_h": "3 passes, 8K + date lines",
         "gem1k": "GemFilter", "oracle_turn": "only the right messages", "oracle_sess": "only the right chats",
         "none": "no chat history"}


def rows(d):
    return [json.loads(p.read_text()) for p in sorted((Path(d) / "q").glob("*.json"))]


def responses(data, reads=None):
    """{question id: {response text: [(style, read)]}}."""
    out = defaultdict(lambda: defaultdict(list))
    for r in data:
        for name, x in r["reads"].items():
            if "response" in x and (not reads or name in reads):
                out[r["qid"]][x["response"]].append((r["style"], name))
    return out


def sheet(d, reads, seed=7):
    data, rng, key, text = rows(d), random.Random(seed), {}, []
    info = {r["qid"]: r for r in data}
    for qid, resp in responses(data, reads).items():
        q = info[qid]
        text.append(f"\n{'=' * 100}\n[{q['type']}{', unanswerable' if q['abs'] else ''}] asked {q['question_date']}\n"
                    f"QUESTION: {q['question']}\nCORRECT:  {q['answer']}")
        items = list(resp.items())
        rng.shuffle(items)
        for t, who in items:
            gid = f"{rng.getrandbits(32):08x}"
            key[gid] = {"qid": qid, "who": who, "response": t}
            text.append(f"--- {gid}\n{t or '(empty)'}")
    (Path(d) / "grading.txt").write_text("\n".join(text) + "\n")
    (Path(d) / "grading_key.json").write_text(json.dumps(key))
    print(len(key), "responses to grade ->", Path(d) / "grading.txt")


def seconds(reads, name):
    """(prefill seconds of the whole chain, answer seconds): the cost of answering with this read. Recording the
    question attention is charged to the passes that choose the next text, not to a read that only answers; GemFilter
    needs the first 14 of 32 dense layers. Capturing the decoder's CUDA graph (once per prompt length) is left out."""
    x = reads[name]
    pre = x["prefill_s"] - x["record_s"] + (x["select_s"] if name not in ("dense", "fixed") else 0)
    for p in CHAIN.get(name, []):
        y = reads[p]
        pre += (y["prefill_s"] * (14 / 32 if name == "gem1k" else 1)) + (y["select_s"] if p not in ("dense", "fixed") else 0)
    return pre, x["gen_s"]


def report(d):
    data = rows(d)
    gpath = Path(d) / "grades.json"
    mark, unmarked = {}, set()
    if gpath.exists():
        grades, key = json.loads(gpath.read_text()), json.loads((Path(d) / "grading_key.json").read_text())
        for gid, k in key.items():
            for style, name in k["who"]:
                (mark.__setitem__((k["qid"], style, name), bool(grades[gid])) if gid in grades
                 else unmarked.add((style, name)))
    out = {}
    for style in sorted({r["style"] for r in data}):
        mine = [r for r in data if r["style"] == style]
        names = [x for x in NAMES if any("response" in r["reads"].get(x, {}) for r in mine)]
        print(f"\n## {style}: {len(mine)} questions, prompts of {min(r['n'] for r in mine):,} to {max(r['n'] for r in mine):,} "
              f"tokens, {'graded blind' if mark else 'automatic marks'}\n")
        print("| method | right | vs full attention | tokens read | right messages kept | evidence dates kept | prefill s "
              "| answer s | answer tokens | peak GB |\n|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        got = {x: {r["qid"]: mark.get((r["qid"], style, x), r["reads"][x]["auto"] if not mark else None)
                   for r in mine if "response" in r["reads"].get(x, {})} for x in names}
        for x in names:
            rs = [r["reads"][x] | {"all": r["reads"]} for r in mine if "response" in r["reads"].get(x, {})]
            ok = [v for v in got[x].values() if v is not None]
            pairs = [(v, got["dense"].get(q)) for q, v in got[x].items() if v is not None and got.get("dense", {}).get(q) is not None]
            w, l = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
            cov = [c["coverage"]["evidence_recall"] for c in rs if "evidence_recall" in c["coverage"]]
            dates = [c["coverage"]["evidence_date_lines"] / c["coverage"]["evidence_sessions"] for c in rs if c["coverage"]["evidence_sessions"]]
            pre, gen = zip(*(seconds(c["all"], x) for c in rs))
            vs = "" if x == "dense" else f"+{w} / -{l}, p = {sign_p(w, l):.2g}"
            print(f"| {NAMES[x]} | {sum(ok)}/{len(ok)} | {vs} | {mean(c['n_read'] for c in rs):,.0f} "
                  f"| {mean(cov) if cov else float('nan'):.0%} | {mean(dates):.0%} | {median(pre):.2f} | {median(gen):.2f} "
                  f"| {mean(c['new_tokens'] for c in rs):.0f} | {max(c['peak_gb'] for c in rs):.0f} |")
            out[f"{style}/{x}"] = got[x]
        types = sorted({r["type"] for r in mine})
        print("\n| method | " + " | ".join(types) + " |\n|---|" + "---:|" * len(types))
        for x in names:
            cells = []
            for t in types:
                v = [got[x].get(r["qid"]) for r in mine if r["type"] == t]
                v = [y for y in v if y is not None]
                cells.append(f"{sum(v)}/{len(v)}")
            print(f"| {NAMES[x]} | " + " | ".join(cells) + " |")
        ms = {x: [r["reads"][x]["decode_ms"] for r in mine if "decode_ms" in r["reads"].get(x, {})] for x in names}
        print("\nsteady decode ms per token:", {x: round(median(v), 2) for x, v in ms.items() if v})
        print("seconds per question, all reads:", round(mean(r["seconds"] for r in mine), 1))
    if unmarked:
        print("\nnot graded:", sorted(unmarked))
    (Path(d) / "marks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["sheet", "report"])
    p.add_argument("dir")
    p.add_argument("--reads", default="")
    a = p.parse_args()
    sheet(a.dir, [x for x in a.reads.split(",") if x]) if a.what == "sheet" else report(a.dir)
