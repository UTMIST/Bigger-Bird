"""Stage J development round (BUDGET_RD.md): what could close the gap to SubQ's reported 92.6 on RULER at 4M?
Runs only on prompts stage I already used (4M indices 0-2, 128K index 0), so nothing here is a final result.

  bash modal_rd/launch_longmem.sh <tag> "" modal_rd.ruler_next          (B200; needs /vol/models/Qwen3-32B)

Every read starts from stage I's embedding search + check (`ec2k_s`: bge-base ranks 64-token pieces, the 8B checks the
top 96 with a Yes/No question), using the check scores and selections I.1 saved:
  r8_2k            the 8B re-reads ec2k_s's own 2K selection (should reproduce I.1: the gate)
  r8_6k            the 8B reads the checked pieces, best first, up to 6K tokens
  q32_2k, q32_6k   Qwen3-32B (thinking off) reads the same 2K / 6K
  e16k, e16k_2k    embedding search picks 16K; the 8B reads it, and its question attention narrows it to 2K (stage G's
                   re-read), read again
Counting tool, both models: `route` = from the task text alone, the model answers FIND or COUNT; on COUNT (and always
on cwe / fwe, to test the tool apart from the router) the model writes `extract(text)` from three excerpts, the code runs
over the whole text, and the model answers from the 50 most common items. Files: /vol/results/ruler_next/<tag>/.
"""
import argparse
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from modal_rd import longmem_run as lr
from modal_rd import ruler_pieces as rp
from modal_rd import scale_1m as s1
from modal_rd.lean_prefill import zoom_select

DATA, PREV, OUT = Path("/vol/ruler"), Path("/vol/results/ruler"), Path("/vol/results/ruler_next")
QWEN = "/vol/models/Qwen3-32B"
RULE = False                # --counts-rule (j2)
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
NEW = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}             # RULER's tokens_to_generate
DEV = [(131072, f"{t}_0") for t in TASKS] + [(4194304, f"{t}_{i}") for i in range(3) for t in TASKS if t != "cwe" or i == 0]
LLAMA = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
ROUTE = """Below is a task about a very long text (about {n:,} tokens). The text itself is not shown.

Task:
{task}

Can this task be done by finding a few relevant passages in the text, or does it require counting how often items \
occur across the entire text? Reply with one word: FIND or COUNT."""
CODE = """You must do a task about a very long text (about {n:,} tokens). It is too long to read, so you will write a \
Python function that runs over the whole text.

Task:
{task}

Three short excerpts from the text:
<excerpt>
{e1}
</excerpt>
<excerpt>
{e2}
</excerpt>
<excerpt>
{e3}
</excerpt>

Write a Python function `extract(text)` that takes the whole text as one string and returns a list with one entry for \
every occurrence of the items that must be counted for this task. Use only the Python standard library. Reply with only \
the code."""
COUNTS = ("A program counted the items over the whole text, which is too long to show here. The 50 most common, with "
          "how many times each occurs:\n{lines}\n")
# j2 (after j1): j1's answers copied the task's own worked example instead of the counts, and items could be whole
# paragraphs (a 4M prompt ran out of memory); so the counts prompt ends with this rule and items are cut to 80 characters.
COUNTS_RULE = ("\n\nDo the task using only the program's counts above, not any example given in the task. Copy each item "
               "exactly as it is written in the counts.")
RUNNER = r"""
import json, sys
from collections import Counter
ns = {}
exec(open(sys.argv[1]).read(), ns)
items = ns["extract"](open(sys.argv[2], encoding="utf-8").read())
c = Counter(str(x) for x in items)
json.dump({"n_items": sum(c.values()), "distinct": len(c), "top": c.most_common(50)}, open(sys.argv[3], "w"))
"""


def clean(s):
    """RULER's text with the Llama-3 template tokens removed."""
    s = s.replace("<|begin_of_text|>", "").replace("<|eot_id|>", "")
    return re.sub(r"<\|start_header_id\|>\w+<\|end_header_id\|>\n\n", "", s)


def code_of(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


BLOCKED = (r"\bos\b", r"\bshutil\b", r"\bsubprocess\b", r"\bsocket\b", r"\burllib\b", r"\brequests\b", r"\bpathlib\b",
           r"\bopen\s*\(", r"__import__", r"\beval\s*\(", r"\bexec\s*\(", r"/vol")


def run_code(code, text_path, timeout=300):
    """Run the model's extract() over the whole text in a separate Python process; refuse code that touches files,
    processes or the network (it only needs to parse a string)."""
    bad = [b for b in BLOCKED if re.search(b, code)]
    if bad:
        return {"error": f"blocked: {bad}", "seconds": 0.0}
    with tempfile.TemporaryDirectory() as d:
        src, runner, out = Path(d) / "extract.py", Path(d) / "runner.py", Path(d) / "out.json"
        src.write_text(code)
        runner.write_text(RUNNER)
        t0 = time.perf_counter()
        try:
            r = subprocess.run([sys.executable, "-I", str(runner), str(src), str(text_path), str(out)], cwd=d,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"error": "timeout", "seconds": timeout}
        res = json.loads(out.read_text()) if r.returncode == 0 and out.exists() else {"error": r.stderr[-2000:]}
        res["seconds"] = time.perf_counter() - t0
        return res


class Readers:
    def __init__(self, qwen=True):
        from modal_rd.eval_niah import eos_ids
        from modal_rd.niah import load_tokenizer
        self.tok8, self.m8 = load_tokenizer(), lr.build_model()
        self.eos8 = eos_ids(self.m8) | {self.tok8.convert_tokens_to_ids(t)
                                        for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
        self.q32 = None
        if qwen:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokq = AutoTokenizer.from_pretrained(QWEN)
            self.q32 = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            device_map="cuda").eval()
            self.eosq = [self.tokq.eos_token_id, self.tokq.convert_tokens_to_ids("<|im_end|>")]

    def read8(self, ids, max_new, record=None):
        s1.set_arm(self.m8, s1.ARMS["dense"])
        log, _, zoom = lr.read(self.m8, torch.from_numpy(np.ascontiguousarray(ids)).cuda(), True, max_new, self.eos8, record)
        text = self.tok8.decode(log.pop("ids"), skip_special_tokens=True).strip()
        return text, {k: log[k] for k in ("n_read", "prefill_s", "gen_s", "new_tokens", "peak_gb")}, zoom

    def gen8(self, content, max_new, prefix=""):
        ids = np.array(self.tok8(LLAMA.format(content) + prefix, add_special_tokens=False)["input_ids"], dtype=np.int64)
        text, log, _ = self.read8(ids, max_new)
        return text, log

    @torch.inference_mode()
    def gen32(self, content, max_new, prefix=""):
        text = self.tokq.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) + prefix
        ids = self.tokq(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.q32.generate(ids, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                eos_token_id=self.eosq, pad_token_id=self.eosq[-1])
        torch.cuda.synchronize()
        new = out[0, ids.shape[1]:]
        return self.tokq.decode(new, skip_special_tokens=True).strip(), {
            "n_read": int(ids.shape[1]), "seconds": time.perf_counter() - t0, "new_tokens": int(new.numel())}


def previous(tokens, stem):
    for d in sorted(PREV.glob("ruler_*")):
        q = d / "q" / f"{tokens}_{stem}.json"
        if q.exists():
            return json.loads(q.read_text()), np.load(d / "arrays" / f"{tokens}_{stem}.npz"), d.name
    raise FileNotFoundError(stem)


def prompt(rd, tokens, stem, work):
    meta = json.loads((DATA / str(tokens) / "ready" / f"{stem}.json").read_text())
    z = np.load(DATA / str(tokens) / "ready" / f"{stem}.npz")
    ids, small = z["ids"].astype(np.int64), z["small"]
    n, head, tail, task, refs = meta["n"], meta["head"], meta["tail"], meta["task"], meta["outputs"]
    max_new, prefix = NEW[rp.family(task)], meta["answer_prefix"]
    prev, arr, prev_tag = previous(tokens, stem)
    instr, post = clean(meta["head_text"]), meta["tail_text"].split("<|eot_id|>")[0]
    task_text = (instr.strip() + "\n\n" + post.strip()).strip()
    rec = {"tokens": tokens, "stem": stem, "task": task, "n": n, "outputs": refs, "question": meta["question"],
           "prev_tag": prev_tag, "reads": {}, "count": {}}
    reads = rec["reads"]

    def keep(name, text, log, **extra):
        reads[name] = {"response": text, "score": rp.score(task, text, refs), **log, **extra}
        lr.say(f"  {name:8s} {reads[name]['score']:.2f} | {text[:150]!r}")

    def ctx(sel):
        return rd.tok8.decode(ids[sel[(sel >= head) & (sel < tail)]])

    sel2 = arr["sel_ec2k_s"].astype(np.int64)
    p = prev["reads"]["ec2k_s"]
    text, log, _ = rd.read8(ids[sel2], max_new)
    keep("r8_2k", text, log, prev_response=p["response"], prev_score=p["score"], same=text == p["response"])
    order = [c[0] for c in sorted(prev["cost"]["embed_s"]["checked"], key=lambda c: -c[3])]
    sel6, taken6 = rp.pick(n, head, tail, small, order, 6144)
    text, log, _ = rd.read8(ids[sel6], max_new)
    keep("r8_6k", text, log, kept_pieces=len(taken6))
    if rd.q32 is not None:
        for name, sel in (("q32_2k", sel2), ("q32_6k", sel6)):
            text, log = rd.gen32(instr + ctx(sel) + post, max_new, prefix.strip())
            keep(name, text, log)
    eorder = np.argsort(-arr["embed_s"], kind="stable")[:4000]
    sel16, _ = rp.pick(n, head, tail, small, eorder, 16384)
    text, log, zoom = rd.read8(ids[sel16], max_new, record={})
    keep("e16k", text, log)
    narrow = sel16[zoom_select(zoom["scores"].sum(0).cpu(), 2048, block=32).numpy()]
    del zoom
    text, log, _ = rd.read8(ids[narrow], max_new)
    keep("e16k_2k", text, log)

    texts = meta["texts"]
    text_path = work / "context.txt"
    text_path.write_text("".join(texts), encoding="utf-8")
    ex = [texts[int(len(texts) * f)] for f in (0.25, 0.5, 0.75)]
    for who in ("8", "32"):
        if who == "32" and rd.q32 is None:
            continue
        gen = rd.gen8 if who == "8" else rd.gen32
        out = rec["count"][who] = {}
        rtext, rlog = gen(ROUTE.format(n=n, task=task_text), 6)
        out.update(route_text=rtext, route="COUNT" if "COUNT" in rtext.upper() else "FIND", route_log=rlog)
        if out["route"] != "COUNT" and task not in ("cwe", "fwe"):
            lr.say(f"  route{who}  {out['route']}")
            continue
        ctext, clog = gen(CODE.format(n=n, task=task_text, e1=ex[0], e2=ex[1], e3=ex[2]), 700)
        res = run_code(code_of(ctext), text_path)
        out.update(code=ctext, code_log=clog, run=res)
        if "top" in res:
            lines = "\n".join(f"{item[:80]}: {c}" for item, c in res["top"])
            content = instr + COUNTS.format(lines=lines) + post + (COUNTS_RULE if RULE else "")
            atext, alog = gen(content, max_new, prefix if who == "8" else prefix.strip())
            out.update(response=atext, score=rp.score(task, atext, refs), answer_log=alog)
        lr.say(f"  route{who}  {out['route']} | count score {out.get('score')} | run {str(res)[:200]}")
    return rec


def summary(recs):
    """RULER average (tasks weighted equally) per read and length; counting with the router (count where route says
    COUNT, otherwise the given read)."""
    out = {}
    for tokens in sorted({r["tokens"] for r in recs}):
        rs = [r for r in recs if r["tokens"] == tokens]
        names = sorted({k for r in rs for k in r["reads"]})
        res = {}

        def avg(get):
            by = {}
            for r in rs:
                v = get(r)
                if v is not None:
                    by.setdefault(r["task"], []).append(v)
            return round(100 * float(np.mean([np.mean(v) for v in by.values()])), 1) if by else None

        for name in names:
            res[name] = avg(lambda r: r["reads"].get(name, {}).get("score"))
            for who in ("8", "32"):
                res[f"{name}+count{who}"] = avg(lambda r: (r["count"].get(who, {}).get("score", 0.0)
                                                          if r["count"].get(who, {}).get("route") == "COUNT"
                                                          else r["reads"].get(name, {}).get("score")))
        for who in ("8", "32"):
            res[f"routes{who}"] = {r["stem"]: r["count"].get(who, {}).get("route") for r in rs}
        out[tokens] = res
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--only", default="", help="comma list of <tokens>:<stem> (default: the stage I prompts)")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--max-minutes", type=float, default=75)
    p.add_argument("--counts-rule", action="store_true", help="end the counts prompt with COUNTS_RULE (j2)")
    a = p.parse_args()
    global RULE
    RULE = a.counts_rule
    todo = [(int(x.split(":")[0]), x.split(":")[1]) for x in a.only.split(",")] if a.only else DEV
    stamp, out, t_start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), OUT / a.tag, time.time()
    (out / "q").mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    sampler = lr.sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": t_start, "prompts": todo, "route": ROUTE, "code": CODE, "counts": COUNTS, "counts_rule": COUNTS_RULE if a.counts_rule else None,
           "qwen": QWEN, "timeline": [], "errors": [], **lr.environment(root)}
    qmeta = Path(QWEN) / "bb_checkpoint.json"
    run["qwen_checkpoint"] = json.loads(qmeta.read_text()) if qmeta.exists() else None

    def event(name):
        run["timeline"].append([name, time.time()])
        lr.write_json(out / f"run_{stamp}.json", run)
        lr.say(name)

    event("start")
    rd = Readers(qwen=not a.no_qwen)
    event("models loaded")
    recs = []
    with tempfile.TemporaryDirectory() as work:
        for tokens, stem in todo:
            path = out / "q" / f"{tokens}_{stem}.json"
            if path.exists():
                recs.append(json.loads(path.read_text()))
                continue
            if time.time() - t_start > 60 * a.max_minutes:
                run["errors"].append([stem, "not started: out of time"])
                continue
            t0 = time.time()
            lr.say(f"{tokens} {stem}")
            try:
                rec = prompt(rd, tokens, stem, Path(work))
                rec["seconds"] = time.time() - t0
                lr.write_json(path, rec)
                recs.append(rec)
            except Exception:                               # noqa: BLE001 (log it, keep the other prompts)
                run["errors"].append([stem, traceback.format_exc()])
                lr.say("ERROR", stem, traceback.format_exc())
                s1.free_decoders()
            event(f"done {tokens} {stem} {time.time() - t0:.1f}s")
    run["summary"] = summary(recs)
    run["gate_same_as_I1"] = [sum(r["reads"]["r8_2k"]["same"] for r in recs), len(recs)]
    lr.say(json.dumps(run["summary"], indent=1))
    lr.say("gate (r8_2k == I.1 ec2k_s text)", run["gate_same_as_I1"])
    if sampler:
        sampler.terminate()
    event("finished" if not run["errors"] else f"finished with {len(run['errors'])} errors")


if __name__ == "__main__":
    main()
