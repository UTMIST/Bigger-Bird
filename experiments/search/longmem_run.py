"""LongMemEval on one GPU (BUDGET_RD.md stage H): every method on the same prompts, everything logged.

  MODAL_ENVIRONMENT=... BB_MODEL=nemotron4m BB_GPU=B200 modal run --detach bigger_bird/runtime/app.py \
      --module experiments.search.longmem_run --args "--start 0 --count 10 --tag lme_pilot"

A method is a "read": some of the prompt's tokens, read by the model, which answers greedily.
  dense            the whole prompt, full attention
  fixed            the whole prompt, Bigger Bird (v3_evict)
  z16k             re-read (dense, as a short prompt) of the ~16K tokens fixed's question attention ranks highest
  z16k_2k          z16k's own question attention narrows to 2K: the 3-pass loop, the declared main method
  z16k_2k_512[_128]  narrowed again, to 512 and to 128 tokens
  z16k_x2, _x4     z16k with its middle text repeated 2 / 4 times (reading the same text again)
  z16k_h, _2k_h    plus the date line of every chat session that text came from
  d16k, d16k_2k    the same loop after a dense first pass
  b16k, b16k_2k, b2k   the same loop after a keyword search (BM25) over the same token blocks
  r2k, r16k        ordinary keyword search: whole chat rounds with their date lines, read once
  oracle_turn, oracle_sess   exactly the evidence turns / sessions;   none   no chat history
  gem1k            GemFilter (2409.17422): the 1,024 tokens layer 13 of a dense pass ranks highest
  z16k_4k_h, _8k_h the 3-pass loop with a gentler second cut (4K, 8K), plus date lines
  c2k (c1k, c4k)   H.2's 3-pass loop: fixed's question attention ranks the chat messages (long ones in 256-token pieces); the
                   top 96 are read again one by one ("does it help answer the question?"); the best 2K tokens of them,
                   with date lines, are read to answer
  m2k              the same without the check (best 2K by attention)
  dc2k, kc2k, ec2k the check after a dense pass, a keyword search (BM25) or an embedding search (bge-base) instead
  e2k              embedding search alone: the best 2K tokens of messages, with date lines

Files in /vol/results/lme/<tag>/ (start time in the names, so a restarted job adds files; finished prompts are skipped):
  run_*.json       arguments, package versions, GPU, source hashes, checks, timeline
  source_*.tar.gz  the code that ran;   stdout_*.txt   everything printed
  gpu_*.txt        nvidia-smi twice a second: power, utilisation, memory, temperature, clock
  q/<idx>_<question>_<style>.json   one per prompt: facts about it, and per read the answer with every token's
                   log-probability, margin and entropy, the first token's top 20, all times, memory, what was kept
  arrays/<same>.npz   the prompt's token ids, both first passes' question attention per layer (log, FP16), and the token
                   positions each read kept
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bigger_bird.attention import attention as rd
from bigger_bird.eval import longmemeval as lme
from experiments.prefill import scale_1m as s1
from bigger_bird.runtime.batch_forward import last_logits
from bigger_bird.attention.lean_prefill import lean_prefill, zoom_select
from experiments.prefill.looped_decode import LoopDecoder

OUT = Path("/vol/results/lme")
CHUNK = 65536
GEM_LAYER = 13                       # GemFilter's filter layer for Llama 3.1 8B
# name -> (read whose question attention picks the text, budget of middle tokens, block size), as scale_1m.ZOOM_SETS
STEPS = {"z16k": ("fixed", 16384, 32), "z16k_2k": ("z16k", 2048, 32), "z16k_2k_512": ("z16k_2k", 512, 16),
         "z16k_2k_512_128": ("z16k_2k_512", 128, 16), "d16k": ("dense", 16384, 32), "d16k_2k": ("d16k", 2048, 32),
         "b16k": ("bm25", 16384, 32), "b16k_2k": ("b16k", 2048, 32), "b2k": ("bm25", 2048, 32),
         "z16k_4k": ("z16k", 4096, 32), "z16k_8k": ("z16k", 8192, 32)}
DATES = {"z16k_h": "z16k", "z16k_2k_h": "z16k_2k", "z16k_4k_h": "z16k_4k", "z16k_8k_h": "z16k_8k"}
# name -> (what ranks the pieces of chat messages, token budget). CHECKED: the top CHECK_TOP are then re-read one by one.
CHECKED = {"c1k": ("fixed", 1024), "c2k": ("fixed", 2048), "c4k": ("fixed", 4096), "dc2k": ("dense", 2048),
           "kc2k": ("bm25", 2048), "ec2k": ("embed", 2048)}
RANKED = {"m2k": ("fixed", 2048), "e2k": ("embed", 2048)}
CHECK_TOP = 96
MID = (8, 24)                        # layers (the middle half) whose question attention ranks pieces
EMBED = ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")
REPEATS = {"z16k_x2": ("z16k", 2), "z16k_x4": ("z16k", 4)}
RAG = {"r2k": 2048, "r16k": 16384}
ORACLE = {"oracle_turn": False, "oracle_sess": True}
GEM = {"gem1k": 1024}
LOOP = "dense,fixed,z16k,z16k_2k,z16k_2k_512,z16k_2k_512_128,z16k_2k_h,d16k_2k,b16k_2k,r2k,r16k,oracle_turn"
READS = {"con": LOOP, "direct": LOOP + ",z16k_x2,z16k_x4,z16k_h,b2k,oracle_sess,none,gem1k",
         "h2": "dense,fixed,c2k,c1k,c4k,m2k,z16k,z16k_2k,z16k_2k_512,z16k_2k_512_128,z16k_2k_h,z16k_4k_h,z16k_8k_h,"
               "d16k_2k,dc2k,kc2k,ec2k,e2k,r2k,r16k,oracle_turn"}
TIMED = ("dense", "fixed", "z16k", "z16k_2k", "c2k")  # reads that also time 64 steady decode steps (--timed)


def plan(names):
    """`names` plus the reads they are selected from, in run order (dense and fixed first)."""
    out = []

    def add(name):
        parent = (STEPS.get(name, (None,))[0] or DATES.get(name)
                  or REPEATS.get(name, (None,))[0] or CHECKED.get(name, (None,))[0] or RANKED.get(name, (None,))[0]
                  or ("dense" if name in GEM else None))
        if name in DATES and DATES[name] not in names:
            parent = STEPS[DATES[name]][0]                 # the undated text is not read, only selected
        if parent and parent not in ("bm25", "embed"):
            add(parent)
        if name not in out:
            out.append(name)

    for x in names:
        add(x)
    return sorted(out, key=lambda x: {"dense": 0, "fixed": 1}.get(x, 2))


def token_stats(logp):
    """[3]: log-probability of the greedy token, its margin over the runner-up, and the entropy (nats)."""
    top = logp.topk(2).values
    return torch.stack([top[0], top[0] - top[1], -(logp.exp() * logp).sum()])


class Trace:
    """`token_stats` of every token a decoder produces, by a hook on lm_head, so that it runs inside the decoder's CUDA
    graph. Keep it alive as long as the decoder: the captured graph writes to its buffer."""

    def __init__(self, model, dec, size):
        self.buf = torch.zeros(3, size, device=dec.length.device)

        def hook(module, args, out):
            self.buf.index_copy_(1, dec.step_i, token_stats(out[0, -1].float().log_softmax(-1))[:, None])

        self.handle = model.lm_head.register_forward_hook(hook)


@torch.inference_mode()
def read(model, ids, dense, max_new, eos, record=None, timed=False):
    """Prefill `ids` [n] and answer greedily. Returns (log for the JSON, first-token log-probs [vocab], `lean_prefill`'s
    zoom dict). `record` = extra fields of that dict (None: no recording)."""
    s1.free_decoders()
    torch.cuda.reset_peak_memory_stats()
    started, marks = time.time(), [time.perf_counter()]

    def mark():
        torch.cuda.synchronize()
        marks.append(time.perf_counter())
        return marks[-1] - marks[-2]

    zoom = None if record is None else {"r": s1.ZOOM_R, **record}
    cache, logits, prefill_s = lean_prefill(model, ids[None], chunk=CHUNK, dense=dense, keep_dense=dense, zoom=zoom)
    prefill_s -= (zoom or {}).get("log_seconds", 0.0)
    logp = logits.log_softmax(-1)
    top = logp.topk(20)
    toks = [int(top.indices[0])]
    dec = LoopDecoder(model, cache.layers[0].keys.shape[-2] + max_new + s1.TIMING_STEPS + 16)
    dec.load(cache, len(ids), toks[0])
    del cache
    trace = Trace(model, dec, max_new + s1.TIMING_STEPS + 16)
    prefill_wall_s = mark()
    dec.capture()
    capture_s = mark()
    steps = 0
    if toks[0] not in eos and max_new > 1:
        more, steps = dec.generate(max_new - 1, eos)
        toks += more
    gen_s = mark()
    trace.handle.remove()
    stats = torch.cat([token_stats(logp)[:, None], trace.buf[:, :len(toks) - 1]], 1).tolist()
    log = {"started": started, "n_read": len(ids), "prefill_s": prefill_s, "record_s": (zoom or {}).get("seconds", 0.0),
           "prefill_wall_s": prefill_wall_s, "capture_s": capture_s, "gen_s": gen_s, "gen_steps": steps,
           "new_tokens": len(toks), "stopped": toks[-1] in eos, "cache_len": int(dec.length)}
    if timed:
        mark()
        dec.run(s1.TIMING_STEPS)
        log["decode_ms"] = mark() / s1.TIMING_STEPS * 1000
    log.update(peak_gb=torch.cuda.max_memory_allocated() / 1e9, peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
               ids=toks, first_top=[[i, round(v, 4)] for i, v in zip(top.indices.tolist(), top.values.tolist())])
    log.update({k: [round(x, 4) for x in v] for k, v in zip(("logp", "margin", "entropy"), stats)})
    del dec, trace
    s1.free_decoders()
    log["wall_s"] = time.perf_counter() - marks[0]
    return log, logp, zoom


def evidence_in_sparse(model, pos, n):
    """Per layer of the sparse pass just run, the share of the evidence tokens `pos` that the question's routes hold
    (mean over heads; by any head) and that stay in the evicted cache (mean over KV heads)."""
    def hit(idx):
        return torch.zeros(len(idx), n, dtype=torch.bool, device=idx.device).scatter_(1, idx.long(), True)[:, pos].float()

    out = []
    for layer in model.model.layers:
        r, k = hit(layer.self_attn.last_routes), hit(layer.self_attn.kept)
        out.append([round(float(x), 4) for x in (r.mean(), r.amax(0).mean(), k.mean())])
    return out


class Embedder:
    """Embedding search (EMBED): cosine of every text with the query."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(EMBED[0], revision=EMBED[1])
        self.model = AutoModel.from_pretrained(EMBED[0], revision=EMBED[1], attn_implementation="eager").cuda().eval()

    @torch.inference_mode()
    def vectors(self, texts):
        out = []
        for s in range(0, len(texts), 64):
            x = self.tok(texts[s:s + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            out.append(F.normalize(self.model(**x).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(out)

    def scores(self, texts, query):
        q = self.vectors(["Represent this sentence for searching relevant passages: " + query])[0]
        return (self.vectors(texts) @ q).cpu().numpy()


class Prompt:
    """One prompt. Reads are run by name; each one's selection and question attention stay here for the reads selected
    from it."""

    def __init__(self, model, tokenizer, item, max_new, eos, names, embedder=None, timed=False):
        self.model, self.tok, self.item, self.max_new, self.eos = model, tokenizer, item, max_new, eos
        self.embedder, self.timed = embedder, timed
        self.names = plan(names)
        self.parents = {STEPS[DATES.get(x, x)][0] for x in self.names if DATES.get(x, x) in STEPS} | {"dense", "fixed"}
        self.sel, self.score, self.ranks, self.extra = {}, {}, {}, {}
        self.pieces, self.rank, self.mid = lme.pieces(item), {}, {}
        self.checked, self.check_log, self.passed = {}, {}, {}
        self.arrays = {"ids": item["ids"].astype(np.uint32)}
        self.gem = self.dense_logp = None
        self.reads = {}

    def whole(self):
        return np.arange(self.item["n"])

    def order(self, ranker):
        """The pieces, best first, as `ranker` scores them (a skim's question attention, keywords, embedding)."""
        if ranker not in self.rank:
            t0 = time.perf_counter()
            if ranker in ("bm25", "embed"):
                texts = [self.tok.decode(self.item["ids"][a:b].tolist()).replace("\\n", "\n") for _, a, b in self.pieces]
                v = (lme.bm25([lme.words(w) for w in texts], self.item["question"]) if ranker == "bm25"
                     else self.embedder.scores(texts, self.item["question"]))
            else:
                v = lme.piece_scores(self.pieces, self.mid[ranker].numpy())
            self.rank[ranker] = np.argsort(-np.asarray(v), kind="stable")
            self.check_log[ranker] = {"rank_s": time.perf_counter() - t0, "top": [
                [*self.pieces[k], round(float(v[k]), 6)] for k in self.rank[ranker][:CHECK_TOP]]}
        return [self.pieces[k] for k in self.rank[ranker]]

    def check(self, ranker):
        """Re-read `ranker`'s top pieces one by one; the ones that help answer the question come first."""
        if ranker not in self.passed:
            ps = self.order(ranker)[:CHECK_TOP]
            todo = [x for x in ps if x not in self.checked]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            seqs = lme.check_prompts(self.tok, self.item, todo)
            for x, row in zip(todo, last_logits(self.model, seqs, self.yes_no()).tolist() if todo else []):
                self.checked[x] = row
            self.check_log[ranker].update(check_s=time.perf_counter() - t0, check_prompts=len(seqs),
                                          check_tokens=sum(map(len, seqs)))
            yes = lambda x: np.logaddexp(*self.checked[x][0:2]) - np.logaddexp(*self.checked[x][2:4])
            self.passed[ranker] = sorted(ps, key=yes, reverse=True)
        return self.passed[ranker]

    def yes_no(self):
        return [self.tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", " Yes", "No", " No")]

    def select(self, name):
        """Sorted token positions the read covers (repeated for the repeat reads), or None if it does not apply."""
        it, n = self.item, self.item["n"]
        if name in ("dense", "fixed"):
            return self.whole()
        if name in STEPS:
            parent, budget, block = STEPS[name]
            if parent == "bm25" and parent not in self.score:
                self.score[parent] = torch.from_numpy(lme.block_scores(self.tok, it))
                self.ranks[parent] = lme.evidence_ranks(it, self.score[parent].numpy())
            base = self.sel.get(parent, self.whole())
            return base[zoom_select(self.score[parent], budget, block=block).numpy()]
        if name in DATES:
            base = DATES[name]
            return lme.with_headers(it, self.sel[base] if base in self.sel else self.select(base))
        if name in CHECKED:
            ranker, budget = CHECKED[name]
            return lme.sel_pieces(it, self.check(ranker), budget)
        if name in RANKED:
            ranker, budget = RANKED[name]
            return lme.sel_pieces(it, self.order(ranker), budget)
        if name in REPEATS:
            base, k = REPEATS[name]
            s = self.sel[base]
            mid = s[(s >= 256) & (s < n - 256)]
            return np.concatenate([s[s < 256]] + [mid] * k + [s[s >= n - 256]])
        if name in RAG:
            return lme.sel_rag(it, RAG[name])
        if name in ORACLE:
            return lme.sel_oracle(it, ORACLE[name])
        if name in GEM:
            pooled = F.avg_pool1d(self.gem[None, None], 5, stride=1, padding=2)[0, 0]
            return pooled.topk(min(GEM[name], n)).indices.sort().values.numpy()
        if name == "none":
            return lme.sel_none(it)
        raise ValueError(name)

    def run(self, name):
        it, n = self.item, self.item["n"]
        t0 = time.perf_counter()
        sel = self.select(name)
        if sel is None:
            self.reads[name] = {"skipped": "no labelled evidence"}
            return None
        select_s = time.perf_counter() - t0
        self.sel[name] = sel
        whole = name in ("dense", "fixed")
        s1.set_arm(self.model, s1.ARMS["v3_evict" if name == "fixed" else "dense"])
        ids = torch.from_numpy(it["ids"][sel]).cuda()
        record = None
        if name in self.parents:
            record = {"extra": True} if name == "dense" and any(x in GEM for x in self.names) else {}
            if name == "fixed":                            # log every head: the question's rows, and the last 64
                record["groups"] = [list(range(*it["spans"]["question"])), list(range(n - s1.ZOOM_R, n))]
        log, logp, zoom = read(self.model, ids, name != "fixed", self.max_new, self.eos, record, self.timed and name in TIMED)
        if name == "dense":
            self.dense_logp = logp
        if self.dense_logp is not None:
            log["first_kl_dense"] = float((self.dense_logp.exp() * (self.dense_logp - logp)).sum())
        if name == "fixed":
            pos = [x for s in it["spans"]["sessions"] for t in s["turns"] if t["has_answer"] for x in range(*t["span"])]
            if pos:
                self.extra["evidence_in_sparse"] = evidence_in_sparse(self.model, torch.tensor(pos).cuda(), n)
        if zoom is not None:
            self.score[name] = zoom["scores"].sum(0).cpu()
            if whole:
                self.mid[name] = zoom["scores"][MID[0]:MID[1]].sum(0).cpu()
                self.ranks[name] = lme.evidence_ranks(it, self.score[name].numpy())
                self.arrays[f"{name}_scores"] = zoom["scores"].clamp_min(1e-12).log().half().cpu().numpy()
                if "heads" in zoom:
                    self.arrays[f"{name}_heads"] = torch.stack(zoom["heads"]).numpy()
            if "last" in zoom and name == "dense":
                self.gem = zoom["last"][GEM_LAYER].cpu()
        text = self.tok.decode(log["ids"], skip_special_tokens=True).strip()
        kept = None if whole else self.tok.decode(it["ids"][sel].tolist())
        log.update(select_s=select_s, response=text, auto=lme.auto_score(it, text),
                   coverage=lme.coverage(it, sel, kept))
        if not whole:
            self.arrays[f"sel_{name}"] = sel.astype(np.uint32)
        self.reads[name] = log
        return log

    def record(self):
        ev = [m for m, x in enumerate(lme.messages(self.item)) if x[3]]
        place = {}                                         # where each needed message's first piece comes in each ranking
        for r, o in self.rank.items():
            first = {}
            for k, i in enumerate(o):
                first.setdefault(self.pieces[i][0], k)
            place[r] = [first[m] for m in ev]
        return {**lme.describe(self.item), "max_new": self.max_new, "reads": self.reads, "evidence_ranks": self.ranks,
                "evidence_messages": ev, "message_ranks": place, "n_pieces": len(self.pieces), "check": self.check_log,
                "checked": [[*k, *(round(x, 3) for x in v)] for k, v in self.checked.items()], **self.extra}


@torch.inference_mode()
def gate(model, ids, eos):
    """The graph decoder's tokens and logged log-probabilities against one dense prefill over prompt + answer."""
    s1.set_arm(model, s1.ARMS["dense"])
    log, _, _ = read(model, ids, True, 32, ())
    toks = torch.tensor(log["ids"], device=ids.device)
    _, lg, _ = lean_prefill(model, torch.cat([ids, toks[:-1]])[None], chunk=CHUNK, dense=True, last=len(toks))
    lp = lg.log_softmax(-1)
    got = torch.tensor(log["logp"], device=lp.device)
    diff = (lp.gather(1, toks[:, None])[:, 0] - got).abs()
    ent = (-(lp.exp() * lp).sum(-1) - torch.tensor(log["entropy"], device=lp.device)).abs()
    agree = int((lp.argmax(-1) == toks).sum())
    rep = {"tokens": len(ids), "steps": len(toks), "agree": agree, "logp_diff_max": float(diff.max()),
           "logp_diff_mean": float(diff.mean()), "entropy_diff_mean": float(ent.mean())}
    rep["ok"] = agree >= len(toks) - 2 and rep["logp_diff_mean"] < 0.1 and rep["entropy_diff_mean"] < 0.2
    return rep


def build_model():
    from transformers import AutoModelForCausalLM

    from bigger_bird.runtime.cpu_embed import install_cpu_embedding
    from bigger_bird.runtime.inplace_residual import install_inplace_residual
    from bigger_bird.runtime.mlp_chunk import install_chunked_mlp
    from bigger_bird.eval.niah import MODEL_PATH
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True).cuda().eval()
    rd.install(model, "vs", **{k: v for k, v in s1.V3.items() if k != "dense"})
    install_chunked_mlp(model, 8192)
    install_cpu_embedding(model)
    install_inplace_residual(model)
    s1.install_no_mask()
    s1.KERNEL.update(block_m=128, block_n=64, num_warps=4, num_stages=2, kernel_impl="v6", kernel_tma=True)
    return model


class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "a", buffering=1), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()

    def __getattr__(self, name):
        return getattr(self.out, name)


def say(*a):
    print(datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


def smi(*args):
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def sample_gpu(path):
    """nvidia-smi twice a second into `path`, in the background; None where there is no nvidia-smi."""
    q = "timestamp,power.draw,utilization.gpu,utilization.memory,memory.used,temperature.gpu,clocks.sm"
    try:
        return subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,nounits", "-lms", "500"],
                                stdout=open(path, "w"), stderr=subprocess.STDOUT)
    except OSError:
        return None


def source_files(root):
    """Use the same files for the run archive and its recorded hashes."""
    folders = ("bigger_bird", "experiments/prefill", "experiments/search")
    return sorted(p for d in folders for p in (root / d).rglob("*.py")
                  if "results" not in p.relative_to(root).parts)


def save_sources(root, dest):
    with tarfile.open(dest, "w:gz") as tar:
        for path in source_files(root):
            tar.add(path, str(path.relative_to(root)))


def environment(root):
    files = source_files(root)
    return {"packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
            "python": sys.version, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "gpu_gb": torch.cuda.get_device_properties(0).total_memory / 1e9, "cpus": os.cpu_count(),
            "nvidia_smi": smi("-q"),
            "modal": {k: os.environ.get(k) for k in ("MODAL_TASK_ID", "MODAL_REGION", "MODAL_CLOUD_PROVIDER",
                                                     "MODAL_IMAGE_ID", "MODAL_ENVIRONMENT")},
            "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.rename(path)


def main():
    from bigger_bird.eval.eval_niah import eos_ids
    from bigger_bird.runtime.model_config import model_metadata
    from bigger_bird.eval.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--split", default="s", choices=list(lme.FILES))
    p.add_argument("--start", type=int, default=0, help="first question in `longmemeval.order`")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--styles", default="direct,con")
    p.add_argument("--reads", default="", help="reads for every style, comma list (default: READS)")
    p.add_argument("--no-arrays", action="store_true", help="skip the per-prompt .npz files")
    p.add_argument("--max-minutes", type=float, default=60, help="start no new prompt after this long")
    p.add_argument("--timed", action="store_true", help="time 64 steady decode steps of the TIMED reads")
    a = p.parse_args()

    t_start, stamp = time.time(), time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = OUT / a.tag
    for d in ("q", "arrays"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / f"stdout_{stamp}.txt")
    sampler = sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[2]
    save_sources(root, out / f"source_{stamp}.tar.gz")
    run = {"args": vars(a), "started": t_start, "dataset": lme.REPO, "file": lme.FILES[a.split], **model_metadata(),
           "arm_fixed": s1.ARMS["v3_evict"], "steps": STEPS, "zoom_rows": s1.ZOOM_R, "reads": READS,
           "checked": CHECKED, "ranked": RANKED, "check_top": CHECK_TOP, "mid": MID, "check": lme.CHECK, "embed": EMBED,
           "styles": lme.STYLES, "timeline": [], "errors": [], **environment(root)}

    def event(name):
        run["timeline"].append([name, time.time()])
        write_json(out / f"run_{stamp}.json", run)
        say(name)

    event("start")
    tokenizer, entries = load_tokenizer(), lme.load(a.split)
    todo = lme.order(entries)
    run["order"] = [entries[i]["question_id"] for i in todo]
    event("data loaded")
    model = build_model()
    eos = eos_ids(model) | {tokenizer.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    run.update(eos=sorted(eos), kernel=s1.KERNEL)
    event("model loaded")

    styles = a.styles.split(",")
    names = {s: READS.get(a.reads, a.reads or READS[s]).split(",") for s in styles}
    embedder = Embedder() if any(x[0] == "embed" and k in n for n in names.values() for k, x in {**CHECKED, **RANKED}.items()) else None
    item = lme.make_item(tokenizer, entries[todo[a.start]], styles[0])
    warm = Prompt(model, tokenizer, item, 8, eos, ["dense", "fixed", "z16k", "z16k_2k"] + [x for x in ("c2k", "e2k") if x in names[styles[0]]],
                  embedder)
    for name in warm.names:                                # untimed: kernel compiles, cuBLAS heuristics
        warm.run(name)
    run["gate"] = gate(model, torch.from_numpy(item["ids"][warm.sel["z16k"]]).cuda(), eos)
    event(f"warm, gate {run['gate']}")
    del warm
    if not run["gate"]["ok"]:
        raise RuntimeError("the decoder or its log-probabilities disagree with the prefill")

    saves = []
    for k in range(a.start, min(a.start + a.count, len(todo))):
        for style in styles:
            e = entries[todo[k]]
            stem = f"{k:03d}_{e['question_id']}_{style}"
            path = out / "q" / f"{stem}.json"
            if path.exists():
                continue
            if time.time() - t_start > 60 * a.max_minutes:
                run["errors"].append([stem, "not started: out of time"])
                continue
            t0 = time.time()
            try:
                pr = Prompt(model, tokenizer, lme.make_item(tokenizer, e, style), lme.STYLES[style][1], eos,
                            names[style], embedder, a.timed)
                say(f"#{k} {e['question_id']} {style} [{e['question_type']}] n={pr.item['n']} "
                    f"Q: {e['question']} | A: {e['answer']}")
                for name in pr.names:
                    log = pr.run(name)
                    if log:
                        say(f"  {name:16s} read={log['n_read']} prefill={log['prefill_s']:.2f}s gen={log['gen_s']:.2f}s "
                            f"new={log['new_tokens']} stop={log['stopped']} auto={log['auto']} "
                            f"ev={log['coverage'].get('evidence_recall')} | {log['response'][-90:]!r}")
                write_json(path, {"idx": k, "started": t0, "seconds": time.time() - t0, **pr.record()})
                if not a.no_arrays:
                    saves = [s for s in saves if s.is_alive()]
                    saves.append(threading.Thread(target=np.savez, args=(out / "arrays" / f"{stem}.npz",), kwargs=pr.arrays))
                    saves[-1].start()
            except Exception:                              # noqa: BLE001 (log it, keep the other prompts)
                run["errors"].append([stem, traceback.format_exc()])
                say("ERROR", stem, traceback.format_exc())
                s1.free_decoders()
            event(f"done {stem} {time.time() - t0:.1f}s")
    for s in saves:
        s.join()
    if sampler:
        sampler.terminate()
    event("finished" if not run["errors"] else f"finished with {len(run['errors'])} errors")


if __name__ == "__main__":
    main()
