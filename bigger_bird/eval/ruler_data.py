"""Official RULER prompts (github.com/NVIDIA/RULER, pinned commit) at 128K and 4M, made on CPU (BUDGET_RD.md stage I).

    modal run --detach bigger_bird/eval/ruler_data.py --tokens 131072 --samples 2
    modal run --detach bigger_bird/eval/ruler_data.py --tokens 4194304 --samples 5
    modal run --detach bigger_bird/eval/ruler_data.py --tokens 4194304 --samples 8 --chunk-idx 200

RULER's own prepare.py writes /vol/ruler/<tokens>/<task>/validation.jsonl (our checkpoint's tokenizer, the meta-llama3
template). Each prompt is then stored as it is read: /vol/ruler/<tokens>/ready/<task>_<i>.npz (token ids; the pieces,
and small ones of 64 tokens; BM25 of every piece) and .json (question, answers, piece texts).
Nonzero chunks have their own directory, seed and QA offset; they never replace the original prompts.
"""
from pathlib import Path

import modal

COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
MODEL = "/vol/models/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct"
HERE = Path(__file__).resolve().parent

vol = modal.Volume.from_name("bb-vol")
image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("git", "wget")
    .pip_install("transformers==4.46.3", "nltk==3.9.1", "wonderwords==2.2.0", "scipy", "numpy<2", "tqdm", "pyyaml",
                 "tenacity", "html2text", "beautifulsoup4", "jinja2")
    .run_commands("git clone https://github.com/NVIDIA/RULER /opt/RULER",
                  f"cd /opt/RULER && git checkout {COMMIT}",
                  "python -m nltk.downloader -d /usr/local/nltk_data punkt punkt_tab",
                  "cd /opt/RULER/scripts/data/synthetic/json && python download_paulgraham_essay.py && bash download_qa_dataset.sh && ls -la",
                  # english_words.json (cwe) is a Git LFS file
                  "apt-get install -y git-lfs && cd /opt/RULER && git lfs install && git lfs pull --include '*english_words.json' && ls -la scripts/data/synthetic/json")
    .env({"PYTHONPATH": "/root/repo", "TOKENIZERS_PARALLELISM": "true"})
    .add_local_file(HERE / "ruler_pieces.py", "/root/repo/bigger_bird/eval/ruler_pieces.py")
    .add_local_file(HERE / "longmemeval.py", "/root/repo/bigger_bird/eval/longmemeval.py")
)
app = modal.App("bigger-bird-ruler-data", image=image)


@app.function(volumes={"/vol": vol}, timeout=3 * 3600, cpu=2, memory=24576, max_containers=13)
def make(task, tokens, samples):
    return _make(task, tokens, samples, 0)


@app.function(volumes={"/vol": vol}, timeout=1200, cpu=2, memory=24576, max_containers=13)
def make_chunk(task, tokens, samples, chunk_idx):
    return _make(task, tokens, samples, chunk_idx)


def _make(task, tokens, samples, chunk_idx):
    import hashlib
    import json
    import subprocess
    import time

    import numpy as np
    from transformers import PreTrainedTokenizerFast

    from bigger_bird.eval import longmemeval as lme
    from bigger_bird.eval import ruler_pieces as rp
    t0, base = time.time(), Path(f"/vol/ruler/{tokens}")
    old = base / "ready"
    if chunk_idx:
        base = base / f"chunk_{chunk_idx}x{samples}"
        if (base / f"{task}.manifest.json").exists():
            raise FileExistsError(f"Won't overwrite {base / task}")
    ready = base / "ready"
    ready.mkdir(parents=True, exist_ok=True)
    # prepare.py divides num_samples across chunks, adds chunk_idx to seed 42,
    # and starts the QA source at the number of preceding samples.
    chunks = chunk_idx + 1
    src = base / task / "validation.jsonl"
    resume = chunk_idx and src.is_file()
    if not resume:
        r = subprocess.run(["python", "prepare.py", "--save_dir", str(base), "--benchmark", "synthetic", "--task", task,
                            "--tokenizer_path", MODEL, "--tokenizer_type", "hf", "--max_seq_length", str(tokens),
                            "--model_template_type", "meta-llama3", "--num_samples", str(samples * chunks),
                            "--chunk_idx", str(chunk_idx), "--chunk_amount", str(chunks), "--random_seed", "42"],
                           cwd="/opt/RULER/scripts/data", capture_output=True, text=True)
        (base / f"{task}.log").write_text(r.stdout[-20000:] + "\n----\n" + r.stderr[-20000:])
        vol.commit()
        if not src.exists():
            raise RuntimeError(f"{task}: {r.stdout[-3000:]} {r.stderr[-3000:]}")
    t_gen = time.time() - t0
    tok = PreTrainedTokenizerFast.from_pretrained(MODEL)
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    out, seen = [], set()
    if chunk_idx:
        for path in old.glob(f"{task}_*.json"):
            seen.add(json.loads(path.read_text())["sha256"])
    for line in open(src):
        d = json.loads(line)
        text = d["input"] + d["answer_prefix"]
        digest = hashlib.sha256(text.encode()).hexdigest()
        stem = f"{task}_{d['index']}"
        if chunk_idx:
            if digest in seen or d["index"] != len(out):
                raise ValueError(f"{task}: duplicate prompt or unexpected index")
            seen.add(digest)
        if resume and (ready / f"{stem}.json").is_file():
            # JSON is written after the arrays. Reuse only the same raw prompt.
            cached = json.loads((ready / f"{stem}.json").read_text())
            assert cached["sha256"] == digest and cached["ruler"] == COMMIT
            assert cached["seed"] == 42 + chunk_idx and cached["outputs"] == d["outputs"]
            with np.load(ready / f"{stem}.npz") as saved:
                assert len(saved["ids"]) == cached["n"]
            out.append({k: cached[k] for k in ("n", "official_length", "idx", "sha256")})
            continue
        enc = tok(text, add_special_tokens=False)
        ids = np.array(enc["input_ids"], dtype=np.uint32)
        ca, cb, q = rp.split_text(task, text)
        a, b = enc.char_to_token(ca), enc.char_to_token(cb)
        assert a is not None and b is not None and 0 < a < b < len(ids), (task, a, b, len(ids))
        assert b - a > 0.9 * len(ids), (task, "context too small", a, b)
        assert len(ids) <= tokens, (task, len(ids))
        ps, small = rp.cut(table[ids], a, b), rp.cut(table[ids], a, b, 64)
        texts = tok.batch_decode([ids[x:y].tolist() for x, y in ps])
        stexts = tok.batch_decode([ids[x:y].tolist() for x, y in small])
        t1 = time.time()
        bm = lme.bm25([lme.words(t) for t in texts], q)
        meta = {"task": task, "idx": d["index"], "tokens": tokens, "n": len(ids), "head": a, "tail": b, "question": q,
                "outputs": d["outputs"], "answer_prefix": d["answer_prefix"], "official_length": d["length"],
                "sha256": digest, "bm25_s": time.time() - t1, "ruler": COMMIT,
                "head_text": text[:ca][-1500:], "tail_text": text[cb:]}
        if chunk_idx:
            meta.update(seed=42 + chunk_idx, chunk_idx=chunk_idx, chunk_size=samples,
                        source_index=chunk_idx * samples + d["index"])
        np.savez(ready / f"{stem}.npz", ids=ids, pieces=ps, small=small, bm25=bm)
        (ready / f"{stem}.json").write_text(json.dumps({**meta, "texts": texts, "small_texts": stexts}))
        if chunk_idx:
            out.append({k: meta[k] for k in ("n", "official_length", "idx", "sha256")})
        else:
            out.append({k: meta[k] for k in ("n", "official_length", "question", "outputs")}
                       | {"pieces": len(ps), "small": len(small), "tail": meta["tail_text"][-300:]})
    if chunk_idx:
        if len(out) != samples:
            raise ValueError(f"{task}: incomplete chunk")
        (base / f"{task}.manifest.json").write_text(json.dumps(out))
    vol.commit()
    return task, round(t_gen), round(time.time() - t0), len(out) if chunk_idx else out


@app.local_entrypoint()
def main(tokens: int, samples: int, tasks: str = "", chunk_idx: int = 0):
    names = tasks.split(",") if tasks else TASKS
    if chunk_idx < 0 or samples <= 0 or not set(names) <= set(TASKS) or len(set(names)) != len(names):
        raise ValueError("Invalid RULER task list, chunk index or sample count")
    fn = make_chunk if chunk_idx else make
    args = [(t, tokens, samples, chunk_idx) if chunk_idx else (t, tokens, samples) for t in names]
    failed = False
    for r in fn.starmap(args, return_exceptions=True, order_outputs=False):
        print(r, flush=True)
        failed |= isinstance(r, BaseException)
    if failed:
        raise RuntimeError("RULER preparation failed; inspect the individual task logs")
