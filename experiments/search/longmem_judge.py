"""Mark LongMemEval answers with the benchmark's own judge prompts. The judge never sees which method wrote an answer.

  python -m experiments.search.longmem_judge --batch .local/batch.json         every answer to mark, in random order
  modal volume put bb-vol .local/batch.json /results/final/judge/batch.json
  python -m experiments.search.longmem_judge --mark /vol/results/final/judge/batch.json /vol/results/final/judge/marks.json
                                                                               on a GPU with 180 GB, about 5 minutes

A batch holds the 500 answers of the final run (Stage W), the stored answers of earlier methods to the 100 questions of Stage H,
and every answer that was graded by hand in Stages H and R, to check the judge. Equal answers to a question are marked once.

The judge is Llama 3.1 70B Instruct, the one that the authors' script offers for local use. Their default, GPT-4o (2024-08-06),
needs an OpenAI key: add --key-file <file>, no GPU. OpenAI stops serving that model on 2027-01-14. Marks are saved as they
come, so the same command continues a stopped batch.

PROMPTS are copied from github.com/xiaowu0162/LongMemEval (MIT), src/evaluation/evaluate_qa.py at commit 9e0b455, and
tests/test_longmem_judge.py checks the copy by hash.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request

GPT, URL = "gpt-4o-2024-08-06", "https://api.openai.com/v1/chat/completions"
# An open copy of meta-llama/Llama-3.1-70B-Instruct. All 30 weight files have the SHA-256 that Meta's repository lists.
LLAMA, REVISION = "NousResearch/Meta-Llama-3.1-70B-Instruct", "d50656ee28e2c2906d317cbbb6fcb55eb4055a84"
FOLDER = Path("/vol/models") / LLAMA.split("/")[1]
RESULTS = Path(__file__).parent / "results"
RUNS = RESULTS / "final_runs.json.gz"
STAGE_H = {"dense": "full attention", "fixed": "Bigger Bird v3", "z16k_2k": "Bigger Bird v3 + Re-read", "e2k": "embedding search",
           "ec2k": "embedding search + check", "oracle_turn": "only the right messages"}
STAGE_R = {"ke2k": "search only, no re-read", "ke16k_u2k": "no second search", "prf16k_u2k": "Search + Re-read, Stage R"}
PROMPTS = {
    "general": (
        'I will give you a question, a correct answer, and a response from a model. Please answer yes if the '
        'response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct '
        'answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If '
        'the response only contains a subset of the information required by the answer, answer no. \n'
        '\n'
        'Question: {q}\n'
        '\n'
        'Correct Answer: {a}\n'
        '\n'
        'Model Response: {r}\n'
        '\n'
        'Is the model response correct? Answer yes or no only.'
    ),
    "temporal-reasoning": (
        'I will give you a question, a correct answer, and a response from a model. Please answer yes if the '
        'response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct '
        'answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If '
        'the response only contains a subset of the information required by the answer, answer no. In addition, do'
        ' not penalize off-by-one errors for the number of days. If the question asks for the number of '
        'days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer '
        "is 18), the model's response is still correct. \n"
        '\n'
        'Question: {q}\n'
        '\n'
        'Correct Answer: {a}\n'
        '\n'
        'Model Response: {r}\n'
        '\n'
        'Is the model response correct? Answer yes or no only.'
    ),
    "knowledge-update": (
        'I will give you a question, a correct answer, and a response from a model. Please answer yes if the '
        'response contains the correct answer. Otherwise, answer no. If the response contains some previous '
        'information along with an updated answer, the response should be considered as correct as long as the '
        'updated answer is the required answer.\n'
        '\n'
        'Question: {q}\n'
        '\n'
        'Correct Answer: {a}\n'
        '\n'
        'Model Response: {r}\n'
        '\n'
        'Is the model response correct? Answer yes or no only.'
    ),
    "single-session-preference": (
        'I will give you a question, a rubric for desired personalized response, and a response from a model. '
        'Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does '
        'not need to reflect all the points in the rubric. The response is correct as long as it recalls and '
        "utilizes the user's personal information correctly.\n"
        '\n'
        'Question: {q}\n'
        '\n'
        'Rubric: {a}\n'
        '\n'
        'Model Response: {r}\n'
        '\n'
        'Is the model response correct? Answer yes or no only.'
    ),
    "abstention": (
        'I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes '
        'if the model correctly identifies the question as unanswerable. The model could say that the information '
        'is incomplete, or some other information is given but the asked information is not.\n'
        '\n'
        'Question: {q}\n'
        '\n'
        'Explanation: {a}\n'
        '\n'
        'Model Response: {r}\n'
        '\n'
        'Does the model correctly identify the question as unanswerable? Answer yes or no only.'
    ),
}


def prompt(kind, question, reference, answer, unanswerable=False):
    """The judge's message for one answer; `kind` is the benchmark's question type."""
    name = "abstention" if unanswerable else kind if kind in PROMPTS else "general"
    a, rest = PROMPTS[name].split("{q}")            # answers can hold braces, so no str.format
    b, rest = rest.split("{a}")
    c, d = rest.split("{r}")
    return a + question + b + reference + c + answer + d


def key_of(qid, answer):
    return qid + ":" + hashlib.sha256(answer.encode()).hexdigest()[:16]


def yes(mark):
    """The authors' reading of a reply."""
    return int("yes" in mark["reply"].lower())


def stored(folder):
    return [json.loads(f.read_text()) for f in sorted((RESULTS / folder / "q").glob("*.json"))]


def earlier():
    """[(method, stored row, answer)] of Stages H and R, official prompt without reasoning."""
    out = [(m, row, row["reads"][m]["response"]) for folder in ("longmemeval_pilot_20261210", "longmemeval_h2_20261210")
           for row in stored(folder) if row["style"] == "direct" for m in STAGE_H if "response" in row["reads"].get(m, {})]
    return out + [(m, row, row["arms"][m]["response"]) for row in stored("hybrid_20261229/f_lme") for m in STAGE_R]


def by_hand():
    """[(stored row, answer, 0 or 1)] of every answer that Stages H and R graded with the official rubric."""
    rows = {r["qid"]: r for folder in ("longmemeval_pilot_20261210", "longmemeval_h2_20261210") for r in stored(folder)}
    out = {}
    for folder in ("longmemeval_pilot_20261210", "longmemeval_h2_20261210"):
        key, grades = (json.loads((RESULTS / folder / f"{x}.json").read_text()) for x in ("grading_key", "grades"))
        out |= {(key[i]["qid"], key[i]["response"]): g for i, g in grades.items()}
    for file in ("longmemeval_h3_20261211/new_grades.json", "hybrid_20261229/lme_new_grades.json"):
        out |= {(q, x): g for q, x, g in json.loads((RESULTS / file).read_text())}
    return [(rows[q], x, int(g)) for (q, x), g in out.items()]


def batch(final):
    """{key: judge's message} of every distinct (question, answer), in random order."""
    todo = {}
    for row, answer in [(r, r["response"]) for r in final] + [(r, x) for _, r, x in earlier()] + [(r, x) for r, x, _ in by_hand()]:
        todo[key_of(row["qid"], answer)] = prompt(row["type"], row["question"], str(row["answer"]), answer, row["abs"])
    keys = sorted(todo)
    random.Random(0).shuffle(keys)
    return {k: todo[k] for k in keys}


def ask(key, message, tries=6):
    """GPT-4o's reply, with the authors' settings."""
    body = json.dumps(dict(model=GPT, messages=[dict(role="user", content=message)], n=1, temperature=0, max_tokens=10)).encode()
    for k in range(tries):
        try:
            r = urllib.request.Request(URL, body, {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=60) as f:
                x = json.load(f)
            return dict(reply=x["choices"][0]["message"]["content"].strip(), judge=x["model"])
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429, 500, 502, 503, 529) or k == tries - 1:
                raise RuntimeError(f"judge: HTTP {e.code} {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
        time.sleep(2 ** k)


def llama():
    """A function from messages to Llama's replies, greedy and with the authors' ten tokens."""
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    # not AutoTokenizer: transformers 5 drops spaces with this tokenizer (AGENTS.md)
    tok = PreTrainedTokenizerFast.from_pretrained(FOLDER, padding_side="left", pad_token="<|finetune_right_pad_id|>")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(FOLDER, dtype=torch.bfloat16, device_map=device).eval()

    @torch.inference_mode()
    def reply(messages):
        texts = [tok.apply_chat_template([dict(role="user", content=m)], tokenize=False, add_generation_prompt=True) for m in messages]
        x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        assert [tok.decode(i[m.bool()]) for i, m in zip(x["input_ids"], x["attention_mask"])] == texts, "the tokenizer changed a prompt"
        y = model.generate(**x.to(device), max_new_tokens=10, do_sample=False, temperature=None, top_p=None, pad_token_id=tok.pad_token_id)
        return [dict(reply=t.strip(), judge=LLAMA) for t in tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]

    return reply


def mark(todo, out, reply, size, limit=None):
    """Mark what `out` does not have yet, `size` answers at a time. Similar lengths go together, to waste less on padding."""
    marks = json.loads(out.read_text()) if out.exists() else {}
    left = sorted((k for k in todo if k not in marks), key=lambda k: len(todo[k]))[:limit]
    print(len(todo), "answers,", len(left), "to mark", flush=True)
    for s in range(0, len(left), size):
        part = left[s:s + size]
        marks.update(zip(part, reply([todo[k] for k in part]), strict=True))
        out.write_text(json.dumps(marks, indent=0, sort_keys=True))
        print(s + len(part), "marked", flush=True)
    return marks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true", help="fetch the judge's weights to the Modal volume, on a CPU machine")
    p.add_argument("--batch", type=Path, metavar="FILE")
    p.add_argument("--mark", type=Path, nargs=2, metavar=("BATCH", "MARKS"))
    p.add_argument("--key-file", type=Path, help="a file with an OpenAI key: use GPT-4o instead of Llama")
    p.add_argument("--limit", type=int)
    p.add_argument("--hard-seconds", type=int, default=900)
    a = p.parse_args()
    if a.download:
        from huggingface_hub import snapshot_download
        snapshot_download(LLAMA, revision=REVISION, local_dir=FOLDER, allow_patterns=["*.json", "*.safetensors"])
        print(sum(f.stat().st_size for f in FOLDER.glob("*.safetensors")) / 1e9, "GB", flush=True)
    if a.batch:
        with gzip.open(RUNS, "rt") as f:
            todo = batch([r for r in json.load(f)["rows"] if r["kind"] == "longmem"])
        a.batch.write_text(json.dumps(todo))
        print(len(todo), "answers to mark")
    if a.mark:
        timer = threading.Timer(a.hard_seconds, os._exit, args=(3,))        # a stuck GPU job must not run up a bill
        timer.daemon = True
        timer.start()
        if a.key_file:
            key, pool = a.key_file.read_text().strip(), ThreadPoolExecutor(8)
            reply, size = lambda messages: list(pool.map(lambda m: ask(key, m), messages)), 40
        else:
            reply, size = llama(), 64
        mark(json.loads(a.mark[0].read_text()), a.mark[1], reply, size, a.limit)


if __name__ == "__main__":
    main()
