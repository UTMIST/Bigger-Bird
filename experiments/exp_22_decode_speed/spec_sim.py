"""Offline acceptance of model-free speculative decoding on logged greedy generations (CPU only, no model).

Greedy speculative decoding is lossless: a step feeds the current token plus a draft of up to `gamma` tokens, the
model's argmax at each position is checked against the draft, and the step emits the accepted prefix plus one more
token (the model's own next token). With the greedy output already known, the number of steps is exact for any
drafter that only looks at prompt + generated tokens. Prompts are rebuilt exactly as exp 21 `eval_decode --mode long`
did (token count checked against the log).

Drafters:
  pld     prompt lookup: longest suffix (<= max_ngram tokens) of the context that occurred before; copy what followed
          its most recent occurrence.
  suffix  SuffixDecoding-style: longest matching suffix (up to 32 tokens), then extend the draft token by token with
          the most frequent continuation among the matching occurrences (ties: most recent).

  BB_MODEL=nemotron python -m experiments.exp_22_decode_speed.spec_sim experiments/exp_21_kascade/results/phase4/nemotron_graph_long_128k.json
"""
import argparse
import json
from collections import defaultdict


class Index:
    """Positions of every n-gram (n = 1..max_n) in a growing token list."""

    def __init__(self, max_n):
        self.max_n, self.toks, self.pos = max_n, [], defaultdict(list)

    def append(self, t):
        self.toks.append(t)
        end = len(self.toks)
        for n in range(1, self.max_n + 1):
            if end - n < 0:
                break
            self.pos[tuple(self.toks[end - n:end])].append(end)       # position just after the n-gram

    def matches(self, n):
        """Ends of earlier occurrences of the last n tokens (excluding the current suffix itself)."""
        if len(self.toks) < n:
            return []
        occ = self.pos.get(tuple(self.toks[-n:]), [])
        return occ[:-1] if occ and occ[-1] == len(self.toks) else occ


def draft_pld(ix, gamma, min_n=1):
    for n in range(ix.max_n, min_n - 1, -1):
        occ = ix.matches(n)
        if occ:
            e = occ[-1]
            return ix.toks[e:e + gamma]
    return []


def draft_suffix(ix, gamma, min_n=1, cap=256):
    for n in range(ix.max_n, min_n - 1, -1):
        occ = ix.matches(n)
        if occ:
            break
    else:
        return []
    live = occ[-cap:]
    out = []
    for j in range(gamma):
        counts, last = defaultdict(int), {}
        for k, e in enumerate(live):
            if e + j < len(ix.toks):
                t = ix.toks[e + j]
                counts[t] += 1
                last[t] = k
        if not counts:
            break
        t = max(counts, key=lambda x: (counts[x], last[x]))
        out.append(t)
        live = [e for e in live if e + j < len(ix.toks) and ix.toks[e + j] == t]
    return out


def simulate(prompt, gen, gamma, drafter, max_n):
    """Steps a greedy speculative decoder needs to emit `gen` after `prompt` (first token comes from prefill)."""
    ix = Index(max_n)
    for t in prompt:
        ix.append(t)
    ix.append(gen[0])
    i, steps, accepted = 1, 0, 0
    while i < len(gen):
        d = drafter(ix, gamma) if gamma else []
        a = 0
        while a < len(d) and i + a < len(gen) and d[a] == gen[i + a]:
            a += 1
        emit = min(a + 1, len(gen) - i)
        for t in gen[i:i + emit]:
            ix.append(t)
        i += emit
        steps += 1
        accepted += a
    return steps, accepted


def load_runs(path):
    """[(prompt ids, generated ids)] for every run of every arm in an exp 21 `--mode long` result file."""
    from experiments.exp_21_kascade.common import load_tok
    from experiments.exp_21_kascade.eval_decode import LONG_ASK
    from bigger_bird.eval.niah import prepare_task
    d = json.load(open(path))
    tok = load_tok()
    rows, _ = prepare_task(tok, d["task"], d["bytes"], len(d["manifest"]),
                           start=d["manifest"][0]["idx"])
    by_idx = {r["idx"]: r for r in rows}
    out = []
    for arm in d["arms"]:
        for run in arm["runs"]:
            row = by_idx[run["idx"]]
            text = row["text"].replace("? The answer is:", "?" + LONG_ASK, 1)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) != run["tokens"]:
                raise RuntimeError(f"prompt {run['idx']}: {len(ids)} tokens, log says {run['tokens']}")
            out.append((arm["spec"], ids, run["generated_ids"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--gammas", default="3,5,7,15")
    p.add_argument("--max-n", type=int, default=8)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    res = []
    for f in a.files:
        runs = load_runs(f)
        gen_total = sum(len(g) - 1 for _, _, g in runs)
        for name, fn in (("pld", draft_pld), ("suffix", draft_suffix)):
            for gamma in map(int, a.gammas.split(",")):
                steps = acc = 0
                for _, ids, gen in runs:
                    s, c = simulate(ids, gen, gamma, fn, a.max_n)
                    steps += s
                    acc += c
                r = {"file": f, "drafter": name, "gamma": gamma, "runs": len(runs), "tokens": gen_total,
                     "steps": steps, "tokens_per_step": gen_total / steps}
                res.append(r)
                print(f"{f.split('/')[-1]:45s} {name:6s} gamma={gamma:2d}  {gen_total} tokens in {steps} steps: "
                      f"{gen_total / steps:.2f} tokens/step", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
