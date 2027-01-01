"""Exp 31: DEV facts-chat trajectories for the hit-gated suffix round (HANDOFF 0000L), eval_facts-style but disjoint
from the eval_facts test set.

eval_facts plants 4 facts in multikey_1 haystacks and asks for each in a chat ("What is the access code for the blue
locker?" -> a sentence restating the planted fact). Here:
  documents: exp 33's eval v2 DEV-half documents (per length, even load-order slots: pg19 #1, govreport, code; the
             same split lookup_gate_sim fits on), not multikey_1 haystacks;
  facts:     DEV_TEMPLATES (other objects, other sentences, other digits seed); tests/test_exp31_facts_dev.py checks
             they share no object word or sentence frame with eval_facts.TEMPLATES;
  turns:     one question per conversation (rewind to the shared prefill), up to --max-new tokens.
Trajectories are exp 33 gen_data.run_doc's (fed / pred / EAGLE-3 taps / segs / prompt_ids), so
dyn_tree collect + lookup_gate_sim --facts score them exactly like the eval v2 traces.

  python -m experiments.exp_31_fast_spec.facts_dev --lengths 1048576 --out DIR
"""
import argparse
import json
import random
import time
from pathlib import Path

FRUITS = ["mango", "papaya", "quince", "apricot", "lychee", "guava", "kumquat", "persimmon", "tangerine", "fig"]
CITIES = ["Oslo", "Lisbon", "Quito", "Hanoi", "Nairobi", "Tbilisi", "Lima", "Perth", "Riga", "Accra"]
METALS = ["cobalt", "nickel", "tungsten", "bismuth", "zinc", "copper", "titanium", "chromium", "indium", "tin"]
TOOLS = ["cello", "oboe", "banjo", "harp", "tuba", "viola", "sitar", "bassoon", "ukulele", "marimba"]
DEV_TEMPLATES = [
    (FRUITS, "The shipment number for the {} pallet is {}.", "What is the shipment number for the {} pallet?"),
    (CITIES, "The extension number of the {} desk is {}.", "What is the extension number of the {} desk?"),
    (METALS, "The combination of the {} padlock is {}.", "What is the combination of the {} padlock?"),
    (TOOLS, "The tracking code for the {} case is {}.", "What is the tracking code for the {} case?"),
]
DEV_DEPTHS = (0.2, 0.4, 0.6, 0.85)


def plant(tok, doc_ids, idx):
    """Insert one fact per DEV template at DEV_DEPTHS of the document (token positions; a newline on each side).
    Returns (ids, [(question, answer number)])."""
    rng = random.Random(9100 + idx)
    ids = list(doc_ids)
    facts = []
    for (words, fact, q), depth in sorted(zip(DEV_TEMPLATES, DEV_DEPTHS), key=lambda x: -x[1]):
        w = rng.choice(words)
        num = str(rng.randrange(10 ** 5, 10 ** 7))
        sent = tok("\n" + fact.format(w, num) + "\n", add_special_tokens=False)["input_ids"]
        at = int(len(ids) * depth)
        ids[at:at] = sent
        facts.append((q.format(w), num))
    return ids, facts[::-1]


def dev_docs(tasks, L):
    """Even load-order slots of length L (dyn_tree.split_trajs / lookup_gate_sim: the dev half)."""
    return [t for i, t in enumerate([t for t in tasks if t.target_len == L]) if i % 2 == 0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[1048576])
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--read-kernel", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from experiments.exp_33_long_drafter import data as D
    from experiments.exp_33_long_drafter.gen_data import TAIL, ShardWriter, ids_of, run_doc
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8
    t0 = time.time()
    tok = load_tok()
    model = load_model()
    install_fp8(model)
    parts = D.chat_template_parts(tok)
    pre_t, suf_t, _, _ = parts
    pre_ids, suf_ids, sep = ids_of(tok, pre_t), ids_of(tok, suf_t), ids_of(tok, "\n\n")
    tasks = D.eval_plan_v2(tok, max_len=max(a.lengths))
    from experiments.exp_31_fast_spec.bench_honest import check_six_docs
    check_six_docs({L: sum(t.target_len == L for t in tasks) for L in a.lengths}, "facts_dev", a.lengths)
    writer = ShardWriter(a.out, "evalfdev", per_shard=8)
    args = argparse.Namespace(read_kernel=a.read_kernel, topk=0, extra_taps="")
    log = {"args": vars(a), "docs": []}
    rd_on = False
    for L in a.lengths:
        for di, t in enumerate(dev_docs(tasks, L)):
            ids, facts = plant(tok, t.doc_ids, di)
            body = pre_ids + ids
            cut = max(1, len(body) - TAIL)
            pre, tail = body[:cut], body[cut:]
            if len(pre) > 140000 and not rd_on:
                rd.install(model, "vs", **PREFILL_ATTN)
                rd_on = True
            convs = [[(tail + sep + ids_of(tok, q) + suf_ids, a.max_new)] for q, _ in facts]
            meta = {"source": t.source, "L": L, "doc_tokens": len(ids), "names": t.doc_names[:4], "facts": facts}
            ps, logs = run_doc(model, tok, parts, pre, convs, args, meta, writer, (), keep_prompt=True)
            log["docs"].append({**meta, "prefill_s": round(ps, 1), "logs": logs})
            print(f"[{(time.time() - t0) / 60:5.1f} min] {t.source} L={L} prefill={ps:.1f}s "
                  f"gen={[x['gen'] for x in logs]}", flush=True)
            torch.cuda.empty_cache()
    writer.flush()
    Path(a.out, "evalfdev_log.json").write_text(json.dumps(log, indent=1))
    print(f"done: {writer.n_traj} trajectories, {writer.n_gen} generated tokens, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
