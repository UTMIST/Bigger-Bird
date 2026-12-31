"""Check the cached BABILong prompts' questions (CPU): the cache's stored question against the one `Item.babilong` now
reads from the text after the context, and that against the bAbI sample's own question.

  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module experiments.prefill.bl_qcheck --args "--tokens 1048576,4194304"
"""
import argparse
import json

from bigger_bird.eval import babilong as bl
from bigger_bird.eval import ruler_pieces as rp
from experiments.search.attn_hop import Item


def main():
    from bigger_bird.eval.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="1048576,4194304")
    a = p.parse_args()
    tok = load_tokenizer()
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    bad = ok = 0
    for tokens in a.tokens.split(","):
        for f in sorted((Item.CACHE / tokens).glob("*.json")):
            qa, idx = f.stem.split("_")
            old = json.loads(f.read_text())["question"]
            it = Item.babilong(tok, table, qa, int(idx), int(tokens))
            want = bl._samples(qa)[int(idx)]["question"].strip()
            if it.question != want:
                raise SystemExit(f"{f}: read {it.question!r}, sample has {want!r}")
            ok += old == want
            bad += old != want
            print(f"{tokens} {f.stem}: {'ok ' if old == want else 'BAD'} stored {len(old)} chars -> {it.question!r}",
                  flush=True)
    print(f"stored questions: {ok} right, {bad} wrong; every prompt now reads its sample's question", flush=True)


if __name__ == "__main__":
    main()
