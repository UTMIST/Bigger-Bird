"""Short real-model check of eval_facts.py --landmark on one RTX 3080 (8B in NF4, ~32K-token prompts).

Loads the model once and runs eval_facts' turbo arm dense, then with landmark configs, on the same prompts.
  SCRATCH=~/scratch python -m experiments.exp_24_landmark_sparse.sanity_3080 --bytes 150000 --n 4
"""
import argparse
import json

from experiments.exp_21_kascade import eval_facts
from experiments.exp_21_kascade.common import MODEL, load_model, load_tok

ARMS = {
    "dense": None,
    "lm_b2048_w1024": {"budget": 2048, "window": 1024},
    "lm_b1024_w256": {"budget": 1024, "window": 256},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bytes", type=int, default=150000)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    a = p.parse_args()
    loaded = (load_tok(MODEL), load_model())
    for name in a.arms:
        argv = ["--arm", "turbo", "--bytes", str(a.bytes), "--start", "5", "--n", str(a.n), "--long-n", "0",
                "--tag", f"sanity3080_{a.bytes}_{name}"]
        if ARMS[name] is not None:
            argv += ["--landmark", json.dumps(ARMS[name])]
        print(f"=== {name}: {' '.join(argv)}", flush=True)
        eval_facts.main(argv, loaded=loaded)


if __name__ == "__main__":
    main()
