# Bigger Bird

A UTMIST research project. **Our goal is to remove the quadratic cost of self-attention.**

A standard transformer compares every token with every earlier token, so twice the text takes four times the work: O(n²). We want the cost to grow linearly, O(n), without losing accuracy. Then an 8-billion-parameter model can answer from millions of tokens on one GPU.

![Time per prompt from 128K to 4M tokens. Full attention reaches 3,630 seconds, Bigger Bird v3 123 seconds, Search + Re-read 9.5 seconds.](docs/figures/report/scaling.png)

We have two methods. Both use a frozen model, with no training.

- **Search + Re-read, the main method we are pursuing.** Search picks 16,384 tokens, the model's own attention narrows them to 2,048, and the model answers from those. It reads the same number of tokens at any length. On the official BABILong test it gets 57.6% right at 1M tokens, where the same model family with full attention gets 22.8%.
- **Bigger Bird v3, our sparse attention.** The model still reads the whole prompt, but each token is compared with 16,960 others instead of all earlier ones. Whether it goes in the paper is still open.

**Catching up? Read the [team report](docs/RESEARCH_STATUS.md).** It compares our methods with the baselines, and says how sure we are, what failed and what comes next.

## Where things are

| Folder | What is inside |
|---|---|
| [`experiments/`](experiments/README.md) | One folder per study, with its scripts, notes and results |
| `bigger_bird/` | Code that several studies share: attention, GPU kernels, benchmarks, Modal and cluster launchers |
| `tests/` | Tests |
| `docs/` | [Team report](docs/RESEARCH_STATUS.md), [research log](docs/BUDGET_RD.md), [paper drafts](docs/manuscript), slides and figures |
| [`archive/`](archive/README.md) | Retired experiments 1–17 and the old dashboard |

**One rule:** if more than one study uses it, it goes in `bigger_bird/`. Otherwise it stays in its study's folder.

This layout is new. If a path you know is gone, check [where files moved](docs/MOVED_FILES.md).

## Set up

```bash
git clone https://github.com/UTMIST/Bigger-Bird.git
cd Bigger-Bird
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
```

This is enough to check stored results and run the CPU tests. The GPU kernels need Linux, an NVIDIA GPU and [Triton](https://github.com/triton-lang/triton).

## Run something

Run every command from the repository root.

**No GPU, about 10 seconds:**

```bash
python -m experiments.dual_memory.stage_u_report     # recompute the 4M-token scores from saved answers
python -m pytest -q tests/test_atlas.py tests/test_atlas_t.py tests/test_dual_memory.py tests/test_hybrid.py
```

**On a Modal GPU** (ask for an invite to the team workspace first):

```bash
pip install modal && modal setup                           # once
export MODAL_ENVIRONMENT=bigger-bird BB_MODEL=nemotron4m   # our shared volume already has this model
modal run bigger_bird/runtime/app.py --module experiments.prefill.selfcheck
```

Without `MODAL_ENVIRONMENT`, Modal uses another environment, where our models are missing. To add a model to the volume, set `BB_MODEL` and run `modal run bigger_bird/runtime/app.py::download`.

**On a cluster:** start with the [cluster notes](bigger_bird/runtime/clusters/README.md) or [`setup_trillium_env.sh`](bigger_bird/runtime/setup_trillium_env.sh), then run the same modules with `python -m`.

Each study's README has its own commands.

## Add an experiment

```text
experiments/exp_37_short_name/      36 is taken by the sparse LoRA proposal
├── README.md                       question, how to run it, what we found
├── run.py                          python -m experiments.exp_37_short_name.run
└── results/                        small scores and plots only
```

Then add one row to the [experiment index](experiments/README.md). Keep weights, raw dumps and logs out of Git. `.local/` is ignored, so use that.

## Good to know

- This repository is public. Never commit keys or private data.
- Below about 16K tokens, Bigger Bird v3 is the same as full attention. Short benchmarks say nothing about it.
- In the old RULER runs (experiments 0–17), `--seq` counts characters, not tokens. Their "128K" is about 36K tokens.
- Compare speed only on the same GPU type, with the same prompts and stopping rule.
- Do not write logs inside the repository while `modal run` is building. It aborts the build. `.local/logs/` is safe.
- [`AGENTS.md`](AGENTS.md) holds the detailed running notes.

## Team

University of Toronto Machine Intelligence Student Team (UTMIST).

- **Leads:** Derek Chen, Han Fang
- **Advisor:** Isaac
- **Developers:** Adrian, Brian, Jerry, Karma, Mohamad, Ryan, Thomas
