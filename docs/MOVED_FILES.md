# Where files moved

On December 31, 2026 we went from 29 items at the top level of the repository to 10: five folders and a few files. Files kept their names, so you can find any of them with:

```bash
git ls-files | grep NAME
```

## Old and new places

| Before | Now |
|---|---|
| `kernels/`, `eval/`, `patches/`, `configs/`, `config_schema/`, `r1/` | The same names inside `bigger_bird/` |
| `sparse_attn_utils.py` | `bigger_bird/attention/` |
| `modal_rd/app.py`, `model_config.py`, `mlp_chunk.py`, `fp8.py` and other helpers | `bigger_bird/runtime/` |
| `modal_rd/attention.py`, `lean_prefill.py`, `graph_decode.py`, `turbo_kv.py`, `kv_int8.py` | `bigger_bird/attention/` |
| `modal_rd/eval_niah.py`, `niah.py`, `babilong.py`, `longmemeval.py`, `ruler_data.py`, `manifests/` | `bigger_bird/eval/` |
| Other `modal_rd/` studies | `experiments/prefill/`, `search/`, `atlas/` or `dual_memory/` |
| `modal_rd/results/`, `modal_rd/figures/` | The `results/` and `figures/` folder of the study they belong to |
| `modal_rd/BUDGET_RD.md`, `modal_rd/deck/`, `modal_rd/deck_tuesday/` | `docs/` |
| `modal_rd/logs/` | `.local/logs/` (not in Git) |
| `benchmarks/exp_21_*` to `benchmarks/exp_35_*` | `experiments/exp_NN_*/results/` |
| Everything else in `benchmarks/` | `archive/benchmarks/` |
| `benchmark_artifacts/` | `experiments/exp_19_bigger_bird_flash/results/` |
| `experiments/exp_1_*` to `experiments/exp_17_*` | `archive/experiments/` (started by Han) |
| `scripts/fir/exp31_*`, `exp35_*` and other experiment jobs | `experiments/exp_NN_*/scripts/` |
| `scripts/clusters/`, the rest of `scripts/fir/`, `get_*_data.sh`, `setup_trillium_env.sh` | `bigger_bird/runtime/` |
| Other `scripts/`, `viz/`, `dashboard.html`, `report.html`, `run_experiment.py`, `run_llama_tests.py`, `run_long_context_sweep.py` | `archive/` |
| `manuscript/` | `docs/manuscript/` |
| `output/` | `docs/figures/` |
| `COMMANDS.md`, `research-plan*.md` | `docs/`, `docs/history/` |
| `EXP18_CONFIDENCE_GATED_PLAN.md` | `experiments/exp_18_confidence_gated/PLAN.md` |

## Commands that changed

| Before | Now |
|---|---|
| `modal run modal_rd/app.py ...` | `modal run bigger_bird/runtime/app.py ...` |
| `python -m modal_rd.eval_niah` | `python -m bigger_bird.eval.eval_niah` |
| `python run_experiment.py ...` | `python archive/run_experiment.py ...` |
| `from kernels...`, `from eval...`, `from patches...` | `from bigger_bird.kernels...`, and so on |
| `sbatch scripts/fir/exp31_stack.sbatch` | `sbatch experiments/exp_31_fast_spec/scripts/exp31_stack.sbatch` |

Old `python -m modal_rd.NAME` commands still work through a small file, `modal_rd.py`. Use the new names in new code.

## If you have an open branch

Merge `main` into it. Git follows the renames, so your edits to moved files carry over. Then check two things:

- **New files you added in an old folder.** Git moves them to its best guess and reports a `file location` conflict. Check the place, move the file if it is wrong, then `git add` it. New files from `modal_rd/` land in `experiments/prefill/`, which may not be the right study.
- **New imports and paths you wrote.** Update them using the tables above.

You may also see `directory rename split` messages about old code snapshots. You can ignore those.

## If you have an existing checkout

Git only moves files it tracks. Prompt caches, downloaded data, logs and Slurm output stay in the old folders.

- If a script cannot find its cache, move the file from `benchmarks/exp_NN_*/` to `experiments/exp_NN_*/results/`.
- Exp 31 keys its saved prefills on the source code, so each one is rebuilt the first time you run it again.
- Old folders that hold only `__pycache__` can be deleted.

## Which folder does my code go in?

If more than one study uses it, `bigger_bird/`. Otherwise, its study's folder in `experiments/`. Small scores and plots go in that study's `results/`. Weights, raw dumps and logs stay out of Git.
