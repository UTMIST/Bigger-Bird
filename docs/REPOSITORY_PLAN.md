# Bigger Bird repository cleanup

**Start in `experiments/` to run a study. Open `bigger_bird/` to change code shared by several studies.** The root README should link to each active study by topic.

## Proposed layout

```text
Bigger-Bird/
├── bigger_bird/    Shared models, attention, kernels, evaluation and compute helpers
├── experiments/    One folder per study, including its instructions and results
├── tests/          Shared tests and checks across studies
├── docs/           Research reports, paper, figures and demos
├── archive/        Retired experiments and legacy dashboards
└── README.md       Start here
```

This is a proposal. The current paths still work. Root dependency files and Git configuration stay in place.

### Example for a new study

```text
experiments/exp_36_sparse_lora/
├── README.md       What it tests, how to run it and what we found
├── run.py          Entry point
├── config.yaml     Reproducible defaults
└── results/        Small scores, plots and references to larger runs
```

Use the same command pattern for every new study. For the proposed LoRA pilot it would be `python -m experiments.exp_36_sparse_lora.run` from the repository root.

Keep each study’s launch scripts beside its runner. Add files such as `train.py` only when needed. Move a component into `bigger_bird/` when a second study uses it. Leave weights and raw job dumps in persistent storage.

### Where existing work goes

| Current location | Proposed home |
|---|---|
| Shared parts of `modal_rd/`, `patches/`, `r1/`, `kernels/` and `eval/` | `bigger_bird/`, with `kernels/` and `eval/` inside it |
| Shared Modal and Slurm helpers in `modal_rd/` and `scripts/` | `bigger_bird/runtime/`, with cloud dependencies loaded only on demand |
| Stage runners, configs, scores and charts spread across `modal_rd/`, `benchmarks/` and `output/` | Their study under `experiments/`. For example, keep the Stage U runner, scoring script and 4M pilot records together. |
| Existing numbered experiments | Keep their names. Group related A–U studies by research question and retain stage labels in their README files. |
| Project-wide reports, `manuscript/`, slides and demos | `docs/`, preserving the paper’s relative asset paths |
| Retired studies | `archive/experiments/`, starting with Han’s 1–17 move |

The final layout retires `modal_rd/`. During migration, keep the old commands working through forwarding modules.

## Before

Snapshot of `origin/main` at `dac2dd2` with this research branch overlaid.
The public main branch alone lacks the additional research reports and `output/`.

```text
Bigger-Bird/
├── experiments/
│   ├── exp_0_baseline/
│   ├── exp_1_…/ through exp_17_…/
│   ├── exp_18_…/ through exp_35_…/
│   └── exp_data_train_configs/
├── modal_rd/                  # runners, model code, reports and launch scripts together
│   ├── deck/   deck_tuesday/
│   ├── figures/
│   ├── manifests/
│   └── results/
├── kernels/   patches/   r1/
├── eval/   config_schema/   configs/   scripts/   tests/
├── benchmark_artifacts/   benchmarks/   viz/
├── manuscript/   output/   docs/   .vscode/
├── README.md   AGENTS.md   COMMANDS.md   research-plan*.md
├── EXP18_CONFIDENCE_GATED_PLAN.md   requirements*.txt
├── run_*.py   sparse_attn_utils.py
└── dashboard.html   report.html   report_data.js
```

[Han’s change](https://github.com/UTMIST/Bigger-Bird/commit/97f190dc28e30d43fedae4e087ad370de3f3e7fe)
is on `origin/reorganization`. It moves 70 files for experiments 1–17 into
`archive/experiments/`, moves the command guide to `docs/`, and puts the two old
research plans under `docs/history/`. It retains the dense baseline, 18–35,
and the shared training configs. It also updates several imports. These changes
are absent from `dac2dd2`.

## Migration checklist

<details>
<summary>Archive fixes, merge order and verification</summary>


1. **Han’s archive.** At `97f190d`, a static scan finds 69 references to
   pre-move experiment paths in 11 Python files. The RULER registry in
   `eval/ruler_llama/run_generative.py` resolves strings via
   `importlib.import_module`. The same problem affects
   `eval/lra_llama/{lra_llama_model,run_generative_text,run_generative_listops}.py`.
   Fix these registries, both runners in archived experiments 10 and 13,
   `run_llama.py` in 14, `benchmarks/complexity_verify.py`, and
   `tests/test_causal_sparse_attention.py`. Keep paths to the shared
   `experiments.exp_data_train_configs` unchanged. Check each registry entry
   resolves to the same model. Add a test for loading 0, 1, 13 and 17.
2. **Preserve audit coverage.** `scripts/build_dashboard.py` currently scans
   only `ROOT / "experiments"` for `model_llama.py`. Scan the archive too.
   Compare audited experiment IDs before and after the move. A green status
   with missing models would hide regressions. Confirm Exp 0 remains the only
   permitted dense baseline in that audit. Run the import and dashboard checks
   in a clean checkout, then check the deck and manuscript paths.
3. **Thomas’s research series.** Merge the implementation and compact evidence
   together. It can be reviewed against `dac2dd2` independently of the archive.
   Keep the older 37-prompt samples separate from Stage U. Run the
   [offline checks](RESEARCH_STATUS.md#offline-checks) without any local exports
   mounted. Keep the top-level guide short and point to the reports.
4. **Start the training pilot in parallel.** The next free number on both
   inspected branches is 36. Coordinate before creating it. Keep the proposed
   block router and its training backends isolated from the inference kernels.
   A directory name does not reserve a number on another branch.
5. **Separate docs and artifacts, then move code incrementally.** Inventory
   `benchmarks/` first. Its 2,573 tracked files on main include active decode
   measurements. Move only retired inputs with a recorded old-to-new map.
   Consolidate `viz/`, `benchmark_artifacts/`, and generated pages after
   checking callers. Keep weights, large arrays, raw histories, videos and
   job dumps in persistent storage. Save run IDs, hashes and small scores in Git.
6. **Retire the old package last.** Move one family per change. Preserve old
   module paths with forwarding entry points, update imports, source-hash
   lists, image mounts and launch commands, and compare an offline report
   before removing wrappers. Changing paths changes recorded source hashes.
   Always keep the original commit reachable for historical reproduction.

### Check Han’s branch without switching checkouts

```sh
git diff --stat origin/main...origin/reorganization
git grep -nE '(^|[^./])experiments[./]exp_([1-9]|1[0-7])_' origin/reorganization -- '*.py'
git grep -n 'ROOT / "experiments"' origin/reorganization -- scripts/build_dashboard.py
```

The second command identifies candidate stale paths. Review hits in context
before editing. After the archive lands, rerun on `HEAD` and include the
evaluation imports in CI. Avoid a single repository-wide rename while the
training and inference branches are active.

</details>
