# Bigger Bird repository cleanup

**Decision requested** — let Han land the archive first, after fixing the paths below. Keep the inference, decoding and proposed training work independently runnable. The trees show directories. Braces group names for readability. Nothing in this proposal moves files.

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

## Proposed destination

```text
Bigger-Bird/
├── README.md   AGENTS.md   requirements*.txt
├── docs/
│   ├── RESEARCH_STATUS.md   REPOSITORY_PLAN.md   COMMANDS.md
│   ├── research/             # A–U journal, Atlas reports and training decisions
│   └── history/              # older plans, legacy README sections
├── experiments/
│   ├── exp_0_baseline/       # retained dense comparator
│   ├── exp_18_…/ through exp_35_…/
│   ├── exp_36_sparse_lora/   # proposed, no implementation here
│   └── exp_data_train_configs/
├── modal_rd/                 # preserve python -m modal_rd.… entry points
│   ├── prefill/              # model patch, memory and routing
│   ├── retrieval/            # search, rereading, Atlas, count tool
│   ├── evaluation/           # task adapters and scoring
│   ├── runtime/              # checkpoint and compute helpers
│   ├── manifests/
│   └── results/              # compact, versioned evidence and provenance
├── kernels/   patches/   r1/   eval/   tests/
├── configs/   config_schema/
├── scripts/
│   ├── modal/   slurm/       # launchers
│   └── reports/              # offline analysis and figure builders
├── benchmarks/               # existing benchmark records and their index
├── manuscript/               # leave TeX and referenced assets together
├── output/                   # HTML, figures, deck and replay source
└── archive/
    ├── experiments/          # 1–17, as on Han’s branch
    └── legacy/               # retired dashboards, old runners and plots after dependency checks
```

Keep shared utilities such as `sparse_attn_utils.py` and the root launchers at
their current import paths until their callers have been migrated. Leave local
editor state out of new commits. Repo-tracked editor settings can be addressed
separately. Preserve existing figure URLs in the deck and manuscript.

## Merge order and acceptance checks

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
6. **Split the flat package last.** Move one family per change. Preserve old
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
