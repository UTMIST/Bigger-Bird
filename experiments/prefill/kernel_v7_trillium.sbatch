#!/bin/bash
# v7 kernel (compacted + causally skipped routed keys) on one Trillium H100: tests, kernel check/bench, end-to-end.
#
#   cd <checkout of this branch under $SCRATCH>
#   sbatch --partition=debug experiments/prefill/kernel_v7_trillium.sbatch [BYTES] [N] [BLOCK_M] [TMA] [IMPLS] [QUICK]
#
# Defaults: 512000 bytes (~127K tokens), 3 prompts, block_m 128, TMA on, kernels "v6 v7", full run.
# QUICK=1 runs only the v7 pytest file and the end-to-end step (no full test suite, no kernel bench).
#
# 1. pytest: v7 == v6 (kernel and whole model), plus the current-stack tests (incl. out_in_q).
# 2. experiments.prefill.kernel_v7_check: v7 == v6 bit for bit on edge cases; v6 vs v7 time at 128K / 1M over budgets.
# 3. eval_niah, default memory config, each kernel_impl in IMPLS, same prompts: generated ids must match.
# Results: $SCRATCH/bb-results/kernels/k7_<jobid>.json and $SCRATCH/bb-results/k7_e2e_<impl>_bm<BLOCK_M>_<jobid>.json.
#SBATCH --job-name=kernel-v7
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=1:00:00
#SBATCH --account=def-guerzhoy
#SBATCH --output=kernel_v7_%j.out

set -euo pipefail
BYTES="${1:-512000}"
N="${2:-3}"
BLOCK_M="${3:-128}"
TMA="${4:-true}"
IMPLS="${5:-v6 v7}"
QUICK="${6:-0}"

module load StdEnv/2023 gcc arrow cuda/12.6 python/3.11.5
cd "${SLURM_SUBMIT_DIR}"
if [[ -f "${SCRATCH}/r1-venv/bin/activate" ]]; then source "${SCRATCH}/r1-venv/bin/activate"; else source .venv/bin/activate; fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${SCRATCH}/.cache/triton"  # $HOME is read-only on compute nodes
export BB_RESULTS="${SCRATCH}/bb-results"

nvidia-smi --query-gpu=name,memory.total --format=csv
git log -1 --format='commit %h %s' 2>/dev/null || true; git status --short 2>/dev/null || true

echo "=== $(date -Iseconds) pytest ==="
if [[ "$QUICK" == 1 ]]; then
  python -m pytest -q tests/test_bigger_bird_flash_v7.py tests/test_bigger_bird_flash_v8.py || echo "PYTEST_FAILED"
else
  python -m pytest -q tests/test_bigger_bird_flash_v7.py tests/test_bigger_bird_flash_v8.py tests/test_exact_memory_savers.py tests/test_rd_attention_gqa.py \
    tests/test_kv_evict.py tests/test_kv_int8.py tests/test_mlp_chunk.py tests/test_inplace_residual.py \
    tests/test_bigger_bird_flash.py || echo "PYTEST_FAILED"
  echo "=== $(date -Iseconds) kernel check + bench ==="
  python -m experiments.prefill.kernel_v7_check --tag "k7_${SLURM_JOB_ID}"
  echo "=== $(date -Iseconds) long bench v6 / v7 / v8 ==="
  python -m experiments.prefill.kernel_long_bench --lengths 131072,1048576,4194304 --kernels v6_bm64,v7_bm64,v8_bm64 \
    --tag "klong_${SLURM_JOB_ID}" || echo "LONG_BENCH_FAILED"
fi

for impl in $IMPLS; do
  ATTN="{\"sink\":64,\"window\":16384,\"vertical\":512,\"exact_tail\":256,\"kv_evict\":true,\"evict_pool\":8,\"evict_keep\":16384,\"kernel_impl\":\"${impl}\",\"kernel_tma\":${TMA},\"block_m\":${BLOCK_M}}"
  echo "=== $(date -Iseconds) eval_niah ${impl} block_m=${BLOCK_M} tma=${TMA} ==="
  python -m bigger_bird.eval.eval_niah --arm vs --attn "$ATTN" --mlp-chunk 8192 --cpu-embed --inplace-residual \
    --bytes "$BYTES" --n "$N" --depths 0.5 --warm first --tag "k7_e2e_${impl}_bm${BLOCK_M}_${SLURM_JOB_ID}"
done
python - "$BB_RESULTS" "$SLURM_JOB_ID" "$BLOCK_M" $IMPLS <<'EOF'
import json, sys, pathlib
root, job, bm, impls = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
runs = {i: json.loads((root / f"k7_e2e_{i}_bm{bm}_{job}.json").read_text())["runs"][0] for i in impls}
first = runs[impls[0]]
for impl, r in runs.items():
    same = sum(a["generated_ids"] == b["generated_ids"] for a, b in zip(first["examples"], r["examples"]))
    print(f"{impl} bm={bm}: exact={r['exact']}/{r['n']} prefill={r['mean_prefill_s']:.3f}s "
          f"({first['mean_prefill_s'] / r['mean_prefill_s']:.3f}x vs {impls[0]}) peak_gb={r['peak_gb']:.2f} "
          f"same_ids_as_{impls[0]}={same}/{r['n']}")
EOF
