#!/bin/bash
# Fused Triton kernels (RMSNorm / RoPE / SiLU*up) and FP8 W8A8 prefill on one Trillium H100: tests, token match,
# speed. The FP8 accuracy run is experiments/prefill/fp8_accuracy_trillium.sbatch (submit it with --dependency=afterok:<this>).
#
#   cd <checkout of this branch under $SCRATCH>
#   sbatch --partition=debug experiments/prefill/fused_fp8_trillium.sbatch [BYTES] [N]
#
# 1. pytest: tests/test_fused_ops.py plus the current-stack tests it touches. Exits 1 on failure (blocks dependents).
# 2. eval_niah, default memory config, unfused vs --fused, same N prompts: generated ids should match.
# 3. prefill_profile: v8 baseline, fused, fused + FP8 W8A8, fused + FP8 W8A8 fast accumulation.
#SBATCH --job-name=fused-fp8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=1:00:00
#SBATCH --account=def-guerzhoy
#SBATCH --output=fused_fp8_%j.out

set -uo pipefail
BYTES="${1:-512000}"
N="${2:-5}"

module load StdEnv/2023 gcc arrow cuda/12.6 python/3.11.5
cd "${SLURM_SUBMIT_DIR}"
if [[ -f "${SCRATCH}/r1-venv/bin/activate" ]]; then source "${SCRATCH}/r1-venv/bin/activate"; else source .venv/bin/activate; fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${SCRATCH}/.cache/triton"  # $HOME is read-only on compute nodes
export BB_RESULTS="${SCRATCH}/bb-results"
mkdir -p "${TRITON_CACHE_DIR}" "${BB_RESULTS}"

nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== $(date -Iseconds) pytest ==="
if ! python -m pytest -q tests/test_fused_ops.py tests/test_fp8.py tests/test_mlp_chunk.py tests/test_inplace_residual.py \
    tests/test_exact_memory_savers.py tests/test_rd_attention_gqa.py tests/test_bigger_bird_flash_v8.py; then
  echo "PYTEST_FAILED"; exit 1
fi

ATTN='{"sink":64,"window":16384,"vertical":512,"exact_tail":256,"kv_evict":true,"evict_pool":8,"evict_keep":16384,"kernel_impl":"v8"}'
for v in base fused; do
  extra=(); [[ "$v" == fused ]] && extra=(--fused)
  echo "=== $(date -Iseconds) eval_niah ${v} ==="
  python -m bigger_bird.eval.eval_niah --arm vs --attn "$ATTN" "${extra[@]}" --mlp-chunk 8192 --cpu-embed --inplace-residual \
    --bytes "$BYTES" --n "$N" --depths 0.5 --warm first --tag "ff_e2e_${v}_${SLURM_JOB_ID}"
done
python - "$BB_RESULTS" "$SLURM_JOB_ID" <<'EOF'
import json, sys, pathlib
root, job = pathlib.Path(sys.argv[1]), sys.argv[2]
a, b = (json.loads((root / f"ff_e2e_{v}_{job}.json").read_text())["runs"][0] for v in ("base", "fused"))
same = sum(x["generated_ids"] == y["generated_ids"] for x, y in zip(a["examples"], b["examples"]))
print(f"TOKEN MATCH fused vs base: same_ids={same}/{a['n']} exact base={a['exact']} fused={b['exact']} "
      f"prefill base={a['mean_prefill_s']:.3f}s fused={b['mean_prefill_s']:.3f}s "
      f"({a['mean_prefill_s'] / b['mean_prefill_s']:.3f}x) peak base={a['peak_gb']:.2f} fused={b['peak_gb']:.2f} GB")
EOF

echo "=== $(date -Iseconds) prefill profiles ==="
bash experiments/prefill/prefill_profile_trillium.sbatch "$BYTES" "v8_c8192 v8f_c8192 v8f8_c8192 v8f8x_c8192"
