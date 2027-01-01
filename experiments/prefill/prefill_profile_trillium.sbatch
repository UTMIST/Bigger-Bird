#!/bin/bash
# Prefill time breakdown on one Trillium H100 (R1-Distill-Llama-8B, ~127K tokens): experiments.prefill.prefill_profile.
#
#   cd <checkout of this branch under $SCRATCH>
#   sbatch --partition=debug experiments/prefill/prefill_profile_trillium.sbatch [BYTES] [CONFIGS]
#
# Defaults: 512000 bytes (~127K tokens), CONFIGS "v8_c8192 v8_c32768 v8_c0 dense_c8192":
#   v8_c<N>     Bigger Bird v3 default memory config (v8 kernel + eviction, cpu-embed, in-place residual), MLP chunk N
#               (0 = unchunked MLP and norms)
#   v8f_c<N>    + fused Triton RMSNorm / RoPE / SiLU*up (--fused); v8f8_c<N> + FP8 W8A8 prefill GEMMs (--fp8 w8a8);
#               v8f8x_c<N> the same with fast FP8 accumulation (--fp8 w8a8_fast)
#   dense_c<N>  dense_rd (exact SDPA attention, same memory savers), MLP chunk N: the non-attention cost for reference;
#               densef_c<N> with --fused
# Each config is its own process (fresh memory). Results: $SCRATCH/bb-results/profile/prof_<config>_<jobid>.{json,
# _kernels.txt,_trace.json.gz}; the log prints every table.
#SBATCH --job-name=prefill-prof
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=1:00:00
#SBATCH --account=def-guerzhoy
#SBATCH --output=prefill_profile_%j.out

set -uo pipefail
BYTES="${1:-512000}"
CONFIGS="${2:-v8_c8192 v8_c32768 v8_c0 dense_c8192}"

module load StdEnv/2023 gcc arrow cuda/12.6 python/3.11.5
cd "${SLURM_SUBMIT_DIR}"
if [[ -f "${SCRATCH}/r1-venv/bin/activate" ]]; then source "${SCRATCH}/r1-venv/bin/activate"; else source .venv/bin/activate; fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${SCRATCH}/.cache/triton"  # $HOME is read-only on compute nodes
export BB_RESULTS="${SCRATCH}/bb-results"
mkdir -p "${TRITON_CACHE_DIR}" "${BB_RESULTS}/profile"

nvidia-smi --query-gpu=name,memory.total --format=csv
git log -1 --format='commit %h %s' 2>/dev/null || true; git status --short 2>/dev/null || true

ATTN='{"sink":64,"window":16384,"vertical":512,"exact_tail":256,"kv_evict":true,"evict_pool":8,"evict_keep":16384,"kernel_impl":"v8"}'
for cfg in $CONFIGS; do
  chunk="${cfg##*_c}"
  case "$cfg" in
    v8_c*)      args=(--arm vs --attn "$ATTN") ;;
    v8f_c*)     args=(--arm vs --attn "$ATTN" --fused) ;;
    v8f8_c*)    args=(--arm vs --attn "$ATTN" --fused --fp8 w8a8) ;;
    v8f8x_c*)   args=(--arm vs --attn "$ATTN" --fused --fp8 w8a8_fast) ;;
    dense_c*)   args=(--arm dense_rd) ;;
    densef_c*)  args=(--arm dense_rd --fused) ;;
    *) echo "unknown config $cfg"; continue ;;
  esac
  echo "=== $(date -Iseconds) ${cfg} ==="
  python -m experiments.prefill.prefill_profile "${args[@]}" --mlp-chunk "$chunk" --cpu-embed --inplace-residual \
    --bytes "$BYTES" --tag "prof_${cfg}_${SLURM_JOB_ID}" || echo "CONFIG_FAILED ${cfg}"
done

python - "$BB_RESULTS/profile" "$SLURM_JOB_ID" $CONFIGS <<'EOF'
import json, sys, pathlib
root, job, cfgs = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
print("\n=== summary ===")
for c in cfgs:
    f = root / f"prof_{c}_{job}.json"
    if not f.exists():
        print(f"{c}: no result"); continue
    r = json.loads(f.read_text())
    g = "  ".join(f"{k.split(' (')[0]}={v:.2f}s" for k, v in r["groups"].items())
    print(f"{c}: tokens={r['tokens']} clean={min(r['clean_s']):.3f}s peak={r['peak_gb']:.1f}GB "
          f"gpu_idle={r['gpu_idle_s']:.3f}s | {g}")
EOF
