#!/bin/bash
# FP8 W8A8 prefill accuracy vs BF16 on one Trillium H100: experiments.prefill.fp8_accuracy (paired, same prompts).
# NIAH single (30) + multikey (20) at ~127K tokens, LongCodeQA 128K + 64K (exp 20; fetch the data on a login node
# first: python -c "from experiments.exp_20_sota_long_context.tasks import fetch; fetch('lcqa')").
#
#   cd <checkout of this branch under $SCRATCH>
#   sbatch --partition=compute experiments/prefill/fp8_accuracy_trillium.sbatch [ARMS] [TAG]
#
# Defaults: ARMS bf16,w8a8,w8a8_fast, TAG fp8acc_<jobid>. Rerun with the same TAG to resume.
# Results: $SCRATCH/bb-results/fp8acc/<TAG>.json.
#SBATCH --job-name=fp8-acc
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=3:00:00
#SBATCH --account=def-guerzhoy
#SBATCH --output=fp8_accuracy_%j.out

set -euo pipefail
ARMS="${1:-bf16,w8a8,w8a8_fast}"
TAG="${2:-fp8acc_${SLURM_JOB_ID}}"

module load StdEnv/2023 gcc arrow cuda/12.6 python/3.11.5
cd "${SLURM_SUBMIT_DIR}"
if [[ -f "${SCRATCH}/r1-venv/bin/activate" ]]; then source "${SCRATCH}/r1-venv/bin/activate"; else source .venv/bin/activate; fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${SCRATCH}/.cache/triton"  # $HOME is read-only on compute nodes
export BB_RESULTS="${SCRATCH}/bb-results"
mkdir -p "${TRITON_CACHE_DIR}" "${BB_RESULTS}/fp8acc"

nvidia-smi --query-gpu=name,memory.total --format=csv
python -m experiments.prefill.fp8_accuracy --arms "$ARMS" --tag "$TAG"
