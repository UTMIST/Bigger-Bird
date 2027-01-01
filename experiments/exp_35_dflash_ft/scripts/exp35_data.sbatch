#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:59:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 35: generate or replay 5-layer-tap training shards for DFlash fine-tuning (resumable).
# DO NOT SUBMIT without approval. Submit from /scratch/dwjj/utmist-bigger-bird:
#   sbatch --job-name=exp35-data0 --export=ALL,PART=0 experiments/exp_35_dflash_ft/scripts/exp35_data.sbatch
#   sbatch --job-name=exp35-data1 --export=ALL,PART=1 experiments/exp_35_dflash_ft/scripts/exp35_data.sbatch
# Re-submitting the same command resumes cleanly from dflash_train${PART}_state.json. An incomplete replay exits 3,
# so a training job submitted with --dependency=afterok never starts on partial data.
# Set MODE=generate for fresh self-distillation instead of replay (~5 H100-h vs ~1.2 H100-h).
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj
export BB_QUANT=bf16
export BB_MODEL=nemotron
export HF_HOME=/scratch/dwjj/hf_cache
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/scratch/dwjj/triton_cache

REPO=${REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="${REPO}${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"

PART=${PART:-0}
NPARTS=${NPARTS:-2}
MODE=${MODE:-replay}
MINUTES=${MINUTES:-160}
READ_KERNEL=${READ_KERNEL:-cuda}   # the exp 33 recording's kernel; replay must match it
SRC_DIR=${SRC_DIR:-/scratch/dwjj/results/exp_33/train}
OUT=${OUT:-/scratch/dwjj/results/exp_35/train}
mkdir -p "$OUT" /scratch/dwjj/logs "$TRITON_CACHE_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -z "${NOTEST:-}" ]; then
    python -m pytest -q tests/test_exp35_dflash_ft.py
fi

python -m experiments.exp_35_dflash_ft.gen_dflash_data \
    --mode "$MODE" \
    --src-dir "$SRC_DIR" \
    --part "$PART" \
    --nparts "$NPARTS" \
    --read-kernel "$READ_KERNEL" \
    --minutes "$MINUTES" \
    --resume \
    --out "$OUT" ${EXTRA_ARGS:-}

# Post-hoc disjointness audit against evalv2 and eval_facts.py
python -m experiments.exp_35_dflash_ft.disjoint \
    --train-dir "$OUT" \
    --evalv2-dir /scratch/dwjj/results/exp_33/evalv2 \
    --logs-only
