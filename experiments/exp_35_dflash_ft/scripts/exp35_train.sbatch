#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:59:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 35: fine-tune DFlash block-diffusion drafter on 5-layer Nemotron taps, then score offline on evalv2 test half.
# DO NOT SUBMIT without approval. Submit from /scratch/dwjj/utmist-bigger-bird:
#   sbatch --job-name=exp35-train experiments/exp_35_dflash_ft/scripts/exp35_train.sbatch
# Safe to re-submit after timeout/preemption: --resume picks up from $OUT/last and $OUT/train_state.pt.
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

DATA=${DATA:-/scratch/dwjj/results/exp_35/train}
INIT=${INIT:-/scratch/dwjj/models/LLaMA3.1-8B-Instruct-DFlash-UltraChat}
TARGET=${TARGET:-/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct}
EVAL_DIR=${EVAL_DIR:-/scratch/dwjj/results/exp_33/evalv2}
OUT=${OUT:-/scratch/dwjj/results/exp_35/ckpt}
EVAL_OUT=${EVAL_OUT:-/scratch/dwjj/results/exp_35/eval_dflash_test.json}
EAGLE=${EAGLE:-/scratch/dwjj/results/exp_33/ckpt/final}
OVERHEAD_MS=${OVERHEAD_MS:-1.15}   # 0.15 host + ~1 ms/round measured exp31 round overhead, added to both drafters

EPOCHS=${EPOCHS:-4}
LR=${LR:-1e-4}
GAMMA=${GAMMA:-auto}   # DFlash: 5 for block size 10
WINDOW=${WINDOW:-1024}
ANCHORS=${ANCHORS:-128}
ACCUM=${ACCUM:-8}
MINUTES=${MINUTES:-155}
SAVE_EVERY=${SAVE_EVERY:-100}

mkdir -p "$OUT" /scratch/dwjj/logs "$TRITON_CACHE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -z "${NOTEST:-}" ]; then
    python -m pytest -q tests/test_exp35_dflash_ft.py
fi

# Verify training data disjointness before spending GPU time
python -m experiments.exp_35_dflash_ft.disjoint \
    --train-dir "$DATA" \
    --evalv2-dir "$EVAL_DIR" \
    --logs-only

python -m experiments.exp_35_dflash_ft.train_dflash \
    --data "$DATA" \
    --init "$INIT" \
    --target "$TARGET" \
    --out "$OUT" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --gamma "$GAMMA" \
    --window "$WINDOW" \
    --anchors-per-traj "$ANCHORS" \
    --accum "$ACCUM" \
    --save-every "$SAVE_EVERY" \
    --minutes "$MINUTES" \
    --resume

# Training stopped by the time limit: exit 3 (resubmit to resume) instead of scoring an unfinished model.
python - "$OUT/train_log.json" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))
if not h.get("completed"):
    print(f"training incomplete at step {h.get('step')}; resubmit to resume", flush=True)
    sys.exit(3)
PY

# Score best (or final) checkpoint offline on Neon's held-out evalv2 test half (128K / 512K / 1M), with the
# fine-tuned EAGLE-3 scored live on the same docs (k8 D6 T15 and the current default k4 D8 T12 + lookup3).
CKPT="$OUT/best"
[ -f "$CKPT/model.safetensors" ] || CKPT="$OUT/final"
python -m experiments.exp_35_dflash_ft.eval_dflash \
    --ckpt "$CKPT" \
    --eval "$EVAL_DIR" \
    --target "$TARGET" \
    --half test \
    --window "$WINDOW" \
    --eagle-ckpt "$EAGLE" \
    --overhead-ms "$OVERHEAD_MS" \
    --out "$EVAL_OUT"
# Zero-shot DFlash on the same docs and cost settings, for the before/after comparison.
python -m experiments.exp_35_dflash_ft.eval_dflash \
    --ckpt "$INIT" \
    --eval "$EVAL_DIR" \
    --target "$TARGET" \
    --half test \
    --window "$WINDOW" \
    --overhead-ms "$OVERHEAD_MS" \
    --out "${EVAL_OUT%.json}_zs.json"
