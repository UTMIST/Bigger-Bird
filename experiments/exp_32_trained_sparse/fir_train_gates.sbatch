#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi
python -m pytest -q tests/test_exp32_gates.py
python -m experiments.exp_32_trained_sparse.train_gates \
    --train-lens 32768 65536 131072 \
    --n-per-len 4 \
    --n-facts 6 \
    --steps 300 \
    --lr 0.04 \
    --lambda-l1 0.08 \
    --l1-warmup 50 \
    --mse-w 0.05 \
    --grad-accum 2 \
    --sink 128 \
    --window 512 \
    --kv-bits 4 \
    --fp8 \
    --val-len 131072 \
    --val-n 4 \
    --val-1m-n 2 \
    --out-dir /scratch/dwjj/results/exp_32 \
    --tag gates_nemotron
