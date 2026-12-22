#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi
python -m experiments.exp_32_trained_sparse.bench_and_eval \
    --mode facts \
    --gates "${GATES:-/scratch/dwjj/results/exp_32/gates_nemotron.pt}" \
    --dense-frac "${DENSE_FRAC:-0.15625}" \
    --drafter "${DRAFTER:-/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt}" \
    --sink "${SINK:-128}" \
    --window "${WINDOW:-512}" \
    --arms "${ARM:-duo_tree16}" \
    --bytes 4848732 --start 5 --n 25 --long-n 10 \
    --out-dir /scratch/dwjj/results/exp_32 \
    --tag "${TAG:-facts_1m_exp32}"
