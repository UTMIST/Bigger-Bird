#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:45:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi
python -m pytest -q tests/test_exp32_decoder.py
python -m experiments.exp_32_trained_sparse.bench_and_eval \
    --mode bench \
    --gates "${GATES:-/scratch/dwjj/results/exp_32/gates_nemotron.pt}" \
    --dense-frac "${DENSE_FRAC:-0.15625}" \
    --drafter "${DRAFTER:-/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt}" \
    --sink "${SINK:-128}" \
    --window "${WINDOW:-512}" \
    --arms dense_direct duo_direct duo_chain5 duo_tree16 lossless_tree16 lossless_hier \
    --bench-lens 131072 524288 1048576 \
    --bench-max-new 192 \
    --out-dir /scratch/dwjj/results/exp_32 \
    --tag "${TAG:-exp32_p156}"
