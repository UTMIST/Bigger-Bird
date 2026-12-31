#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:50:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 32 decode speed at 128K / 512K / 1M on the head-sorted model (experiments/exp_32_trained_sparse/bench_prefix.py).
#   sbatch --job-name=exp32-bench experiments/exp_32_trained_sparse/fir_bench_prefix.sbatch
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi --query-gpu=name,memory.used --format=csv
python -m experiments.exp_32_trained_sparse.bench_prefix \
    --gates "${GATES:-/scratch/dwjj/results/exp_32/gates_nemotron.pt}" \
    --drafter "${DRAFTER:-/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt}" \
    --fracs ${FRACS:-0.15625 0.25} --lens ${LENS:-131072 524288 1048576} ${EXTRA:-} \
    --out-dir /scratch/dwjj/results/exp_32 --tag "${TAG:-bench_prefix}"
