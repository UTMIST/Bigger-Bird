#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Per-kernel breakdown of one decode forward (prof_floor.py). sbatch --job-name=exp32-prof experiments/exp_32_trained_sparse/fir_prof_floor.sbatch
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi --query-gpu=name,memory.used --format=csv
python -m experiments.exp_32_trained_sparse.prof_floor \
    --gates "${GATES:-/scratch/dwjj/results/exp_32/gates_nemotron.pt}" --lens ${LENS:-8192 131072}
