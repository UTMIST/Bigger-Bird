#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=250G
#SBATCH --time=2:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Long-generation gate retraining (train_gates_long.py) on the disjoint RULER seed-1001 sets (long_data.py):
#   sbatch --job-name=exp32-gates-long experiments/exp_32_trained_sparse/fir_train_gates_long.sbatch
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird
R=/scratch/dwjj/results/exp_32
nvidia-smi --query-gpu=name,memory.used --format=csv
python -m experiments.exp_32_trained_sparse.train_gates_long \
    --prompts $R/prompts_train_s1001_1212183_8.pt $R/prompts_train_s1001_2424366_4.pt $R/prompts_train_s1001_4848732_2.pt \
    --max-rows ${ROWS:-6 3 2} --steps "${STEPS:-300}" --window "${WINDOW:-512}" --lambda-l1 "${L1:-0.08}" \
    --tag "${TAG:-gates_long}"
