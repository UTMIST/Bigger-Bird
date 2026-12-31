#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31: build and cache bench_honest's OOD-template prompt set (CPU only), so the GPU bench job starts decoding at
# once. Same held-out documents as the exp33 set (checked token by token), OOD_TASKS questions.
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/bbdev2}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/bbdev2}"
python -m experiments.exp_31_fast_spec.bench_honest --tokens 131072 524288 1048576 --prompt-set both --build-only
