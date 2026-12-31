#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR}"
OUT=/scratch/dwjj/results/exp_31
B="python -m experiments.exp_31_fast_spec.bench_step1 --tile-mode v8 --read-kernel wg --no-micro --k-ws 16 --ema 0.85 --max-new 256 --n-prompts 2 --tokens 131072 --gammas 7 11 15 --hier 7:3 11:3 11:4 15:5"
echo "=== unfused glue"; $B --no-fused-glue --out $OUT/exp31_glue_ab_unfused.json
echo "=== fused glue"; $B --out $OUT/exp31_glue_ab_fused.json
