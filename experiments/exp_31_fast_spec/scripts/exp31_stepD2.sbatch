#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 step D2: does the residual tail hurt? ws vs evict views without the tail (K = 8K / 16K / 64K), plus longer
# chains now that the draft agrees more. Every arm checked token-for-token against plain.
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
mkdir -p "$OUT"
python -m experiments.exp_31_fast_spec.bench_step1 --tile-mode v8 --read-kernel wg --no-micro --k-ws 16 --ema 0.85 \
  --max-new 256 --n-prompts 2 --tokens 131072 524288 1048576 --gammas 11 12 15 --no-chain \
  --hier 11:3 15:5 --tree 11:3:4 12:4:3 \
  --time-rounds --views ws::notail evict:8192:notail evict:16384:notail evict:65536:notail --out "$OUT/exp31_stepD2_notail.json"
