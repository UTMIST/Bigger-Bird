#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 step A: fused draft glue (FP8 draft) e2e at 128K/512K/1M, then INT4 drafter acceptance at 1M.
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
mkdir -p "$OUT"
B="python -m experiments.exp_31_fast_spec.bench_step1 --tile-mode v8 --read-kernel wg --no-micro --k-ws 16 --ema 0.85 --max-new 256 --n-prompts 2"
echo "=== A1: fused glue, FP8 draft"
$B --tokens 131072 524288 1048576 --gammas 7 11 15 --out "$OUT/exp31_stepA_glue.json"
echo "=== A2: INT4 (all) draft, 1M"
$B --tokens 1048576 --gammas 11 --draft-int4 all --out "$OUT/exp31_stepA_int4all_1m.json"
echo "=== A3: INT4 (mlp) draft, 1M"
$B --tokens 1048576 --gammas 11 --draft-int4 mlp --out "$OUT/exp31_stepA_int4mlp_1m.json"
