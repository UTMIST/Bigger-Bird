#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:50:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR}"
OUT=/scratch/dwjj/results/exp_31
python -m pytest -q tests/test_exp31_draft.py -k ws_attend_fused 2>&1 | tail -3
python -m experiments.exp_31_fast_spec.bench_step1 --tile-mode v8 --read-kernel wg --no-micro --k-ws 16 --ema 0.85 \
  --max-new 256 --n-prompts 2 --tokens 1048576 131072 --gammas 11 12 --no-chain --hier 11:3 11:4 --tree 11:3:4 12:4:3 \
  --time-rounds --out $OUT/exp31_parts.json
