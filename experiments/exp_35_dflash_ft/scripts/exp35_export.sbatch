#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:59:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 35: export the replay plans (prefill ids, recording budgets, recorded fed / pred, a small tap sample) for both
# exp 33 train parts. CPU only; the GPU replay runs elsewhere (experiments/exp_35_dflash_ft/modal_app.py).
#   sbatch --job-name=exp35-export --export=ALL,REPO=/scratch/dwjj/exp33_snap experiments/exp_35_dflash_ft/scripts/exp35_export.sbatch
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
REPO=${REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="${REPO}${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
OUT=${OUT:-/scratch/dwjj/results/exp_35/plan}
python -m pytest -q tests/test_exp35_dflash_ft.py
for P in 0 1; do
    python -m experiments.exp_35_dflash_ft.export_replay_plan --part "$P" --out "$OUT"
done
ls -la "$OUT"
