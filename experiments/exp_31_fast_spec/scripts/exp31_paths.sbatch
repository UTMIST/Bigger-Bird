#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31: kernel-level check for the drafter match=False (job 11729251). PATHS tree verify rows == committed-chain
# plain steps at 128K..1M, drafter-shaped trees (up to 15 leaves), production call (no harvest / LSE); wg and wg2,
# exact and FAST builds.
set -o pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
for F in 0 1; do
  echo "== WG_V2_FAST=$F"
  WG_V2_FAST=$F python -m pytest tests/test_exp31_paths_long.py -q -rf --tb=line 2>&1 | grep -E "^FAILED|passed|failed|^E " | head -30
done
