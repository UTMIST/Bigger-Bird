#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 CUDA tests on an H100 (wg / PATHS need sm_90a). TESTS: pytest paths (default: the hook + leak suites).
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=${SLURM_TMPDIR:-/tmp}/torch_ext
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
python -m pytest ${TESTS:-tests/test_exp31_ext_hook.py tests/test_exp31_leaks.py tests/test_exp31_tree.py tests/test_exp31_fast_spec.py} -q -rs 2>&1 | tail -40
