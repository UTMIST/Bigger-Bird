#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# CPU-only: build the disjoint RULER prompt sets (long_data.py) for gate retraining (seed 1001) and validation
# (seed 2002), and run the CPU facts_multi option tests. sbatch --job-name=exp32-build experiments/exp_32_trained_sparse/fir_build_prompts.sbatch
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird
python -m pytest tests/test_exp32_prefix.py -q -k "parse_arm or arm_options or floor_mask" 2>&1 | tail -15 || true
python -m experiments.exp_32_trained_sparse.long_data --split val --bytes 4848732 --n 10 --seed 2002
python -m experiments.exp_32_trained_sparse.long_data --split train --bytes 1212183 --n 8 --seed 1001
python -m experiments.exp_32_trained_sparse.long_data --split train --bytes 2424366 --n 4 --seed 1001
python -m experiments.exp_32_trained_sparse.long_data --split train --bytes 4848732 --n 2 --seed 1001
