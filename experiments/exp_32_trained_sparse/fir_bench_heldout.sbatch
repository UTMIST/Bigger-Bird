#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:40:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 32 decode speed on held-out documents (bench_prompts.py: exp 33 eval pg19 / arxiv / govreport, disjoint from
# the drafter's synthetic training paragraphs), 4 prompts per length, exp 31 and split-K FP8 linears.
#   sbatch --job-name=exp32-heldout experiments/exp_32_trained_sparse/fir_bench_heldout.sbatch
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi --query-gpu=name,memory.used --format=csv
python -m pytest tests/test_exp32_prefix.py tests/test_exp32_fp8_gemv.py -q -k "summarize_prompts or counters" 2>&1 | tail -2 || true
python -m experiments.exp_32_trained_sparse.bench_prefix \
    --gates "${GATES:-/scratch/dwjj/results/exp_32/gates_nemotron.pt}" \
    --drafter "${DRAFTER:-/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt}" \
    --fracs ${FRACS:-0.15625 0.25} --lens ${LENS:-131072 524288 1048576} \
    --prompts heldout --n-prompts "${NP:-4}" --attns prefix --linears ${LINEARS:-exp31 splitk} \
    --lossless-arms lossless_chain3 --lossy-arms duo_chain3 --no-hier --no-micro ${EXTRA:-} \
    --out-dir /scratch/dwjj/results/exp_32 --tag "${TAG:-bench_heldout}"
