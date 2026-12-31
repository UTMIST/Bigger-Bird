#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Full 25-prompt 1M facts + 10 long (exp 21 test set) for the dense control and several trained DuoAttention
# dense fractions, one prefill per prompt (experiments/exp_32_trained_sparse/facts_multi.py).
#   sbatch --job-name=exp32-facts --export=ALL,ARMS="dense duo:0.375 duo:0.25 duo:0.1875 duo:0.125" \
#       experiments/exp_32_trained_sparse/fir_facts_multi.sbatch
# EXTRA="--prompt-set val" scores the disjoint long_data val set (seed 2002) instead of the test set.
# Head-sorted model + prefix kernels + trained drafter (speculative / lossless arms):
#   sbatch --job-name=exp32-facts2 --export=ALL,SORTED=1,DRAFTER=/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt,\
#       ARMS="dense lossless_chain3 duo:0.15625 duo_chain3:0.15625",TAG=facts_1m_exp32_sorted \
#       experiments/exp_32_trained_sparse/fir_facts_multi.sbatch
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi --query-gpu=name,memory.used --format=csv
python -m experiments.exp_32_trained_sparse.facts_multi \
    --gates "${GATES:-/scratch/dwjj/results/exp_32/gates_nemotron.pt}" \
    --arms ${ARMS:-dense duo:0.375 duo:0.25 duo:0.1875 duo:0.125} \
    --sink "${SINK:-128}" --window "${WINDOW:-512}" ${SORTED:+--sorted} ${DRAFTER:+--drafter $DRAFTER} \
    --bytes 4848732 --start 5 --n 25 --long-n 10 ${LIMIT:+--limit $LIMIT} \
    --out-dir /scratch/dwjj/results/exp_32 \
    --tag "${TAG:-facts_1m_exp32_multi}" ${EXTRA:-}
