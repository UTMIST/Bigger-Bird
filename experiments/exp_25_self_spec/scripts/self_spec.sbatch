#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 25 self-speculation acceptance on DeepSeek-R1-Distill-Llama-8B (bf16 weights, bf16 cache), one H100-80GB.
# Measures how many tokens each full-model verify accepts when the model drafts for itself with a sparse KV view
# (sink+window, exp 24 landmark), and checks every end-to-end run against plain greedy token by token.
# The 3080 runs (accept_8b_*.json) were NF4 and stopped at 12K; this extends them to 32K and 128K in bf16.
# 1M is out of reach here: this eval keeps a bf16 cache (~128 GB at 1M).
# Submit from the repo dir: sbatch --job-name=selfspec experiments/exp_25_self_spec/scripts/self_spec.sbatch
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

# BB_QUANT=bf16 is required: off Modal the repo defaults to NF4 (experiments/exp_21_kascade/common.py).
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_25
mkdir -p "$OUT"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

python -m pytest -q tests/test_exp25_self_spec.py tests/test_exp25_cost_model.py || echo "exp25 tests failed (exit $?)"

# Each length writes its own file so a timeout at 128K keeps the 32K result.
python -m experiments.exp_25_self_spec.eval_accept --tokens 32768 --n-docs 3 --out "$OUT/accept_8b_bf16_32768.json"
python -m experiments.exp_25_self_spec.eval_accept --tokens 131072 --n-docs 3 --prefill-chunk 8192 \
    --out "$OUT/accept_8b_bf16_131072.json"
