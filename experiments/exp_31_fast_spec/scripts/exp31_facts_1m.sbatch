#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Step 2 full 25-prompt 1M follow-up-facts accuracy gate + long_n=10 on Nemotron-8B FP8 + 4-bit TurboKV.
# Exact same settings as bigger_bird/runtime/fir/facts_1m.sbatch ARM=dense (--arm turbo --kv-bits 4 --bytes 4848732
# --start 5 --n 25 --long-n 10 --fp8), using exp 31 FastSpecDecoder with extended fast_read CUDA kernel.
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

echo "=== Gate: fast_read + exp31 + FastSpecChat CUDA tests ==="
python -m pytest -q tests/test_exp25_fast_read.py tests/test_exp31_fast_read.py tests/test_exp31_kernels.py tests/test_exp31_fast_spec.py

COMMON="--arm turbo --kv-bits 4 --bytes 4848732 --start 5 --n 25 --long-n 10 --fp8"
DECODER=${DECODER:-fastspec}
GAMMA=${GAMMA:-7}
N_DFWD=${N_DFWD:-2}
HIER_K=${HIER_K:-4}
K_WS=${K_WS:-16}
READ_KERNEL=${READ_KERNEL:-cuda}
TILE_MODE=${TILE_MODE:-v8}
TAG=${TAG:-facts_1m_fastspec_v8_g${GAMMA}_d${N_DFWD}}

python -m experiments.exp_21_kascade.eval_facts $COMMON \
    --decoder "$DECODER" \
    --gamma "$GAMMA" \
    --n-dfwd "$N_DFWD" \
    --hier-k "$HIER_K" \
    --k-ws "$K_WS" \
    --read-kernel "$READ_KERNEL" \
    --tile-mode "$TILE_MODE" \
    --tag "$TAG"
