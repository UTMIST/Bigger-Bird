#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FAST_READ_VERBOSE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"

OUT=/scratch/dwjj/results/exp_31
mkdir -p "$OUT"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

echo "=== 1. Compiling wg_read + fast_read (ptxas register report) ==="
python -c "import torch; from experiments.exp_31_fast_spec.wg_read import _ext; _ext(torch.device('cuda')); print('Compiled wg_read OK')"

echo "=== 2. Running ALL fast_read + exp31 tests ==="
python -m pytest -q tests/test_exp31_wg_read.py tests/test_exp31_fast_spec.py

echo "=== 2. Running Step 1 H100 microbench + 128K/512K/1M E2E benchmark ==="
TAG=${TAG:-step2_wg}
READ_KERNEL=${READ_KERNEL:-wg}
TILE_MODE=${TILE_MODE:-v8}
TOKENS=${TOKENS:-"131072 524288 1048576"}
GAMMAS=${GAMMAS:-"7 11 15"}
NPROMPTS=${NPROMPTS:-2}
MAXNEW=${MAXNEW:-256}

python -m experiments.exp_31_fast_spec.bench_step1 \
    --tile-mode "$TILE_MODE" --read-kernel "$READ_KERNEL" --no-micro \
    --tokens $TOKENS \
    --n-prompts "$NPROMPTS" \
    --max-new "$MAXNEW" \
    --gammas $GAMMAS \
    --k-ws 16 \
    --ema 0.85 \
    --out "$OUT/exp31_${TAG}.json"
