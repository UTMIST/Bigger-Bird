#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:55:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"

OUT=/scratch/dwjj/results/exp_31
mkdir -p "$OUT"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

echo "=== Running all exp 31 CUDA unit tests ==="
python -m pytest -q tests/test_exp31_kernels.py tests/test_exp31_fast_spec.py

MODE=${MODE:-both}
PROBE=${PROBE:-$OUT/exp31_probe.json}
TOKENS=${TOKENS:-"131072 524288 1048576"}
NPROMPTS=${NPROMPTS:-2}
MAXNEW=${MAXNEW:-256}
SKIP_LAYER=${SKIP_LAYER:-"10,3,5,8"}
NFACTS=${NFACTS:-5}
HEAD_FRACS=${HEAD_FRACS:-"0.25"}
TAG=${TAG:-e2e_v2}
EXTRA=${EXTRA:-"--bench-v2-kernels"}

python -m experiments.exp_31_fast_spec.bench_e2e \
    --mode "$MODE" \
    --tokens $TOKENS \
    --n-prompts "$NPROMPTS" \
    --max-new "$MAXNEW" \
    --gammas 4 8 12 15 \
    --k-ws 16 \
    --ema 0.85 \
    --skip-layer "$SKIP_LAYER" \
    --head-fracs $HEAD_FRACS \
    --n-facts "$NFACTS" \
    --probe-json "$PROBE" \
    $EXTRA \
    --out "$OUT/exp31_${TAG}.json"
