#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:45:00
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

echo "=== Running exp 31 CUDA tests ==="
python -m pytest -q tests/test_exp31_kernels.py tests/test_exp31_fast_spec.py

echo "=== Running exp 31 H100 kernel bench + Nemotron-8B probes ==="
python -m experiments.exp_31_fast_spec.bench_kernels_and_probes \
    --probe-lens 131072 1048576 --n-gen 64 --head-eval 3 \
    --out "$OUT/exp31_probe.json"
