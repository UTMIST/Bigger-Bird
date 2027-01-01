#!/bin/bash
# wg_read_v2 PATHS main-tile addressing (main K / V prefetch without the path remap; WG_V2_MAINADDR=0 = old), one job:
#   T. pytest (dev copy): FAST build: the main-addressing identity tests (new == old bit for bit, chain / prod /
#      bushy trees, itb sweep, L0 % 64 in {0, 32, 56}, two capacities, 1M production shape) + PATHS rows == committed
#      chain + reference; exact build: the same + bit-equality with wg_read (plain / tree / PATHS)
#   V. real decoder (shared checkout, dev wg_read_v2 swapped in), 1M and 512K: real PATHS reads new == old bit for
#      bit; graph-timed production tree verify new vs old vs chain 16, and the 32 reads alone
#   sbatch bigger_bird/runtime/fir/wgv2_mainaddr.sbatch     (--export=ALL,SKIP_T=1: part V only)
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=0:50:00
#SBATCH --job-name=wgv2-mainaddr
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -o pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=${WGV2_DEV:-/scratch/dwjj/wgv2dev/repo}
SHARED=${WGV2_SHARED:-/scratch/dwjj/utmist-bigger-bird}
WGV2_DIR=${WGV2_DIR:-/scratch/dwjj/wgv2dev}
export TORCH_EXTENSIONS_DIR=${SLURM_TMPDIR:-/tmp}/torch_ext
OUT=/scratch/dwjj/logs/wgv2_mainaddr_${SLURM_JOB_ID}
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv

cd "$DEV"
for F in 1 0; do
  echo "=== T. pytest, WG_V2_FAST=$F"
  [ -n "$SKIP_T" ] && break
  WG_V2_FAST=$F PYTHONPATH="$DEV${PYTHONPATH:+:$PYTHONPATH}" timeout 900 python -m pytest -q -rf --tb=short tests/test_exp31_wg_read_v2.py \
    -k "main_addressing or paths_rows or bit_equal or matches_reference_and_rows or tree_mask_harvest or g1_g2_accuracy" \
    2>&1 | tail -12
done

echo "=== V. real decoder A/B, 1M + 512K (WG_V2_FAST=1)"
cd "$SHARED"
WG_V2_FAST=1 WGV2_MOD="$DEV/experiments/exp_31_fast_spec/wg_read_v2.py" PYTHONPATH="$SHARED${PYTHONPATH:+:$PYTHONPATH}" \
  timeout 2100 python "$WGV2_DIR/wg_verify_ab.py" ${OUT}_ab.json
echo "ab rc=$?"
echo "=== done"
