#!/bin/bash
# wg_read_v2 final microbench (synthetic 4-bit TurboKV, no model): tests, ptxas registers, occupancy, and an
# interleaved timing table at 128K/512K/1M x T=1/4/8/12/16 for wg_read (old), exp25 v8, wg_read_v2 exact
# build (new) and wg_read_v2 WG_V2_FAST=1 build (fast).
#   sbatch bigger_bird/runtime/fir/wgv2_bench.sbatch            (WGV2_REPO=<checkout> to run another copy)
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --job-name=wgv2-bench
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
REPO=${WGV2_REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/scratch/dwjj/wgv2dev/torch_ext}
cd "$REPO"
M=experiments.exp_31_fast_spec.wg_read_v2
OUT=/scratch/dwjj/logs/wgv2_bench_${SLURM_JOB_ID}
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv

for F in 0 1; do
  echo "=== build WG_V2_FAST=$F (ptxas)"
  WG_V2_FAST=$F WG_V2_VERBOSE=1 python -c "
import torch
from experiments.exp_31_fast_spec.wg_read_v2 import _ext
_ext(torch.device('cuda'))" 2>&1 | grep -E "registers|spill" | sort | uniq -c
  echo "=== pytest WG_V2_FAST=$F"
  WG_V2_FAST=$F python -m pytest -q tests/test_exp31_wg_read_v2.py 2>&1 | tail -3
  echo "=== check vs wg_read WG_V2_FAST=$F"
  WG_V2_FAST=$F python -m $M check
done

echo "=== occupancy (ncu launch stats, 1M T=16)"
for F in 0 1; do
  WG_V2_FAST=$F ncu --kernel-name regex:wg2_kernel --launch-skip 2 --launch-count 1 \
    --metrics launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__grid_size,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active \
    python /scratch/dwjj/wgv2dev/prof_new.py 16 2>&1 | grep -vE "^==PROF==|^ *$" | tail -14
done

for R in 1 2 3; do
  echo "=== bench rep $R (interleaved arms)"
  python -m $M bench --ns 131072 524288 1048576 --ts 1 4 8 12 16 --runs 5 --iters 20 \
    --arms old v8 new fast --out ${OUT}_r$R.json
done
