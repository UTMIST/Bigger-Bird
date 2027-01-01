#!/bin/bash
# wg_read_v2 flagged "kt" read (WG_V2_KT=1, keys on M, not row-invariant), one bundled job:
#   A. ptxas report + pytest (whole wg_read_v2 file: default build unchanged + the kt tests)
#   B. default build still bit-identical to wg_read (1M, T = 1 / 16)
#   C. numerics vs an FP64 reference (old / new / fast / v8 / kt)
#   D. interleaved bench at 128K / 512K / 1M x T = 1 / 2 / 4 / 8 / 16 (old / v8 / new / fast / kt), 2 reps
#   E. ncu of kt at 1M (T = 16, T = 1): time, instructions, issue, stalls
#   F. (WS_CFGS non-empty) warp-specialized configs: build, check vs wg_read, bench (closes WS round 2)
# Compile-check on a login node first (CPU nvcc; see HANDOFF wg_read_v2).
#   sbatch --export=ALL,WGV2_REPO=<checkout>,WS_CFGS="2:104:152 2:112:144" bigger_bird/runtime/fir/wgv2_kt.sbatch
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --job-name=wgv2-kt
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -o pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
REPO=${WGV2_REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/scratch/dwjj/wgv2dev/torch_ext}
cd "$REPO"
M=experiments.exp_31_fast_spec.wg_read_v2
OUT=/scratch/dwjj/logs/wgv2_kt_${SLURM_JOB_ID}
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv
STALLS=$(for s in barrier long_scoreboard short_scoreboard wait gmma math_pipe_throttle dispatch_stall not_selected mio_throttle lg_throttle; do printf "smsp__average_warps_issue_stalled_%s_per_issue_active.ratio," $s; done)

echo "=== A. kt build (ptxas)"
WG_V2_VERBOSE=1 python -c "
import torch
from experiments.exp_31_fast_spec.wg_read_v2 import _kt_ext
_kt_ext(torch.device('cuda'))" 2>&1 | grep -E "Compiling entry.*kt_kernel|registers|spill|C75[0-9][0-9]|error" | sed 's/_ZN.*kt_kernelILi\([0-9]*\).*/kt<\1>/'
echo "=== A. pytest (default build + kt tests)"
timeout 900 python -m pytest -q tests/test_exp31_wg_read_v2.py 2>&1 | tail -15

echo "=== B. default build vs wg_read"
timeout 300 python -m $M check --ns 1048576 --ts 1 16

echo "=== C. numerics vs FP64"
timeout 600 python -m $M numerics --ns 131072 1048576 --ts 1 4 16 --qscales 1 16 --arms old new fast v8 kt \
  --out ${OUT}_numerics.json

for R in 1 2; do
  echo "=== D. bench rep $R"
  timeout 600 python -m $M bench --ns 131072 524288 1048576 --ts 1 2 4 8 16 --runs 5 --iters 20 \
    --arms old v8 new fast kt --out ${OUT}_bench_r$R.json
done

for T in 16 1; do
  echo "=== E. ncu kt 1M T=$T"
  WG_V2_KT=1 timeout 300 ncu --kernel-name regex:kt_kernel --launch-skip 2 --launch-count 1 \
    --metrics ${STALLS}smsp__inst_executed.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__grid_size,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active \
    python /scratch/dwjj/wgv2dev/prof_new.py $T 2>&1 | grep -vE "^==PROF==|^ *$" | tail -22
done

for CFG in ${WS_CFGS:-}; do
  echo "=== F. WS=$CFG build"
  WG_V2_ONLY_PLAIN=1 WG_V2_WS=$CFG WG_V2_VERBOSE=1 python -c "
import torch
from experiments.exp_31_fast_spec.wg_read_v2 import _ext
_ext(torch.device('cuda'))" 2>&1 | grep -E "Used 1[0-9][0-9] reg|Used 2[0-9][0-9] reg|bytes stack frame, [1-9]|C75[0-9][0-9]|error" | sed 's/in the function.*//'
  echo "=== F. WS=$CFG check vs wg_read"
  WG_V2_ONLY_PLAIN=1 WG_V2_WS=$CFG timeout 180 python -m $M check --ns 1048576 --ts 1 16
  echo "=== F. WS=$CFG bench"
  WG_V2_ONLY_PLAIN=1 WG_V2_WS=$CFG timeout 240 python -m $M bench --ns 1048576 --ts 1 8 16 --arms old new ws --runs 3
done
echo "=== done"
