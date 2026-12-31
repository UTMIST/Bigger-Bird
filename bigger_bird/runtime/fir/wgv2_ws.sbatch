#!/bin/bash
# wg_read_v2 warp-specialized (WG_V2_WS) variants, one bundled job: per config build (ptxas), bit-equality check vs
# wg_read, interleaved 1M bench against wg_read and the default exact build, and an ncu stall profile. Plain kernels
# only (WG_V2_ONLY_PLAIN=1). Compile-check new configs on a login node first (CPU nvcc), see HANDOFF wg_read_v2.
#   sbatch --export=ALL,WGV2_REPO=<checkout>,WS_CFGS="2:104:152 2:112:144" bigger_bird/runtime/fir/wgv2_ws.sbatch
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:18:00
#SBATCH --job-name=wgv2-ws
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -o pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
REPO=${WGV2_REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/scratch/dwjj/wgv2dev/torch_ext}
export WG_V2_ONLY_PLAIN=1
cd "$REPO"
M=experiments.exp_31_fast_spec.wg_read_v2
STALLS=$(for s in barrier long_scoreboard short_scoreboard wait gmma math_pipe_throttle dispatch_stall not_selected; do printf "smsp__average_warps_issue_stalled_%s_per_issue_active.ratio," $s; done)

for CFG in ${WS_CFGS:-2:104:152}; do
  echo "=== WS=$CFG build"
  WG_V2_WS=$CFG WG_V2_VERBOSE=1 python -c "
import torch
from experiments.exp_31_fast_spec.wg_read_v2 import _ext
_ext(torch.device('cuda'))" 2>&1 | grep -E "Used 1[0-9][0-9] reg|Used 2[0-9][0-9] reg|bytes stack frame, [1-9]|C75[0-9][0-9]|error" | sed 's/in the function.*//'
  echo "=== WS=$CFG check vs wg_read"
  WG_V2_WS=$CFG timeout 180 python -m $M check --ns 1048576 --ts 1 7 16
  echo "=== WS=$CFG bench (old / default exact / ws exact)"
  WG_V2_WS=$CFG timeout 240 python -m $M bench --ns 1048576 --ts 1 8 16 --arms old new ws --runs 3
  echo "=== WS=$CFG ncu (1M T=16)"
  WG_V2_WS=$CFG timeout 240 ncu --kernel-name regex:wg2_kernel --launch-skip 2 --launch-count 1 \
    --metrics ${STALLS}smsp__inst_executed.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__sass_inst_executed_op_local_ld.sum \
    python /scratch/dwjj/wgv2dev/prof_new.py 16 2>&1 | grep -vE "^==PROF==|^ *$" | tail -16
done
