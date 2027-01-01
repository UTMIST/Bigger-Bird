#!/bin/bash
# wg_read_v2 FAST measurements (no kernel change), one bundled job, run from the SHARED checkout (read-only):
#   R. real 1M decoder (prefill-cache hit, exp 33 drafter, splitk linears; as exp31_stack PART=M):
#      graph-timed tree verify (PATHS + taps) vs PATHS without taps vs chain T = 16 / 13, the 32 reads alone
#      (recorded real queries) PATHS vs chain, per-layer reads; then zero-P tiles per layer / KV head under FAST's
#      stale running max. Saves the production call (paths, L0, capacity) for S / N.
#   S. synthetic PATHS cell: chain 16 / 13, PATHS chain / tree-like / production / bushy, two L0 phases, two caps
#   N. ncu of wg2_kernel: chain T = 16 vs the production PATHS call (synthetic data, production L0 / cap / tree)
# Scripts live outside the repo: $WGV2_DIR/wg_real.py, $WGV2_DIR/wg_paths_bench.py.
#   sbatch bigger_bird/runtime/fir/wgv2_paths.sbatch
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --job-name=wgv2-paths
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -o pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WG_V2_FAST=1
REPO=${WGV2_REPO:-/scratch/dwjj/utmist-bigger-bird}
WGV2_DIR=${WGV2_DIR:-/scratch/dwjj/wgv2dev}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR=${SLURM_TMPDIR:-/tmp}/torch_ext
cd "$REPO"
OUT=/scratch/dwjj/logs/wgv2_paths_${SLURM_JOB_ID}
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv

echo "=== R. real 1M decoder: verify / read timing + zero-P tiles"
timeout 2400 python "$WGV2_DIR/wg_real.py" ${OUT}_real.json ${OUT}_prod.pt 0
echo "real rc=$?"

echo "=== S. synthetic PATHS cell"
timeout 600 python "$WGV2_DIR/wg_paths_bench.py" bench ${OUT}_bench.json ${OUT}_prod.pt
echo "bench rc=$?"

STALLS=$(for s in barrier long_scoreboard short_scoreboard wait gmma math_pipe_throttle dispatch_stall not_selected mio_throttle lg_throttle; do printf "smsp__average_warps_issue_stalled_%s_per_issue_active.ratio," $s; done)
for ARM in chain16 paths_prod; do
  echo "=== N. ncu wg2_kernel $ARM (1M, production L0 / cap)"
  timeout 300 ncu --kernel-name regex:wg2_kernel --launch-skip 3 --launch-count 1 \
    --metrics ${STALLS}smsp__inst_executed.sum,gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__cycles_active.avg,sm__cycles_active.max,sm__cycles_elapsed.max,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,launch__registers_per_thread,launch__grid_size \
    python "$WGV2_DIR/wg_paths_bench.py" one $ARM ${OUT}_prod.pt 2>&1 | grep -vE "^==PROF==|^ *$" | tail -30
done
echo "=== done"
