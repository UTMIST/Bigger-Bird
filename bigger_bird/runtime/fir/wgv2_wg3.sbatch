#!/bin/bash
# wg_read_v2 flagged "wg3" read (WG_V2_WG3=1: 3 CTAs / SM, bulk-copy K / V rings, Q / P in SMEM), one bundled job:
#   A. ptxas report, then a 2-minute smoke call (a hang or launch error stops the job here)
#   B. pytest: the wg3 tests + the default build's bit-equality test (default build unchanged)
#   C. default build still bit-identical to wg_read (1M, T = 1 / 16)
#   D. numerics vs an FP64 reference (exact / FAST / wg3)
#   E. interleaved bench at 512K / 1M x T = 1 / 8 / 16 (old / exact / FAST / wg3), 2 reps
#   F. ncu of wg3 at 1M (T = 16, T = 1)
# Compile-check on a login node first (CPU nvcc; see HANDOFF wg_read_v2).
#   sbatch --export=ALL,WGV2_REPO=<checkout> bigger_bird/runtime/fir/wgv2_wg3.sbatch
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:40:00
#SBATCH --job-name=wgv2-wg3
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -o pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
REPO=${WGV2_REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/scratch/dwjj/wgv2dev/torch_ext}
cd "$REPO"
M=experiments.exp_31_fast_spec.wg_read_v2
OUT=/scratch/dwjj/logs/wgv2_wg3_${SLURM_JOB_ID}
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv
STALLS=$(for s in barrier long_scoreboard short_scoreboard wait gmma math_pipe_throttle dispatch_stall not_selected mio_throttle lg_throttle; do printf "smsp__average_warps_issue_stalled_%s_per_issue_active.ratio," $s; done)

echo "=== A. wg3 build (ptxas)"
WG_V2_VERBOSE=1 python -c "
import torch
from experiments.exp_31_fast_spec.wg_read_v2 import _w3_ext
_w3_ext(torch.device('cuda'))" 2>&1 | grep -E "Compiling entry.*wg3_kernel|registers|spill|C75[0-9][0-9]|error" | sed 's/_ZN.*wg3_kernelILb\([01]\).*/wg3<PATHS=\1>/'
echo "=== A. smoke (1M T = 16 and a PATHS call vs the default build)"
WG_V2_WG3=0 timeout 180 python - <<'EOF'
import os, torch
from bigger_bird.attention.turbo_kv import TurboQuantizer
from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode, paths_from_parents
hk, h, d = 8, 32, 128
quant = TurboQuantizer(d, 4, "cuda", seed=0)
rot = quant.rot.float().contiguous()
for n, t, tree in ((1048576, 16, None), (40000 + 37, 12, [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7])):
    cap = -(-(n + 64) // 64) * 64             # 16-byte aligned norm rows (else wg3 falls back)
    kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
    kn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
    vn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
    length = torch.tensor([n], dtype=torch.int64, device="cuda")
    q = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
    kw = dict(scale=d ** -0.5, length=length, return_lse=True)
    if tree:
        kw["paths"] = paths_from_parents(tree, "cuda")
    a, la = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, **kw)
    os.environ["WG_V2_WG3"] = "1"
    b, lb = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, **kw)
    torch.cuda.synchronize()
    os.environ["WG_V2_WG3"] = "0"
    print(f"smoke N={n} T={t} paths={tree is not None}: finite {bool(torch.isfinite(b).all())} "
          f"max|d out| {(a.float() - b.float()).abs().max().item():.3g} max|d lse| {(la - lb).abs().max().item():.3g}",
          flush=True)
EOF
SMOKE=$?
echo "smoke rc=$SMOKE"
if [ $SMOKE -ne 0 ]; then echo "=== smoke failed: stopping"; exit 1; fi

echo "=== B. pytest (wg3 tests + default-build bit-equality)"
timeout 900 python -m pytest -q tests/test_exp31_wg_read_v2.py -k "wg3 or bit_equal" 2>&1 | tail -15

echo "=== C. default build vs wg_read"
timeout 300 python -m $M check --ns 1048576 --ts 1 16

echo "=== D. numerics vs FP64"
timeout 600 python -m $M numerics --ns 131072 1048576 --ts 1 4 16 --qscales 1 16 --arms new fast wg3 \
  --out ${OUT}_numerics.json

for R in 1 2; do
  echo "=== E. bench rep $R"
  timeout 420 python -m $M bench --ns 524288 1048576 --ts 1 8 16 --runs 5 --iters 20 \
    --arms old new fast wg3 --out ${OUT}_bench_r$R.json
done

for T in 16 1; do
  echo "=== F. ncu wg3 1M T=$T"
  WG_V2_WG3=1 timeout 300 ncu --kernel-name regex:wg3_kernel --launch-skip 2 --launch-count 1 \
    --metrics ${STALLS}smsp__inst_executed.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__grid_size,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active \
    python /scratch/dwjj/wgv2dev/prof_new.py $T 2>&1 | grep -vE "^==PROF==|^ *$" | tail -24
done
echo "=== done"
