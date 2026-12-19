#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 full stack: exp 33 EAGLE-3 drafter (attach_drafter, fused round bookkeeping, lookup branch) + wg_read_v2
# FAST (WG_V2_FAST=1) + exp 32 split-K FP8 linears. Lossless (every arm match=True vs its own plain).
#   PART=S: H100 tests (ext hook / fused bookkeeping / wg2), then bench_honest at 128K + 512K
#   PART=M: bench_honest at 1M
#   PART=GA / GB: the 1M facts gate halves (items 0-9 + 10 long / items 10-24) with the drafter (--ext)
# bench_honest: 8 held-out prompts per length, 256 + 1024 tokens; arms plain, self-draft (default view), drafter
# tree+lookup (4,8,12,3) and pure tree (8,6,15,0), graph-timed round parts for predicted vs measured.
set -eo pipefail
: "${PART:?set PART=S, M, GA or GB}"
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
export WG_V2_FAST=1
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
CKPT=${CKPT:-/scratch/dwjj/results/exp_33/ckpt/final}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv
BENCH="python -m experiments.exp_31_fast_spec.bench_honest --lens 256 1024 --read-kernel wg2 --linears splitk \
  --drafter $CKPT --ext-arms 4,8,12,3;8,6,15,0"
case "$PART" in
  S)
    WG_V2_FAST=0 python -m pytest tests/test_exp31_ext_hook.py tests/test_exp31_ext_round.py \
      tests/test_exp31_paths_long.py tests/test_exp31_prefill_cache.py -q -rf --tb=line 2>&1 | tail -15
    python -m pytest tests/test_exp31_ext_hook.py tests/test_exp31_paths_long.py -q -rf --tb=line \
      -k "external_tree or fused_and_torch or extend_advances or paths_rows" 2>&1 | tail -8   # again on the FAST build
    $BENCH --tokens 131072 524288 --out "$OUT/exp31_stack_S${TAG}.json"
    ;;
  M)
    $BENCH --tokens 1048576 --out "$OUT/exp31_stack_M${TAG}.json"
    # prefill cache at scale: reload 2 of the 1M prompts saved above (read-only); plain_sha256 / first_token must
    # equal the computed run's, and prefill_cache.load_s vs compute_s is the reload saving
    $BENCH --tokens 1048576 --labels pg190,niahdoc0 --lens 256 --prefill-cache read \
      --out "$OUT/exp31_stack_M${TAG}_reload.json"
    ;;
  GA|GB)
    python - <<'PY'
import os, torch
src = "/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_5_25_10.pt"
d = "benchmarks/exp_21_kascade/phase5"
os.makedirs(d, exist_ok=True)
p = torch.load(src)
part = os.environ["PART"]                  # each half writes only its own slice (the halves run concurrently)
sl, name = (p[:10], "5_10_10") if part == "GA" else (p[10:], "15_15_0")
torch.save(sl, f"{d}/prompts_mk1_4848732_{name}.pt.tmp")
os.replace(f"{d}/prompts_mk1_4848732_{name}.pt.tmp", f"{d}/prompts_mk1_4848732_{name}.pt")
print("sliced idx", part, [x["idx"] for x in sl], flush=True)
PY
    if [ "$PART" = GA ]; then RANGE="--start 5 --n 10 --long-n 10"; else RANGE="--start 15 --n 15 --long-n 0"; fi
    python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 --bytes 4848732 $RANGE --fp8 \
      --decoder fastspec --gamma 0 --k-ws 0 --no-tail --read-kernel wg2 --linears splitk \
      --drafter "$CKPT" --ext 4,8,12,3 --prime-tail 1024 --prefill-cache on --tag "facts_1m_stack_part$PART"
    ;;
esac
