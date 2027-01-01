#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31: ONE combined 1M facts gate for both arithmetic changes in the target:
# linears="splitk" (exp 32 FP8 split-K GEMV) and wg_read_v2's FAST build (WG_V2_FAST=1, ~2e-6 vs wg_read).
# Decoder: default lossless config (tree g12 d4 s3, frozen 8K evicted view at 1M, no tail).
# Pass: >= 19/25 needle, >= 90/100 facts, >= 3/10 long (the wg gate, HANDOFF 00H), and spec == its own plain
# (bench_honest match=True, 1M NIAH prompts, 256 tokens, same splitk + FAST target).
# The gate is the 25 + 10 set of exp31_facts_1m.sbatch in two <= 1 h halves:
#   PART=A: facts items 0-9 + their 10 long answers, then lossless check on niahdoc0;
#   PART=B: facts items 10-24, the lossless check on niahdoc1, then the wg2 EXACT check (H100 tests: wg2 tokens ==
#           wg tokens; bench_honest 1M niahdoc0 match=True with the exact default build).
set -eo pipefail
: "${PART:?set PART=A or PART=B}"
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv
python - <<'PY'
import os, torch
src = "/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_5_25_10.pt"
d = "experiments/exp_21_kascade/results/phase5"
os.makedirs(d, exist_ok=True)
p = torch.load(src)
assert len(p) == 25 and all("long_ids" in x for x in p[:10]) and not any("long_ids" in x for x in p[10:])
part = os.environ["PART"]                  # each half writes only its own slice (the halves run concurrently)
sl, name = (p[:10], "5_10_10") if part == "A" else (p[10:], "15_15_0")
torch.save(sl, f"{d}/prompts_mk1_4848732_{name}.pt.tmp")
os.replace(f"{d}/prompts_mk1_4848732_{name}.pt.tmp", f"{d}/prompts_mk1_4848732_{name}.pt")
print("sliced idx", part, [x["idx"] for x in sl], flush=True)
PY
if [ "$PART" = A ]; then RANGE="--start 5 --n 10 --long-n 10"; LOSSLESS=niahdoc0; else RANGE="--start 15 --n 15 --long-n 0"; LOSSLESS=niahdoc1; fi
echo "== gate half $PART: splitk + wg2 FAST"
WG_V2_FAST=1 python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 --bytes 4848732 $RANGE --fp8 \
    --decoder fastspec --gamma 12 --n-dfwd 4 --hier-k 4 --tree-sib 3 --k-ws 16 --read-kernel wg2 --tile-mode v8 \
    --draft-view evict --ev-keep 8192 --no-tail --linears splitk \
    --tag "facts_1m_fastspec_splitk_wg2fast_g12_d4_s3_part$PART"
echo "== lossless: splitk + wg2 FAST, spec vs its own plain, 1M $LOSSLESS"
WG_V2_FAST=1 python -m experiments.exp_31_fast_spec.bench_honest --tokens 1048576 --lens 256 --max-exp33 0 \
    --labels "$LOSSLESS" --linears splitk --read-kernel wg2 --out "$OUT/exp31_combo_lossless_$PART.json"
if [ "$PART" = B ]; then
  echo "== wg2 EXACT (default build): H100 tests, then 1M match check"
  python -m pytest tests/test_exp31_fast_spec.py -q -rs -k "wg2" 2>&1 | tail -5 || echo "WG2 PYTEST FAILED"
  python -m experiments.exp_31_fast_spec.bench_honest --tokens 1048576 --lens 256 --max-exp33 0 \
      --labels niahdoc0 --read-kernel wg2 --out "$OUT/exp31_wg2_exact_1m.json"
fi
