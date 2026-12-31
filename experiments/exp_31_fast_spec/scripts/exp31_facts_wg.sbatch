#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31: 1M facts gate for read_kernel="wg" (the verify / plain read used by every step 2-3 result), split into two
# <= 1 h halves of the gate in exp31_facts_1m.sbatch (start 5, n 25, long 10): PART=A items 0-9 + their 10 long
# answers, PART=B items 10-24. The prompts are sliced from the cached 25-item file (no rebuild).
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
python - <<'PY'
import os, torch
src = "/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_5_25_10.pt"
d = "experiments/exp_21_kascade/results/phase5"
os.makedirs(d, exist_ok=True)
p = torch.load(src)
assert len(p) == 25 and all("long_ids" in x for x in p[:10]) and not any("long_ids" in x for x in p[10:])
torch.save(p[:10], f"{d}/prompts_mk1_4848732_5_10_10.pt")
torch.save(p[10:], f"{d}/prompts_mk1_4848732_15_15_0.pt")
print("sliced idx", [x["idx"] for x in p[:10]], [x["idx"] for x in p[10:]], flush=True)
PY
if [ "$PART" = A ]; then RANGE="--start 5 --n 10 --long-n 10"; else RANGE="--start 15 --n 15 --long-n 0"; fi
python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 --bytes 4848732 $RANGE --fp8 \
    --decoder fastspec --gamma 7 --n-dfwd 2 --hier-k 4 --k-ws 16 --read-kernel wg --tile-mode v8 \
    --tag "facts_1m_fastspec_wg_g7_d2_part$PART"
