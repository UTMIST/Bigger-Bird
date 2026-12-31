#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 honest benchmark after the state-leak fixes (bench_honest.py: one fixed config, 8 prompts per length,
# 256 + 1024 tokens, offline-acceptance dumps for sim_accept.py). PART=A: 128K + 512K; PART=B: 1M; PART=P: the
# paired multi-turn check (5 facts prompts at 1M, fastspec-plain vs the fixed spec config, 0 text diffs expected);
# PART=C: the long-generation study (bench_long.py); PART=V: view confirmation on the sim's report half.
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_EXTENSIONS_DIR=${SLURM_TMPDIR:-/tmp}/torch_ext
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
mkdir -p "$OUT"
if [ "$PART" = A ] || [ "$PART" = B ]; then
  if [ "$PART" = A ]; then TOK="131072 524288"; else TOK="1048576"; fi
  python -m experiments.exp_31_fast_spec.bench_honest --tokens $TOK ${LINEARS:+--linears $LINEARS} \
    ${SLICE:+--slice $SLICE} --dump "$OUT/dumps${TAG}" --out "$OUT/exp31_honest_${PART}${SLICE:+_${SLICE/:/-}}${TAG}.json"
elif [ "$PART" = V ]; then
  # confirm the sim's view pick on the report half (sim_accept.split_labels): frozen vs refreshed evicted views
  python -m experiments.exp_31_fast_spec.bench_honest --tokens 131072 524288 1048576 \
    --labels code4,niahdoc0,pg190,wiki3 --extra-views ev0_dyn64 ev8k_gen_dyn16 ${LINEARS:+--linears $LINEARS} \
    --out "$OUT/exp31_honest_V${TAG}.json"
elif [ "$PART" = P ]; then
  python - <<'PY'
import torch
d = "experiments/exp_21_kascade/results/phase5"
p = torch.load(f"{d}/prompts_mk1_4848732_5_10_10.pt")
torch.save([{k: v for k, v in x.items() if k != "long_ids"} for x in p[:5]], f"{d}/prompts_mk1_4848732_5_5_0.pt")
PY
  COMMON="--arm turbo --kv-bits 4 --bytes 4848732 --start 5 --n 5 --long-n 0 --fp8 --read-kernel wg --k-ws 16 \
    --draft-view evict --ev-keep 8192 --no-tail ${LINEARS:+--linears $LINEARS}"
  python -m experiments.exp_21_kascade.eval_facts $COMMON --decoder fastspec-plain --tag "paired_plain${TAG}"
  python -m experiments.exp_21_kascade.eval_facts $COMMON --decoder fastspec --gamma 12 --n-dfwd 4 --hier-k 4 \
    --tree-sib 3 --tag "paired_spec${TAG}"
  python - <<PY
import json
d = "experiments/exp_21_kascade/results/phase5"
a, b = (json.load(open(f"{d}/paired_{x}${TAG}.json")) for x in ("plain", "spec"))
fa, fb = (next(iter(r["facts"].values())) for r in (a, b))
diffs = n = 0
for x, y in zip(fa, fb):
    outs = [(x["needle_output"], y["needle_output"])] + [(u["output"], v["output"]) for u, v in zip(x["facts"], y["facts"])]
    n += len(outs)
    for u, v in outs:
        if u != v:
            diffs += 1
            print("DIFF idx", x["idx"], repr(u[:120]), "|", repr(v[:120]))
print(f"PAIRED: {len(fa)} prompts, {n} answers, {diffs} text diffs; plain {a['decode_summary']}; spec {b['decode_summary']}")
PY
elif [ "$PART" = C ]; then
  mkdir -p experiments/exp_31_fast_spec/results/prompts
  python -m experiments.exp_31_fast_spec.bench_long --tokens 131072 1048576 --max-new 2048 \
    ${LINEARS:+--linears $LINEARS} --out "$OUT/exp31_long${TAG}.json"
fi
