#!/bin/bash
# End-to-end long-context prefill + decode on one Trillium H100 (80 GB): Nemotron UltraLong 4M, lean layer-by-layer
# prefill, KV eviction, RULER-style prompts. Runs experiments.prefill.scale_1m once per kernel in IMPLS on the same prompts, so
# the kernels are compared end to end (prefill time, generated ids, accuracy, peak memory).
#
#   cd <checkout under $SCRATCH>
#   sbatch --partition=debug experiments/prefill/scale_1m_trillium.sbatch [PLAN] [ARMS] [IMPLS] [KERNEL] [TASK]
#
# Defaults: PLAN 4900000:2 (2 prompts of ~990K tokens), ARMS v3_evict,v3sqrt_evict, IMPLS "v7 v8",
# KERNEL 64,64,4,2 (block_m 64, no TMA: fastest on the H100), TASK niah_multikey_1.
# Needs the checkpoint at $SCRATCH/models/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct (revision 02ae0431).
# 1M fits in 80 GB (stage C peaks on the B200: 49 GB fixed, 53 GB sqrt(n)); 2M+ sqrt(n) does not.
# Results: $SCRATCH/bb-results/budget/s1m_<impl>_<jobid>.json.
#SBATCH --job-name=scale-1m
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=2:00:00
#SBATCH --account=def-guerzhoy
#SBATCH --output=scale_1m_%j.out

set -euo pipefail
PLAN="${1:-4900000:2}"
ARMS="${2:-v3_evict,v3sqrt_evict}"
IMPLS="${3:-v7 v8}"
KERNEL="${4:-64,64,4,2}"
TASK="${5:-niah_multikey_1}"

module load StdEnv/2023 gcc arrow cuda/12.6 python/3.11.5
cd "${SLURM_SUBMIT_DIR}"
if [[ -f "${SCRATCH}/r1-venv/bin/activate" ]]; then source "${SCRATCH}/r1-venv/bin/activate"; else source .venv/bin/activate; fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${SCRATCH}/.cache/triton"  # $HOME is read-only on compute nodes
export BB_RESULTS="${SCRATCH}/bb-results"
export BB_MODEL=nemotron4m
mkdir -p "${TRITON_CACHE_DIR}" "${BB_RESULTS}/budget"
nvidia-smi --query-gpu=name,memory.total --format=csv

check=262144   # lean-vs-HF logits check (~52K tokens) on the first kernel only
tags=()
for impl in ${IMPLS}; do
  tag="s1m_${impl}_${SLURM_JOB_ID}"
  tags+=("${tag}")
  echo "=== ${impl} (${tag})"
  python -m experiments.prefill.scale_1m --lean --lean-check-bytes "${check}" --task "${TASK}" --arms "${ARMS}" \
    --plan "${PLAN}" --kernel-impl "${impl}" --kernel "${KERNEL}" --tag "${tag}"
  check=0
done

python - "${BB_RESULTS}/budget" "${tags[@]}" <<'EOF'
import json, sys
from pathlib import Path
root, tags = Path(sys.argv[1]), sys.argv[2:]
reps = {t: json.loads((root / f"{t}.json").read_text()) for t in tags}
base = tags[0]
for t, rep in reps.items():
    print(t, rep["kernel"], rep["gpu"], "lean_check:", {k: v.get("same_argmax") for k, v in rep.get("lean_check", {}).items()
                                                     if isinstance(v, dict)})
for i, row in enumerate(reps[base]["rows"]):
    for arm, r0 in row["results"].items():
        if "prefill_s" not in r0:
            continue
        line = [f"idx {row['idx']} {row['tokens']} tok {arm}:"]
        for t in tags:
            r = reps[t]["rows"][i]["results"][arm]
            line.append(f"{t.split('_')[1]} prefill {r['prefill_s']:.1f}s decode {r['decode_ms_per_token']:.1f}ms "
                        f"peak {r['peak_gb']:.1f}GB exact {r.get('exact')} same_text {r.get('generated') == r0.get('generated')}")
        print("  ".join(line))
EOF
