#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 25: self-speculative decoding entirely on the 4-bit TurboKV cache (experiments/exp_25_self_spec/turbo_self_spec.py)
# on Nemotron-8B-UltraLong-1M, one H100. Per prompt: plain one-token turbo greedy vs landmark-draft self-speculation
# (gamma 2 / 3 / 4) on the same cache: tokens per verify, ms per token, token match vs plain (divergences diagnosed).
# Submit from the repo dir:
#   sbatch --job-name=tss-test --time=1:00:00 --export=ALL,ARM=test experiments/exp_25_self_spec/scripts/turbo_self_spec.sbatch   # tests + 128K
#   sbatch --job-name=tss-long --export=ALL,ARM=long experiments/exp_25_self_spec/scripts/turbo_self_spec.sbatch                 # 512K + 1M
# Optional overrides: TOKENS="..." GAMMA="..." NPROMPTS=.. MAXNEW=.. WEIGHTS=fp8|bf16 TAG=.. (file name prefix)
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

# BB_QUANT=bf16 is required: off Modal the repo defaults to NF4 (experiments/exp_21_kascade/common.py).
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_25
mkdir -p "$OUT"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

WEIGHTS=${WEIGHTS:-fp8}
W=$([ "$WEIGHTS" = fp8 ] && echo --fp8 || true)
GAMMA=${GAMMA:-2 3 4}
MAXNEW=${MAXNEW:-256}

case "${ARM:?set ARM=test|long}" in
  test)
    python -m pytest -q tests/test_exp25_turbo_self_spec.py || echo "turbo self-spec tests failed (exit $?)"
    python -m experiments.exp_25_self_spec.bench_turbo_self_spec $W --tokens ${TOKENS:-131072} \
        --n-prompts ${NPROMPTS:-2} --max-new $MAXNEW --gamma $GAMMA \
        --out "$OUT/turbo_selfspec_${TAG:+${TAG}_}${TOKENS:-131072}_${WEIGHTS}.json" ;;
  long)
    # every prompt prefilled with eval_facts' v3 "vs" attention (as the 1M facts eval); each length its own file
    for T in ${TOKENS:-524288 1048576}; do
      python -m experiments.exp_25_self_spec.bench_turbo_self_spec $W --prefill vs --tokens $T \
          --n-prompts ${NPROMPTS:-2} --max-new $MAXNEW --gamma $GAMMA \
          --out "$OUT/turbo_selfspec_${TAG:+${TAG}_}${T}_${WEIGHTS}.json"
    done ;;
  *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
