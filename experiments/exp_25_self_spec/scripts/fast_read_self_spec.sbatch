#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 25 with the fast causal read (experiments/exp_25_self_spec/fast_read.py, TurboSelfSpec(read_kernel="cuda")):
# per-layer microbench (old Triton read vs new CUDA read) and the end-to-end self-spec benchmark on Nemotron-8B-1M
# FP8, one H100. Same prompts as turbo_self_spec.sbatch (read from the main repo copy's prompt cache).
# Submit from the repo copy to run (its code is used):
#   sbatch --job-name=frss-test --export=ALL,ARM=test experiments/exp_25_self_spec/scripts/fast_read_self_spec.sbatch   # tests, microbench, 128K
#   sbatch --job-name=frss-long --export=ALL,ARM=long experiments/exp_25_self_spec/scripts/fast_read_self_spec.sbatch   # 512K + 1M
# Optional: READ=cuda|triton (READS="cuda triton": both, long arm) TOKENS=".." GAMMA=".." NPROMPTS=.. MAXNEW=.. TAG=..
#   PREFILL=auto|vs|dense (long arm)
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_DEFAULT_FP_FUSION=1
export TORCH_EXTENSIONS_DIR=/scratch/dwjj/fast_read/ext          # the CUDA extension builds once (~1 min) here
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_25_fast_read
PROMPTS=/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_25_self_spec/prompts
mkdir -p "$OUT"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

READ=${READ:-cuda}
GAMMA=${GAMMA:-2 3 4 6}
MAXNEW=${MAXNEW:-256}
TAG=${TAG:-fastread}

case "${ARM:?set ARM=test|long}" in
  test)
    python -m pytest -q tests/test_exp25_fast_read.py tests/test_exp25_turbo_self_spec.py || echo "tests failed (exit $?)"
    python -m experiments.exp_25_self_spec.bench_fast_read --n 131072 524288 1048576 --t 1 2 3 4 5 6 7 8 \
        --out "$OUT/fast_read_microbench_h100.json"
    python -m experiments.exp_25_self_spec.bench_turbo_self_spec --fp8 --read-kernel $READ --tokens ${TOKENS:-131072} \
        --n-prompts ${NPROMPTS:-2} --max-new $MAXNEW --gamma $GAMMA --prompt-cache $PROMPTS \
        --out "$OUT/turbo_selfspec_${TAG}_${READ}_${TOKENS:-131072}_fp8.json" ;;
  long)  # one process per (read kernel, length); prefill auto: dense up to 140K tokens, else vs (as exp 25 v3)
    for R in ${READS:-$READ}; do
      for T in ${TOKENS:-524288 1048576}; do
        python -m experiments.exp_25_self_spec.bench_turbo_self_spec --fp8 --read-kernel $R --prefill ${PREFILL:-auto} \
            --tokens $T --n-prompts ${NPROMPTS:-2} --max-new $MAXNEW --gamma $GAMMA --prompt-cache $PROMPTS \
            --out "$OUT/turbo_selfspec_${TAG}_${R}_${T}_fp8.json" || echo "run $R $T failed (exit $?)"
      done
    done ;;
  *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
