#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 34 outside baseline: vLLM 0.28.0 AR / EAGLE-3 / DFlash / FOLD+DFlash vs our plain greedy, batch 1, one H100,
# on exp 31 bench_honest's held-out prompts (exp 33 eval_plan_v2, 6 per length).
#   sbatch --job-name=exp34-vllm --export=ALL,LENS="131072",ARMS="ar_bf16 ar_fp8 eagle3 dflash fold" \
#       experiments/exp_34_vllm_baseline/fir_vllm.sbatch
# Stages: requests + our greedy run in the bb venv; every vLLM arm is its own process in /scratch/dwjj/venvs/vllm.
set -o pipefail
R=/scratch/dwjj/results/exp_34
M=/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct
DF=/scratch/dwjj/models/LLaMA3.1-8B-Instruct-DFlash-UltraChat
E3=/scratch/dwjj/models/EAGLE3-LLaMA3.1-Instruct-8B
# Same drafter with config.json max_position_embeddings raised to 1,050,000 (weights symlinked). This is what FOLD's
# DraftRopeCache hf_overrides callable does; vLLM 0.28's FP8 path rejects a callable hf_overrides, so FP8 arms use this.
# fold_fp8 (FP8 KV) fails in FOLD's drafter attention ("query and key must have the same dtype"); fold_w8 = FP8 weights,
# BF16 KV.
DFM=/scratch/dwjj/models/DFlash-UltraChat-maxpos1M
LENS=${LENS:-131072}
ARMS=${ARMS:-ar_bf16 ar_fp8 eagle3 dflash fold}
mkdir -p $R
cd /scratch/dwjj/utmist-bigger-bird
nvidia-smi --query-gpu=name,memory.used --format=csv

# ---- bb venv: requests (same prompts as exp 31 bench_honest) and our own greedy decode
(
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
python -m experiments.exp_34_vllm_baseline.make_requests --lengths $LENS --new 256 1024 --out-dir $R
if [ -z "$SKIP_OURS" ]; then
  for L in $LENS; do
    test -s $R/ours_${L}_1024.jsonl || python -m experiments.exp_34_vllm_baseline.our_greedy \
        --inputs $R/requests_${L}_1024.jsonl --output $R/ours_${L}_1024.jsonl
  done
fi
)

# ---- vllm venv
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/${VCUDA:-12.9}
unset PYTHONPATH
source /scratch/dwjj/venvs/vllm/bin/activate
export CUDA_HOME=$(dirname $(dirname $(which nvcc))) HF_HOME=/scratch/dwjj/hf_cache VLLM_CACHE_ROOT=/scratch/dwjj/vllm_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Run outside the repo: its top-level kernels/ package shadows HF `kernels`, which vLLM's model registry imports
# (engine subprocesses put the cwd on sys.path).
REPO=/scratch/dwjj/utmist-bigger-bird
mkdir -p /scratch/dwjj/vllm_run && cd /scratch/dwjj/vllm_run
python -c "import kernels; assert not kernels.__file__.startswith('$REPO'), kernels.__file__"
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda, 'CUDA_HOME', '$CUDA_HOME')"
RUN="python $REPO/experiments/exp_34_vllm_baseline/run_vllm.py --target $M"
for L in $LENS; do
  ML=$((L + 2048))
  if [ "$L" -gt 262144 ]; then NEWS="1024"; else NEWS="256 1024"; fi
  for N in $NEWS; do
    IN=$R/requests_${L}_${N}.jsonl
    for ARM in $ARMS; do
      OUT=$R/vllm_${ARM}_${L}_${N}.jsonl
      test -s $OUT && continue
      echo "=== $ARM L=$L new=$N $(date +%T)"
      case $ARM in
        ar_bf16)   $RUN --max-model-len $ML --inputs $IN --output $OUT ;;
        ar_bf16kv8) $RUN --max-model-len $ML --kv-cache-dtype fp8 --inputs $IN --output $OUT ;;
        ar_fp8)    $RUN --max-model-len $ML --quantization fp8 --kv-cache-dtype fp8 --inputs $IN --output $OUT ;;
        eagle3)    $RUN --max-model-len $ML --drafter $E3 --method eagle3 --num-speculative-tokens ${E3N:-4} \
                       --inputs $IN --output $OUT ;;
        dflash)    $RUN --max-model-len $ML --drafter $DF --method dflash --num-speculative-tokens 9 \
                       --draft-max-position $ML --inputs $IN --output $OUT ;;
        fold)      $RUN --max-model-len $ML --drafter $DF --method dflash --num-speculative-tokens 9 \
                       --draft-max-position $ML --fold-window 2048 --inputs $IN --output $OUT ;;
        dflash_fp8) $RUN --max-model-len $ML --quantization fp8 --kv-cache-dtype fp8 --drafter $DFM --method dflash \
                       --num-speculative-tokens 9 --inputs $IN --output $OUT ;;
        fold_fp8)  $RUN --max-model-len $ML --quantization fp8 --kv-cache-dtype fp8 --drafter $DFM --method dflash \
                       --num-speculative-tokens 9 --fold-window 2048 --inputs $IN --output $OUT ;;
        fold_w8)   $RUN --max-model-len $ML --quantization fp8 --gpu-memory-utilization ${GMU:-0.9} --drafter $DFM \
                       --method dflash --num-speculative-tokens 9 --fold-window 2048 --inputs $IN --output $OUT ;;
        fold_kv8)  $RUN --max-model-len $ML --kv-cache-dtype fp8 --drafter $DF --method dflash \
                       --num-speculative-tokens 9 --draft-max-position $ML --fold-window 2048 --inputs $IN --output $OUT ;;
      esac 2>&1 | grep -v -E "it/s\]|Loading safetensors|^\s*$" | tail -40
      echo "=== $ARM exit ${PIPESTATUS[0]} $(date +%T)"
    done
  done
  args=""
  for f in $R/vllm_*_${L}_*.jsonl; do b=$(basename $f .jsonl); args="$args ${b#vllm_}=$f"; done
  python $REPO/experiments/exp_34_vllm_baseline/compare.py --ref $R/ours_${L}_1024.jsonl \
      --arms ours_1024=$R/ours_${L}_1024.jsonl $args --out $R/compare_${L}.json || true
done
