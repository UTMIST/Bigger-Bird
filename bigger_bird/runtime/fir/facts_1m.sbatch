#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# 1M follow-up-facts eval (exp 21) on Nemotron-8B-UltraLong, 4-bit TurboKV cache, dense vs exp 24 landmark sparse decode.
# Same 25 prompts (+10 long) as the stored Modal dense result facts_1m_turbo4u (91/100).
# Submit from the repo dir, one job per arm:
#   sbatch --job-name=facts1m-dense --export=ALL,ARM=dense bigger_bird/runtime/fir/facts_1m.sbatch
#   sbatch --job-name=facts1m-lm8k  --export=ALL,ARM=lm8k  bigger_bird/runtime/fir/facts_1m.sbatch
#   sbatch --job-name=facts1m-lm4k  --export=ALL,ARM=lm4k  bigger_bird/runtime/fir/facts_1m.sbatch
#   sbatch --job-name=lm-bench --time=0:45:00 --export=ALL,ARM=bench bigger_bird/runtime/fir/facts_1m.sbatch
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

# BB_QUANT=bf16 is required: off Modal the repo defaults to NF4 (experiments/exp_21_kascade/common.py).
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

LM='{"variant": "mean", "store": "fp8", "C": 32, "budget": BUDGET, "rescore": 1, "tail": true, "sink": 64, "window": 4096}'
COMMON="--arm turbo --kv-bits 4 --bytes 4848732 --start 5 --n 25 --long-n 10 --fp8"

case "${ARM:?set ARM=dense|lm8k|lm4k|bench}" in
  dense) python -m experiments.exp_21_kascade.eval_facts $COMMON --tag facts_1m_turbo4u_fir ;;
  lm8k)  python -m experiments.exp_21_kascade.eval_facts $COMMON --landmark "${LM/BUDGET/8192}" \
             --tag facts_1m_turbo_landmark_c32_8k ;;
  lm4k)  python -m experiments.exp_21_kascade.eval_facts $COMMON --landmark "${LM/BUDGET/4096}" \
             --tag facts_1m_turbo_landmark_c32_4k ;;
  bench) python -m pytest -q tests/test_exp24_integration.py tests/test_turbo_kv.py || echo "tests failed (exit $?)"
         python -m experiments.exp_24_landmark_sparse.bench_decode --n 131072 524288 1048576 \
             --budget 4096 8192 --tag bench_h100 ;;
  *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
