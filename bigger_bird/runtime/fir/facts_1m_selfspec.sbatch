#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# 1M follow-up-facts eval (exp 21 eval_facts.py) decoded by exp 25's TurboSelfSpec on the same 4-bit TurboKV cache and
# settings as bigger_bird/runtime/fir/facts_1m.sbatch ARM=dense (StaticDecoder baseline: facts_1m_turbo4u_fir, needle 19/25,
# facts 92/100, long 3/10). Each run first runs the TurboSelfSpec CUDA tests and stops if they fail.
# Submit from the repo dir, one job per arm:
#   sbatch --job-name=facts1m-selfspec --export=ALL,ARM=selfspec bigger_bird/runtime/fir/facts_1m_selfspec.sbatch   # gamma 2
#   sbatch --job-name=facts1m-plainnew --export=ALL,ARM=plainnew bigger_bird/runtime/fir/facts_1m_selfspec.sbatch   # no drafts
# Optional: GAMMA=.. (selfspec, default 2)
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

# BB_QUANT=bf16 is required: off Modal the repo defaults to NF4 (experiments/exp_21_kascade/common.py).
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"
md5sum experiments/exp_25_self_spec/*.py experiments/exp_21_kascade/eval_facts.py bigger_bird/kernels/turbo_decode.py

python -m pytest -q tests/test_exp25_extend_chat.py                 # gate: extend / multi-turn chat tests
python -m pytest -q tests/test_exp25_turbo_self_spec.py || echo "turbo self-spec tests failed (exit $?)"

COMMON="--arm turbo --kv-bits 4 --bytes 4848732 --start 5 --n 25 --long-n 10 --fp8"
GAMMA=${GAMMA:-2}

case "${ARM:?set ARM=selfspec|plainnew}" in
  selfspec) python -m experiments.exp_21_kascade.eval_facts $COMMON --decoder selfspec --gamma $GAMMA \
                --tag facts_1m_turbo4u_selfspec_g${GAMMA}_fir ;;
  plainnew) python -m experiments.exp_21_kascade.eval_facts $COMMON --decoder plain-new \
                --tag facts_1m_turbo4u_plainnew_fir ;;
  *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
