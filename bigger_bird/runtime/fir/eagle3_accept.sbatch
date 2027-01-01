#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --job-name=eagle3-accept
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# EAGLE-3 vs TR+PLD vs Hybrid acceptance on DeepSeek-R1-Distill-Llama-8B (bf16), one full H100-80GB.
# Submit from the repo dir: cd /scratch/dwjj/utmist-bigger-bird && sbatch bigger_bird/runtime/fir/eagle3_accept.sbatch
set -eo pipefail

# torch 2.13.0+computecanada is linked against the cuda/13.2 libraries; arrow provides pyarrow for `datasets`.
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

# BB_QUANT=bf16 is required: off Modal the repo defaults to NF4 (experiments/exp_21_kascade/common.py).
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Do not overwrite PYTHONPATH: the Alliance python module uses it to expose module-provided packages (pyarrow).
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"

cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
EAGLE=/scratch/dwjj/models/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B
OUT=/scratch/dwjj/results/exp_22
mkdir -p "$OUT"

nvidia-smi
python -c "import torch, transformers, triton; print(torch.__version__, torch.version.cuda, transformers.__version__, triton.__version__, torch.cuda.get_device_name())"

python -m pytest -q tests/test_exp22_decode.py tests/test_exp22_eagle3.py

# Is the 3080's eagle-vs-tr_pld mismatch a real bug or a BF16 near-tie? Compares each arm to plain greedy and
# reports the logit margin at the first divergence. Must not abort the acceptance runs below.
python -m experiments.exp_22_decode_speed.diag_lossless --eagle-model "$EAGLE" \
    --out "$OUT/diag_lossless.json" || echo "diag_lossless failed (exit $?)"

# --verify-lossless is deliberately omitted: a lossless mismatch seen on the 3080 is still being
# diagnosed (possibly a numeric near-tie), and its assertion would abort the whole run.
python -m experiments.exp_22_decode_speed.spec_eagle3_eval \
    --eagle-model "$EAGLE" \
    --lengths 8k,32k,128k --include-short --n-docs 3 --max-new 256 --v3 --evict \
    --out "$OUT/eagle3_accept.json"

# Ablation: cap the drafter's KV at 2048 tokens (close to EAGLE-3's training window).
python -m experiments.exp_22_decode_speed.spec_eagle3_eval \
    --eagle-model "$EAGLE" \
    --lengths 8k,32k,128k --include-short --n-docs 3 --max-new 256 --v3 --evict \
    --eagle-max-kv 2048 \
    --out "$OUT/eagle3_accept_maxkv2048.json"
