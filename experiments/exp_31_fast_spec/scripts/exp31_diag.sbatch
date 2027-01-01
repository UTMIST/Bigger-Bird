#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31: why did the exp 33 drafter arms give match=False (job 11729251)? H100 tests with failure names, then
# diag_ext_match at 128K across target builds: wg (old) / wg2 exact / wg2 FAST, exp31 vs splitk linears.
set -o pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
for F in 0 1; do
  echo "== tests WG_V2_FAST=$F"
  WG_V2_FAST=$F python -m pytest tests/test_exp31_ext_hook.py tests/test_exp31_ext_round.py -q -rf --tb=line 2>&1 \
    | grep -E "^FAILED|passed|failed|^E |Error" | head -30
done
D="python -m experiments.exp_31_fast_spec.diag_ext_match --tokens 131072 --label pg190"
echo "== diag wg exp31";        WG_V2_FAST=0 $D --read-kernel wg  --linears exp31  --out $OUT/diag_wg_exp31.json
echo "== diag wg2 exact exp31"; WG_V2_FAST=0 $D --read-kernel wg2 --linears exp31  --out $OUT/diag_wg2x_exp31.json
echo "== diag wg2 FAST splitk"; WG_V2_FAST=1 $D --read-kernel wg2 --linears splitk --out $OUT/diag_wg2f_splitk.json
echo "== diag wg exp31 1M";     WG_V2_FAST=0 python -m experiments.exp_31_fast_spec.diag_ext_match --tokens 1048576 \
  --label pg190 --read-kernel wg --linears exp31 --out $OUT/diag_wg_exp31_1m.json
