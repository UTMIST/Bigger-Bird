#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:59:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 33 jobs on one H100. Submit from the repo dir with STEP set:
#   sbatch --job-name=exp33-eval   --time=1:30:00 --export=ALL,STEP=eval   experiments/exp_33_long_drafter/fir_job.sbatch
#   sbatch --job-name=exp33-train0 --export=ALL,STEP=train,PART=0          experiments/exp_33_long_drafter/fir_job.sbatch
#   sbatch --job-name=exp33-fit    --export=ALL,STEP=fit                   experiments/exp_33_long_drafter/fir_job.sbatch
#   sbatch --job-name=exp33-sim    --export=ALL,STEP=sim                   experiments/exp_33_long_drafter/fir_job.sbatch
set -eo pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
R=/scratch/dwjj/results/exp_33
mkdir -p "$R"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ -z "${NOTEST:-}" ]; then
python -m pytest -q tests/test_exp33_taps.py tests/test_exp33_gen.py tests/test_exp33_spec.py tests/test_exp33_drafter.py \
    tests/test_exp33_data.py tests/test_exp33_sim.py tests/test_exp33_train.py tests/test_exp33_invariance.py tests/test_exp33_dflash.py tests/test_exp33_far.py tests/test_exp33_fused.py 2>&1 | tail -15
fi

for S in ${STEP:?}; do
case "$S" in
  eval)  python -m experiments.exp_33_long_drafter.gen_data --mode eval --minutes ${MINUTES:-80} --out $R/eval ;;
  train) python -m experiments.exp_33_long_drafter.gen_data --mode train --part ${PART:?} --nparts ${NPARTS:-2} \
             --seed $((3300 + ${PART})) --minutes ${MINUTES:-160} --out $R/train ;;
  trainsoft) python -m experiments.exp_33_long_drafter.gen_data --mode train --part 0 --nparts 1 --seed 3310 \
             --topk 32 --minutes ${MINUTES:-70} --out $R/train_soft ;;
  evalv2) python -m experiments.exp_33_long_drafter.gen_data --mode eval --eval-plan v2 --no-niah --max-new 1024 --extra-taps 9,23,30 --topk 32 \
             --minutes ${MINUTES:-75} --out $R/evalv2 ;;
  wait)  for i in $(seq 1 ${WAIT_MIN:-30}); do [ -e "${WAIT_FILE:?}" ] && break; sleep 60; done; ls -la "$WAIT_FILE" || true ;;
  fit)   python -m experiments.exp_33_long_drafter.train ${FIT_ARGS} ;;
  sim)   python -m experiments.exp_33_long_drafter.eval_accept ${SIM_ARGS} ;;
  fits)  IFS='|' read -ra FL <<< "${FIT_LIST:?}"; for f in "${FL[@]}"; do python -m experiments.exp_33_long_drafter.train $f; done ;;
  sims)  IFS='|' read -ra SL <<< "${SIM_LIST:?}"; for f in "${SL[@]}"; do python -m experiments.exp_33_long_drafter.eval_accept $f; done ;;
  bench) python -m experiments.exp_33_long_drafter.bench_draft ${BENCH_ARGS} ;;
  py)    python ${PY_ARGS:?} ;;
  far)   python -m experiments.exp_33_long_drafter.far_dump --drafter ${DRAFTER:-$HOME/keep/exp33_ckpt/final} \
             --out ${FAR_OUT:-$R/far} ${FAR_ARGS} ;;
  t31)   python -m pytest -q tests/test_exp31_ext_hook.py 2>&1 | tail -8 || true ;;
  spec)  python -m experiments.exp_33_long_drafter.spec_decode ${SPEC_ARGS} || echo "spec step failed (non-fatal)" ;;
esac
done
