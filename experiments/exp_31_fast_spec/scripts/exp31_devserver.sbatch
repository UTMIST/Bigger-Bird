#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:59:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 dev loop: runs each script dropped into $Q/inbox (sorted), output -> $Q/done/<name>.out; exits when idle 15 min.
set -o pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=${DEV_REPO:-/scratch/dwjj/utmist-bigger-bird}   # DEV_REPO: a code-only copy, so a running batch job's sources stay fixed
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}   # keep the arrow module's pyarrow path
cd $REPO
Q=/scratch/dwjj/exp31dev
mkdir -p $Q/inbox $Q/done $Q/run
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv
idle=0
while [ $idle -lt 900 ]; do
  f=$(ls $Q/inbox/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$f" ]; then sleep 5; idle=$((idle+5)); continue; fi
  idle=0
  b=$(basename $f .sh)
  mv $f $Q/run/$b.sh
  echo "=== $(date +%T) run $b"
  timeout 1200 bash $Q/run/$b.sh > $Q/run/$b.out 2>&1; echo "EXIT $?" >> $Q/run/$b.out
  mv $Q/run/$b.out $Q/done/$b.out; mv $Q/run/$b.sh $Q/done/$b.sh
  echo "=== $(date +%T) done $b"
done
