#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
#SBATCH --job-name=wgv2-dev
# wg_read_v2 dev loop (synthetic KV microbenches only): runs each script dropped into $Q/inbox (sorted),
# output -> $Q/done/<name>.out; exits when idle 10 min. Submit: sbatch bigger_bird/runtime/fir/wgv2_devserver.sbatch
set -o pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_EXTENSIONS_DIR=/scratch/dwjj/wgv2dev/torch_ext   # private build cache (other agents build their own)
REPO=${WGV2_REPO:-/scratch/dwjj/wgv2dev/repo}   # private code snapshot synced from the Mac (the shared copy may lag)
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
cd $REPO
Q=/scratch/dwjj/wgv2dev
mkdir -p $Q/inbox $Q/done $Q/run
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.sm,power.limit --format=csv
echo "SLURM_JOB_ID=$SLURM_JOB_ID" > $Q/alive
idle=0
while [ $idle -lt 600 ]; do
  f=$(ls $Q/inbox/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$f" ]; then sleep 5; idle=$((idle+5)); continue; fi
  idle=0
  b=$(basename $f .sh)
  mv $f $Q/run/$b.sh 2>/dev/null || continue     # another dev job took it
  echo "=== $(date +%T) run $b"
  (echo "JOB $SLURM_JOB_ID"; timeout 1500 bash $Q/run/$b.sh) > $Q/run/$b.out 2>&1; echo "EXIT $?" >> $Q/run/$b.out
  mv $Q/run/$b.out $Q/done/$b.out; mv $Q/run/$b.sh $Q/done/$b.sh
  echo "=== $(date +%T) done $b"
done
rm -f $Q/alive
