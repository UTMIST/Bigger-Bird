#!/bin/bash
# CPU only. Offline check for the wg_read_v2 kt read: exp 33 drafter at verify budgets of 3 / 5 / 7 / 15 nodes
# (4 / 6 / 8 / 16 rows) at 512K and 1M, with the kt / FAST / wg_read read timings of job 11824977.
# Re-collects dyn_tree traces for the 12 trajectories at 512K / 1M (one worker each), then selects on even_dev and
# reports the held-out half. Driver: /scratch/dwjj/wgv2dev/kt_smallT.py (copy in the wg_read_v2 HANDOFF notes).
#SBATCH --account=def-guerzhoy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=240G
#SBATCH --time=0:35:00
#SBATCH --job-name=wgv2-kt-sim
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -o pipefail
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
REPO=${WGV2_REPO:-/scratch/dwjj/utmist-bigger-bird}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
D=/scratch/dwjj/wgv2dev/ktsim
mkdir -p $D
NP=12
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
pids=()
for i in $(seq 0 $((NP - 1))); do
  python /scratch/dwjj/wgv2dev/kt_smallT.py collect --eval /scratch/dwjj/results/exp_33/evalv2 \
    --drafter /scratch/dwjj/results/exp_33/ckpt/final --part $i --nparts $NP --out $D/p$i.pt > $D/p$i.log 2>&1 &
  pids+=($!)
done
for i in $(seq 0 $((NP - 1))); do
  wait "${pids[$i]}" || echo "worker $i failed"
  cat $D/p$i.log | tail -3
done
PARTS=$(ls $D/p*.pt | tr '\n' ',' | sed 's/,$//')
python /scratch/dwjj/wgv2dev/kt_smallT.py eval --parts "$PARTS" \
  --bench /scratch/dwjj/results/exp_33/bench_zs.json,/scratch/dwjj/results/exp_33/bench_fused.json --out $D/summary.json
