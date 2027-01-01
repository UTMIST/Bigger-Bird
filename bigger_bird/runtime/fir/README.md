# Fir (Alliance) runs

Setup on Fir:

- Repo copy: `/scratch/dwjj/utmist-bigger-bird`
- venv: `/scratch/dwjj/venvs/bb`. Load these modules first: `module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0`
- Weights: `/scratch/dwjj/models/DeepSeek-R1-Distill-Llama-8B` and `/scratch/dwjj/models/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B`
- Logs: `/scratch/dwjj/logs`. Results: `/scratch/dwjj/results/exp_22`

Fir purges old files from scratch automatically, so copy results back soon after a run.

## Submit

```bash
ssh fir
cd /scratch/dwjj/utmist-bigger-bird
sbatch bigger_bird/runtime/fir/eagle3_accept.sbatch
```

## Check

```bash
squeue -u dwjj                           # queue state
sshare -U                                # fair-share usage for def-guerzhoy
tail -f /scratch/dwjj/logs/eagle3-accept-<jobid>.out
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
```

## Fetch results (from the Mac)

```bash
rsync -av fir:/scratch/dwjj/results/exp_22/ experiments/exp_22_decode_speed/results/fir/
scp fir:/scratch/dwjj/logs/eagle3-accept-<jobid>.out .
```

## Re-sync code (from the Mac, in the repo root)

```bash
COPYFILE_DISABLE=1 tar --exclude=.git --exclude=manuscript --exclude=__pycache__ -czf - . \
  | ssh fir 'tar -xzf - -C /scratch/dwjj/utmist-bigger-bird'
```
