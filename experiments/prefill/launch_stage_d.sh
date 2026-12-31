#!/bin/bash
# Stage D round 1 (BUDGET_RD.md D.1): BABILong qa1-qa5 at 128K, 16 prompts per task (two jobs of 8), dense vs fixed v3
# vs per-tile routes and two +512-key controls. 10 B200 jobs (the workspace's concurrency limit).
cd "$(dirname "$0")/../.."
ARMS=dense,v3_evict,v3tile_evict,v3v1k_evict,v3s256_evict
run() { BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m --args "--kernel-impl v6tma --kernel 128,64,4,2 --max-new 32 $1 --tag $2" > .local/logs/$2.log 2>&1 & sleep 3; }
for t in qa1 qa2 qa3 qa4 qa5; do
  for s in 0 8; do
    run "--task babilong_$t --arms $ARMS --plan 130000:8 --start $s" d1_${t}_$s
  done
done
wait
