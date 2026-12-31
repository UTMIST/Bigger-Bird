#!/bin/bash
# Stage D round 2 (BUDGET_RD.md D.2): per-tile routes at 4M on the stage C prompts. Variable tracking (4-hop chain,
# 16 prompts): fixed vs fixed + tile routes in the same job. Multikey (16 prompts): fixed + tile routes only, paired with
# the stored stage C fixed / dense results on the identical seeded prompts. 8 B200 jobs.
cd "$(dirname "$0")/../.."
run() { BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m --args "--lean --lean-check-bytes 0 --kernel-impl v6tma --kernel 128,64,4,2 $1 --tag $2" > .local/logs/$2.log 2>&1 & sleep 3; }
for s in 0 4 8 12; do
  run "--task vt --arms v3_evict,v3tile_evict --plan 16100000:4 --start $s" d2_vt_4m_$s
  run "--task niah_multikey_1 --arms v3tile_evict --plan 20000000:4 --start $s" d2_mk_4m_$s
done
wait
