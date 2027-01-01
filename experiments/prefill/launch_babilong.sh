#!/bin/bash
# BUDGET_RD.md C.7: fixed vs sqrt(n) budget on BABILong qa1-qa5 at 128K / 1M (with dense, real greedy decode) and
# 2M / 4M (lean prefill, sparse arms only). 8 prompts per task and length; 20 B200 jobs; ~12 B200-hours.
cd "$(dirname "$0")/../.."
run() { BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m --args "--kernel-impl v6tma --kernel 128,64,4,2 --max-new 32 $1 --tag $2" > .local/logs/$2.log 2>&1 & sleep 2; }
for t in qa1 qa2 qa3 qa4 qa5; do
  run "--task babilong_$t --arms dense,v3_evict,v3sqrt_evict --dense-prompts 4 --plan 130000:8,1000000:8" bl_${t}_short
  run "--lean --lean-check-bytes 0 --task babilong_$t --arms v3_evict,v3sqrt_evict --plan 2000000:8" bl_${t}_2m
  run "--lean --lean-check-bytes 0 --task babilong_$t --arms v3_evict,v3sqrt_evict --plan 4030000:4 --start 0" bl_${t}_4m_0
  run "--lean --lean-check-bytes 0 --task babilong_$t --arms v3_evict,v3sqrt_evict --plan 4030000:4 --start 4" bl_${t}_4m_4
done
wait
