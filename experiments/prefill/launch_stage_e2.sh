#!/bin/bash
# Stage E round 2 (BUDGET_RD.md E.2): fixed + loop (K = 2) on the 16 niah_multikey_1 prompts at 4M that already have
# dense (teacher-forced) and fixed answers (C.5 / C.6), so only the new arm runs. 4 B200 jobs of 4 prompts, spawned
# server-side (BB_SPAWN) so the laptop sleeping does not cancel them (the first attempt was cancelled that way).
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
for s in 0 4 8 12; do
  run "--task niah_multikey_1 --arms v3_evict_loop2 --plan 20000000:4 --start $s" e2_mk_4m_$s
done
wait
