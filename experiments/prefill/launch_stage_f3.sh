#!/bin/bash
# Stage F round 3 (BUDGET_RD.md F.3), same 8 1M prompts, forcing what F.1 forced. (1) Real 4M has both 4x distances
# and 4x filler; F.1 / F.2 applied one at a time: dense with positions x4 and far filler x4 together. (2) Far filler
# x8 collapses dense (F.2, 1/8): x8 on the context rows only vs the question rows only, to locate the damage.
# 4 B200 jobs of 2 prompts, ~30 min each.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--lean --lean-check-bytes 0 --dense-forced --kernel-impl v6tma --kernel 128,64,4,2 --max-new 48 $1 --tag $2" \
    > .local/logs/$2.log 2>&1 &
  sleep 3
}
for s in 0 2 4 6; do
  tag=rope3_1m_$s
  if [ $# -eq 0 ] || [[ " $* " == *" $tag "* ]]; then
    run "--task niah_multikey_1 --arms dense_s4_dil4,dense_dil8_ctx,dense_dil8_q --forced-like rope1_1m_$s --plan 4900000:2 --start $s" $tag
  fi
done
wait
