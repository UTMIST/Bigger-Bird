#!/bin/bash
# Stage F round 2 (BUDGET_RD.md F.2): attention-dilution emulation on the same 8 1M multikey prompts. Dense where every
# far filler key (>16K back, not sink or needle) weighs D x: exactly D x the filler of a 1M prompt around the same
# needles (D = 4: the filler mass of a 4M prompt). D = 2 / 4 / 8 on every row, and D = 4 on the question tail only.
# Dense teacher-forced with the per-layer needle probe (weights as applied), forcing what F.1 forced (--forced-like).
# Plain dense on these prompts (D = 1): F.1. 4 B200 jobs of 2 prompts, ~38 min each.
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
  tag=rope2_1m_$s
  if [ $# -eq 0 ] || [[ " $* " == *" $tag "* ]]; then
    run "--task niah_multikey_1 --arms dense_dil4,dense_dil4_q,dense_dil8,dense_dil2 --forced-like rope1_1m_$s --plan 4900000:2 --start $s" $tag
  fi
done
wait
