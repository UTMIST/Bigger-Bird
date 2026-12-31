#!/bin/bash
# Stage G round 2 (BUDGET_RD.md G.2): confirm the re-read loop on fresh BABILong prompts (idx 16-47, 32 per task, 160
# in all) with dense in the same job. Primary (chosen on G.1 before these prompts ran): re-read 16K with original
# positions (`zoom2` arm's reported answer). Also: compact positions, and the deeper loops 16K -> 2K (-> 512).
# 5 B200 jobs. Usage: launch_stage_g2.sh [tag ...] (default all; a tag whose log exists is skipped).
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 --arms dense,zoom2 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
want() { [ ${#SEL[@]} -eq 0 ] || [[ " ${SEL[*]} " == *" $1 "* ]]; }
SEL=("$@")
for t in qa1 qa2 qa3 qa4 qa5; do
  tag=g2_bl_$t
  want $tag && run "--task babilong_$t --max-new 32 --plan 130000:32 --start 16" $tag
done
wait
