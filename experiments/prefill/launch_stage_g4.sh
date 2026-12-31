#!/bin/bash
# Stage G.4 (BUDGET_RD.md): the rest of G.2's fresh BABILong prompts (82 of 160) with the fairness controls in the same
# job (`zoom4`: the declared 3-pass loop 16K -> 2K; the same loop started from a dense skim or from keyword search).
# 5 B200 jobs. Usage: launch_stage_g4.sh [tag ...] (default all; a tag whose log exists is skipped). Set MODAL_PROFILE.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=65536 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 --arms dense,zoom4 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
want() { [ ${#SEL[@]} -eq 0 ] || [[ " ${SEL[*]} " == *" $1 "* ]]; }
SEL=("$@")
for p in qa1:33:15 qa2:31:17 qa3:31:17 qa4:33:15 qa5:30:18; do
  IFS=: read t start count <<< "$p"
  tag=g4_bl_$t
  want $tag && run "--task babilong_$t --max-new 32 --plan 130000:$count --start $start" $tag
done
wait
