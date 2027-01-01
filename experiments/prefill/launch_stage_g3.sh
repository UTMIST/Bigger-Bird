#!/bin/bash
# Stage G.3 (BUDGET_RD.md): the re-read loop at 4M on the 16 C.5 multikey prompts (dense 3/16, fixed 9/16 stored).
# `zoom2` runs pass 1 (fixed, re-checking the stored answer) and every G.2 variant (16K; 16K -> 2K; 16K -> 2K -> 512;
# compact and original positions) plus the needle oracle. 4 B200 jobs of 4 prompts, ~25 min each (~$12 in all).
# Prompts 4-15 use `zoom3` = zoom2 + keyword-search controls (prompts 0-3 ran with zoom2).
# Usage: launch_stage_g3.sh [tag ...] (default all; a tag whose log exists is skipped). Spawned server-side.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 --arms zoom3 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
want() { [ ${#SEL[@]} -eq 0 ] || [[ " ${SEL[*]} " == *" $1 "* ]]; }
SEL=("$@")
for s in 0 4 8 12; do
  tag=g3_mk_4m_$s
  want $tag && run "--task niah_multikey_1 --max-new 48 --plan 20000000:4 --start $s" $tag
done
wait
