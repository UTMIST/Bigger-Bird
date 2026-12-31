#!/bin/bash
# Stage G round 1 (BUDGET_RD.md G.1): the re-read loop (`zoom` arm, scale_1m.run_zoom) on prompts with stored dense and
# fixed answers. Pass 1 is fixed (it re-checks those answers); the re-read variants and the oracle run on top of it.
#  (A) BABILong qa1-qa5 at 128K, the 80 D.1 prompts (16 per task; dense 34/80, fixed 28/80): 5 jobs.
#  (B) Multikey at 4M, the 16 C.5 prompts (dense 3/16, fixed 9/16): 4 jobs of 4 prompts.
# Usage: launch_stage_g1.sh [tag ...] (default all; a tag whose log exists is skipped). Spawned server-side.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 --arms zoom $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
want() { [ ${#SEL[@]} -eq 0 ] || [[ " ${SEL[*]} " == *" $1 "* ]]; }
SEL=("$@")
for t in qa1 qa2 qa3 qa4 qa5; do
  tag=g1_bl_$t
  want $tag && run "--task babilong_$t --max-new 32 --plan 130000:16 --start 0" $tag
done
for s in 0 4 8 12; do
  tag=g1_mk_4m_$s
  want $tag && run "--task niah_multikey_1 --max-new 48 --plan 20000000:4 --start $s" $tag
done
wait
