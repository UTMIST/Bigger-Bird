#!/bin/bash
# Stage E round 1 (BUDGET_RD.md E.1): training-free looping (layers 14-17, K = 2 / 3 damped passes) on BABILong
# qa1-qa5 at 128K, the same 80 prompts as D.1, with and without Bigger Bird. Every arm runs through
# scale_1m.run_looped (lean prefill + looped graph decoder). 10 B200 jobs (the workspace's concurrency limit).
# Usage: launch_stage_e.sh [tag ...]   (default: all ten; a tag whose log exists is skipped)
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
ARMS=dense,dense_loop2,dense_loop3,v3_evict,v3_evict_loop2,v3_evict_loop3
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 --max-new 32 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
for t in qa1 qa2 qa3 qa4 qa5; do
  for s in 0 8; do
    tag=e1_${t}_$s
    if [ $# -eq 0 ] || [[ " $* " == *" $tag "* ]]; then
      run "--task babilong_$t --arms $ARMS --plan 130000:8 --start $s" $tag
    fi
  done
done
wait
