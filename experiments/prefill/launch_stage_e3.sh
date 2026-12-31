#!/bin/bash
# Stage E round 3 (BUDGET_RD.md E.3): the routing loop (pass 1's reply steers half of the next pass's routed keys, up to
# 3 passes, stopping when the reply repeats) and the fact-route oracle (every fact token routed: the ceiling for any
# routing change), against dense and fixed on BABILong at 128K. The multi-hop tasks qa2 / qa3 (32 prompts each: the 16
# of D.1 / E.1 plus 16 new) and qa1 (16 prompts, a single-hop no-harm check). 5 B200 jobs, spawned server-side.
# Usage: launch_stage_e3.sh [tag ...]   (default: all five; a tag whose log exists is skipped)
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
ARMS=dense,v3_evict,v3_evict_oracle,v3_evict_reroute
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 --max-new 32 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
for job in qa1:0 qa2:0 qa2:16 qa3:0 qa3:16; do
  t=${job%%:*}; s=${job##*:}; tag=e3_${t}_$s
  if [ $# -eq 0 ] || [[ " $* " == *" $tag "* ]]; then
    run "--task babilong_$t --arms $ARMS --plan 130000:16 --start $s" $tag
  fi
done
wait
