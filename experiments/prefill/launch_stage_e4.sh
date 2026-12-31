#!/bin/bash
# Stage E round 4 (BUDGET_RD.md E.4): where can the routing loop show accuracy?
#  (A) BABILong qa2 / qa3 at 32K and 64K (32 prompts each), dense / fixed / oracle / routing loop: lengths where dense
#      should be above chance (it is at chance at 128K, E.3).
#  (B) 4-hop variable tracking at 4M: the routing loop alone on the 11 seeded stage C / D.2 prompts that have stored
#      fixed answers (idx 0-2, 4-9, 12-13; fixed 8/11). Its pass 1 is fixed, so it re-checks those answers.
# 8 B200 jobs, spawned server-side. Usage: launch_stage_e4.sh [tag ...] (default all; a tag whose log exists is skipped)
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
run() {
  [ -e .local/logs/$2.log ] && { echo "skip $2 (log exists)"; return; }
  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=131072 nohup modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
    --args "--looped --kernel-impl v6tma --kernel 128,64,4,2 $1 --tag $2" > .local/logs/$2.log 2>&1 &
  sleep 3
}
want() { [ ${#SEL[@]} -eq 0 ] || [[ " ${SEL[*]} " == *" $1 "* ]]; }
SEL=("$@")
for len in 32 64; do
  for t in qa2 qa3; do
    tag=e4_${len}k_$t
    want $tag && run "--task babilong_$t --arms dense,v3_evict,v3_evict_oracle,v3_evict_reroute --max-new 32 --plan ${len}000:32 --start 0" $tag
  done
done
for job in 0:3 4:4 8:2 12:2; do
  s=${job%%:*}; c=${job##*:}; tag=e4_vt_4m_$s
  want $tag && run "--task vt --arms v3_evict_reroute --max-new 48 --plan 16100000:$c --start $s" $tag
done
wait
