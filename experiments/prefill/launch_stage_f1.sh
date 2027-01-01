#!/bin/bash
# Stage F round 1 (BUDGET_RD.md F.1): why does dense collapse at 4M (C.5: 3/16, 11 of 13 misses name the first needle)?
# The 8 stage C 1M multikey prompts (dense 8/8 there) with RoPE positions stretched x2 / x4 (contiguous in 64K blocks):
# 4M-scale relative distances at a quarter of the tokens. Dense teacher-forced (normal, x2, x4) and fixed (normal, x4,
# each with its own teacher-forced pass); every forced pass probes per-layer attention on each needle from the row that
# predicts the value. 4 B200 jobs of 2 prompts, spawned server-side.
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
  tag=rope1_1m_$s
  if [ $# -eq 0 ] || [[ " $* " == *" $tag "* ]]; then
    run "--task niah_multikey_1 --arms v3_evict,v3_evict_s4,dense,dense_s2,dense_s4 --sparse-forced v3_evict,v3_evict_s4 --plan 4900000:2 --start $s" $tag
  fi
done
wait
