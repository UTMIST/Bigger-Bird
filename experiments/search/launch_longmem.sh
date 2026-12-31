#!/bin/bash
# Stage H (BUDGET_RD.md): LongMemEval on one B200 (a detached job that survives a sleeping laptop).
# Usage: launch_longmem.sh <tag> "<args>" [module, default experiments.search.longmem_run]      Set MODAL_PROFILE and MODAL_ENVIRONMENT.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p .local/logs || exit 1
[ -e .local/logs/$1.log ] && { echo "skip $1 (log exists)"; exit 1; }
BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=65536 nohup modal run --detach bigger_bird/runtime/app.py --module ${3:-experiments.search.longmem_run} \
  --args "--tag $1 $2" > .local/logs/$1.log 2>&1 &
wait
