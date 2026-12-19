export WG_READ_VERBOSE=1
python -c "import torch; from experiments.exp_31_fast_spec.wg_read import _ext; _ext(torch.device('cuda')); print('BUILD OK')" 2>&1 | grep -iE "error|registers|spill|BUILD|serializ|stack" | head -4
python -m pytest -x -q tests/test_exp31_wg_read.py 2>&1 | tail -2
python -m experiments.exp_31_fast_spec.bench_wg --ns 1048576 --ts 1 16 --no-v8 2>&1 | grep -v Warning
ncu --kernel-name regex:"wg_kernel" --launch-skip 2 --launch-count 1 --metrics regex:smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio,smsp__inst_executed.sum,smsp__issue_active.avg.per_cycle_active python -m experiments.exp_31_fast_spec.prof_wg 1048576 16 wg 2>&1 | grep -v "^==PROF==" | awk '$NF != "0" && $NF != "0.00"' | grep -E "stalled|inst_exec|issue_active"
