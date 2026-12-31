export WG_READ_VERBOSE=1
python -c "import torch; from experiments.exp_31_fast_spec.wg_read import _ext; _ext(torch.device('cuda')); print('BUILD OK')" 2>&1 | grep -iE "error|registers|spill|BUILD|serializ|stack" | head -20
python -m pytest -x -q tests/test_exp31_wg_read.py 2>&1 | tail -3
python -m experiments.exp_31_fast_spec.bench_wg --ns 1048576 --ts 1 16 --no-v8 2>&1 | grep -v Warning
WG_READ_WAVES=1 python -m experiments.exp_31_fast_spec.bench_wg --ns 1048576 --ts 1 --no-v8 2>&1 | grep -v Warning
WG_READ_WAVES=4 python -m experiments.exp_31_fast_spec.bench_wg --ns 1048576 --ts 1 --no-v8 2>&1 | grep -v Warning
