export WG_READ_VERBOSE=1
python -c "import torch; from experiments.exp_31_fast_spec.wg_read import _ext; _ext(torch.device('cuda')); print('BUILD OK')" > /tmp/a11b.txt 2>&1; grep -iE "error|registers|spill|BUILD|serializ|setmaxnreg|ws_kernel" /tmp/a11b.txt | grep -v "^ *$" | head -30
unset WG_READ_VERBOSE
WG_READ_VARIANT=2 timeout 150 python -m pytest -x -q tests/test_exp31_wg_read.py 2>&1 | tail -15; echo "pytest rc=${PIPESTATUS[0]}"
WG_READ_VARIANT=2 timeout 200 python -m experiments.exp_31_fast_spec.bench_wg --ns 131072 1048576 --ts 1 16 --no-v8 2>&1 | grep -v Warning
