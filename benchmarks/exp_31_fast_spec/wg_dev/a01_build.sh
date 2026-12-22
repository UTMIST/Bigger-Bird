export WG_READ_VERBOSE=1
python -c "import torch; from experiments.exp_31_fast_spec.wg_read import _ext; _ext(torch.device('cuda')); print('BUILD OK')" 2>&1 | grep -iE "error|warning|registers|spill|BUILD|serializ|bytes stack|smem" | head -60
python -m pytest -x -q tests/test_exp31_wg_read.py 2>&1 | tail -30
