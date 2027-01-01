#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
set -eo pipefail

module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate

export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/scratch/dwjj/utmist-bigger-bird${PYTHONPATH:+:$PYTHONPATH}"
cd /scratch/dwjj/utmist-bigger-bird

nvidia-smi
# 1) Verify CUDA head-selective kernel + drafter tests on H100
python -m pytest -q tests/test_exp32_cuda_kernel.py tests/test_exp32_drafter.py

# 2) Microbenchmark fast_head_selective_attend on H100 at 128K / 512K / 1M
python - <<'PY'
import json, math, torch
from bigger_bird.attention.turbo_kv import TurboQuantizer
from experiments.exp_32_trained_sparse.cuda_head_selective import fast_head_selective_attend, split_head_ids

dev = torch.device("cuda")
hk, h, d = 8, 32, 128
quant = TurboQuantizer(d, 4, dev, seed=0, uniform=True)
scale = 1.0 / math.sqrt(d)
res = {}
for n in (131072, 524288, 1048576):
    cap = n + 32
    kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device=dev)
    kn = torch.ones((hk, cap), dtype=torch.float16, device=dev)
    vn = torch.ones((hk, cap), dtype=torch.float16, device=dev)
    length = torch.tensor([n], dtype=torch.long, device=dev)
    res[str(n)] = {}
    for nd in (0, 1, 2, 4, 8):
        hd = torch.zeros(hk, dtype=torch.int32, device=dev)
        if nd > 0:
            hd[:nd] = 1
        d_ids, s_ids = split_head_ids(hd)
        res[str(n)][f"{nd}/8"] = {}
        for T in (1, 4, 8, 16):
            q = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16)
            for _ in range(3):
                fast_head_selective_attend(q, kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                           scale=scale, length=length, dense_ids=d_ids, sparse_ids=s_ids)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            iters = 20
            e0.record()
            for _ in range(iters):
                fast_head_selective_attend(q, kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                           scale=scale, length=length, dense_ids=d_ids, sparse_ids=s_ids)
            e1.record()
            torch.cuda.synchronize()
            us = e0.elapsed_time(e1) * 1000.0 / iters
            res[str(n)][f"{nd}/8"][f"T{T}_us"] = round(us, 2)
        print(f"[H100 micro N={n} nd={nd}/8] " + " ".join(f"T{T}={res[str(n)][f'{nd}/8'][f'T{T}_us']:.1f}us" for T in (1,4,8,16)), flush=True)
    del kc, vc, kn, vn
    torch.cuda.empty_cache()
open("/scratch/dwjj/results/exp_32/cuda_kernel_micro_h100.json", "w").write(json.dumps(res, indent=1))
PY

# 3) Train CompactEagleDrafter on disjoint self-distilled Nemotron-8B trajectories
python -m experiments.exp_32_trained_sparse.train_drafter \
    --n-prompts 320 \
    --max-new 224 \
    --gen-batch 16 \
    --win-len 256 \
    --d-draft 1024 \
    --mlp-dim 4096 \
    --k-steps 5 \
    --epochs 14 \
    --batch-size 8 \
    --lr 8e-4 \
    --fp8 \
    --out-dir /scratch/dwjj/results/exp_32 \
    --tag drafter_nemotron
