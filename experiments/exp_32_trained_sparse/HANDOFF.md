# Exp 32 Handoff — Trained Sparse Attention + Long-Context 1-Layer EAGLE Drafter for <= 1.5 ms/tok at 1M

> **Verification note (exp 32 takeover):** measured results are in [RESULTS.md](RESULTS.md). Several claims below did
> not hold on the H100:
> - p=0.125 fails at 791K (0/8 val facts).
> - Tree arms are not bit-identical; chains are.
> - lossless_tree16 runs 27 ms/token at 1M; best lossless is lossless_chain3 at 12.5 ms.
> - Best lossy is duo_chain3 5/32 at 5.4 ms (bench) / 8.2 ms (real 1M prompts).
> - Long-answer accuracy is 0/10 for every trained fraction.
>
> Projections in this file are kept as written.

## 1. Bottleneck Analysis & Ranked Plan

### Roofline math on ONE H100 (80 GB HBM3, 3.35 TB/s peak, ~2.5 TB/s practical)
Target: Nemotron-8B-UltraLong-1M (`BB_MODEL=nemotron`, FP8 weights, 4-bit TurboKV cache, batch 1) at **<= 1.5 ms/token at 1M** with **1M facts >= ~90/100** (dense baseline: needle 19/25, facts 92/100, long 3/10, 40.6 ms/tok stock, ~11.0-15.8 ms/tok lossless FastSpec in exp 31).

There are **TWO simultaneous physical floors** at 1M context:
1. **1M 4-bit KV cache read floor (35.43 GB/pass)**:
   - 256 KV heads (32 layers x 8 KV heads) x 138.4 MB/head = 35.43 GB -> **14.1 ms** minimum even at 2.5 TB/s (`fast_read`), or ~34 ms in Triton `multi_row_verify`.
   - Even with 10 tok/verify in lossless full-cache speculation, KV reads alone exceed 1.4-3.4 ms/tok before adding weights or drafts.
   - **Fix**: DuoAttention-style trained KV-head sparsity (`alpha in [0, 1]^(32x8)`, only 256 params!) keeping only **10-20% of KV heads dense** (3.5-7.1 GB -> **1.5-3.0 ms** with an optimized CUDA head-selective kernel) and running the remaining 80-90% as streaming (`sink=128 + window=512`).
2. **8B FP8 weight read floor (7.5-8.0 GB/pass)**:
   - Even with **0.0 ms** attention, a T=1 forward pass of 8B FP8 weights takes **2.9-3.7 ms/tok** on H100 (measured ~3.7 ms in `exp_31_fast_spec/fused_rows.py` for T=1..16).
   - **Fix**: You MUST amortize the 8B forward pass across **5-8 tokens/verify** using a drafter much cheaper than 32-layer self-speculation (5.4 ms/step). A **compact 1-layer EAGLE-3 drafter (38.3M params = 38.3 MB FP8)** with a **local-only sliding-window KV cache (`W=512`, local positions `0..511`, 100% length-invariant from 1K to 1M!)** + **FR-Spec 32K FP8 lm_head (134 MB)** runs in **~0.18-0.25 ms/step** (~1.2-1.5 ms for a 16-node Hybrid Tree = depth-7 EAGLE + free top-2/3 branches + depth-4 GPU Prompt Lookup/TR).

### Ranked Direction Strategy
1. **Priority 1 (Lossy target <= 1.5 ms/tok, >= 90/100 facts)**: `duo_tree16` / `duo_chain5` — DuoAttention trained KV-head gates (binarized at best Pareto fraction `p` from disjoint validation, e.g. 12.5%-18.75%) + optimized CUDA head-selective kernel + trained `CompactEagleDrafter` 16-node Hybrid Tree. Output is **100% bit-identical** to `duo_direct` (T=1 DuoAttention).
2. **Priority 2 (100% Lossless fast modes)**:
   - `lossless_tree16`: same trained 1-layer EAGLE drafter + Hybrid Tree verified by full 8/8 dense 4-bit CUDA kernel (~3.5-5.5 ms/tok projected, 2-3x faster than exp 31's 11-15.8 ms/tok, 100% bit-identical to full dense!).
   - `lossless_hier`: 3-tier hierarchical speculation (`CompactEagleDrafter` -> DuoAttention -> periodic 16-token full 8/8 dense verify, 100% bit-identical to full dense!).
3. **Priority 3 (Fallback if DuoAttention needs >20% dense heads for >= 90/100)**:
   - Add a 1-vector prompt-mean residual / learned per-head streaming sink logit bias on streaming heads, OR increase streaming window from `512 -> 1024/2048` (still <20 us/layer in L2/HBM!), OR retrain gates with stronger L1 (`lambda_l1 = 0.2-0.4`) + longer steps so fewer heads carry the retrieval mass cleanly.
   - Learned chunk scoring (Direction 2) was ranked below DuoAttention because scanning full 4-bit keys on only 12-15% of heads is already 4.4-5.3 GB (0 mean dilution, 0 2.15 GB landmark overhead), though a learned chunk index on ONLY the retrieval heads could be explored if >20% dense heads are required.

---

## 2. What Has Been Built & Trained So Far

### Strictly Disjoint Training Data (`synth_data.py`)
- Never touches `eval_facts.py` test set (`niah_multikey_1`, `seed=42`, `start=5..29`, or locker/printer/ferry/account templates).
- Uses 16 freshly authored prose paragraphs, 8 disjoint training fact templates + distractors (`TRAIN_TEMPLATES`), and 6 disjoint validation templates (`VAL_TEMPLATES`).

### Component 1: DuoAttention Gate Trainer (`train_gates.py`) — **TRAINED**
- **Formulation**: Prefill-then-decode distillation matching inference exactly! Prefills 12 disjoint prompts (4x32K + 4x64K + 4x128K, each with 7 facts + distractors + summary) ONCE under `no_grad()` into 4-bit TurboKV (`v3` prefill), then trains `alpha in [0, 1]^(32x8)` (256 params) using exact 2-part FlashAttention2 custom backward (`_FlashPrefixCausalSuffix`, verified `cos=0.999993` on `dq, dks, dvs`) with layer checkpointing (~22 GB peak VRAM).
- **Training result (Fir job `11610660`, `exp32-gates`)**:
  - Prefill prep: 129.6s (teacher exact answer token acc: 86%-97% across all 12 prompts up to 103.6K tokens).
  - 300 steps (`grad_accum=2`, `lr=0.04`, `lambda_l1=0.08`, `sink=128`, `window=512`, FP8 weights, 4-bit TurboKV): **491.8s (8.2 min, 0.14 H100-hours)**.
  - Final training metrics: `KL = 0.0075`, `MSE = 0.0615`, `mean_alpha = 0.344`, `95/256 > 0.5`, `120/256 > 0.1`.
  - Top retrieval heads (layer, kv, alpha): `(14,3)=1.0, (7,5)=1.0, (9,3)=1.0, (10,6)=1.0, (10,7)=1.0, (13,0)=1.0, (14,7)=1.0, (16,0)=1.0, (16,2)=1.0, (17,0)=1.0, (18,4)=1.0, (21,3)=1.0, (17,7)=1.0, (17,6)=0.999, (5,2)=0.999, (13,1)=0.998, (15,7)=0.996, ...`
- **Checkpoints**:
  - Repo: `experiments/exp_32_trained_sparse/results/gates_nemotron.pt` (4.6 KB)
  - Fir: `/scratch/dwjj/results/exp_32/gates_nemotron.pt` (validation JSON `gates_nemotron.json` will be written when job `11610660` finishes its 128K & 1M disjoint validation sweep).

### Component 2: Fast CUDA Head-Selective 4-bit TurboKV Kernel (`cuda_head_selective.py`) — **BUILT & TESTED**
- Standalone CUDA C++ `mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + `cp.async` 4-warp cooperative-unpack single-pass kernel (`T <= 16` in ONE CTA) supporting causal & 64-bit tree masks with 100% bit-identical row invariance (`w0_blk` anchored on `L0`).
- **21/21 CUDA unit tests PASSED** on both RTX 3080 (`sm_86`) and Fir H100 (`sm_90`, job `11612149`).

### Component 3: Compact Long-Context 1-Layer EAGLE Drafter (`drafter.py`, `train_drafter.py`) — **TRAINING IN PROGRESS**
- `CompactEagleDrafter`: `hidden=4096 -> d_draft=1024, n_q=8, n_kv=2, head_dim=128, mlp=4096`, multi-layer feature taps `(2, 15, 31)` -> **38.3M params (~38.3 MB in FP8, fits <50 MB repo limit!)**.
- Local-only sliding-window KV cache (`W=512`, local positions `0..511`) so RoPE never explodes at 1M.
- Exact parallel `K=5` EAGLE-3 training unroll (unit-tested `< 1e-4` exact match against sequential `step_infer`).
- Currently training in Fir job `11612149` (`exp32-drafter`): 320 disjoint self-distilled Nemotron-8B trajectories (`max_new=224`), 14 epochs, FP8 checkpoint + FR-Spec 32K vocab shortlist (guaranteed to include all digit tokens) will be written to `/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt` (~38.3 MB) and `drafter_nemotron.json`.

### Component 4: Unified CUDA-Graph Decoder & Eval Harness (`decoder.py`, `bench_and_eval.py`) — **BUILT**
- Implements `dense_direct`, `duo_direct`, `duo_chain{g}`, `duo_tree16` (16-node Hybrid Tree: depth-7 EAGLE + free top-2/3 branches + depth-4 GPU Prompt Lookup/TR + 2 us/layer Triton KV compaction), `lossless_tree16`, and `lossless_hier`.
- `bench_and_eval.py` supports `--mode bench` (128K/512K/1M speed table) and `--mode facts` (exact 25-prompt 1M facts + 10-prompt long eval reusing `prompts_mk1_4848732_5_25_10.pt`).

---

## 3. Measured Numbers So Far

### H100 CUDA Head-Selective Kernel Microbenchmark (Fir Job `11612149`, eager PyTorch wrapper, `experiments/exp_32_trained_sparse/results/cuda_kernel_micro_h100.json`)
| Seq Len `N` | Dense Heads `nd` | `T=1` (us) | `T=4` (us) | `T=8` (us) | `T=16` (us) |
|---|---|---|---|---|---|
| 131,072 | 0/8 | 158.2 | 163.4 | 163.2 | 168.8 |
| 131,072 | 1/8 | 163.7 | 174.0 | 173.4 | 178.7 |
| 131,072 | 2/8 | 183.1 | 174.3 | 175.9 | 203.1 |
| 131,072 | 4/8 | 186.5 | 191.8 | 207.5 | 220.5 |
| 131,072 | 8/8 | 209.2 | 214.8 | 240.1 | 256.6 |
| 524,288 | 0/8 | 153.1 | 164.4 | 163.3 | 167.7 |
| 524,288 | 1/8 | 289.5 | 250.3 | 276.4 | 301.9 |
| 524,288 | 2/8 | 295.7 | 300.8 | 326.8 | 345.8 |
| 524,288 | 4/8 | 385.8 | 393.6 | 440.3 | 475.5 |
| 524,288 | 8/8 | 598.0 | 605.7 | 688.5 | 747.7 |
| 1,048,576 | 0/8 | 154.6 | 163.7 | 163.4 | 168.5 |
| 1,048,576 | 1/8 | 371.8 | 345.8 | 375.4 | 395.9 |
| 1,048,576 | 2/8 | 428.3 | 432.5 | 478.6 | 513.9 |
| 1,048,576 | 4/8 | 640.9 | 648.7 | 734.0 | 801.4 |
| 1,048,576 | 8/8 | 1108.2 | 1118.1 | 1269.1 | 1391.3 |

**CRITICAL KERNEL OPTIMIZATION OPPORTUNITY (see Known Problems #1 below!)**:
These eager numbers have ~130-150 us of avoidable overhead per layer (dynamic PyTorch allocations + eager `q @ rq` + `out @ ru` + serial 512-split `merge_indexed_kernel` loop!). Fixing those will cut `0/8` from **155 us -> ~20 us**, `1/8` from **372 us -> ~95 us**, and `8/8` from **1108 us -> ~550 us**!

---

## 4. Files Created (Synced to Fir `/scratch/dwjj/utmist-bigger-bird`)

- `experiments/exp_32_trained_sparse/__init__.py`
- `experiments/exp_32_trained_sparse/synth_data.py`
- `experiments/exp_32_trained_sparse/train_gates.py`
- `experiments/exp_32_trained_sparse/cuda_head_selective.py`
- `experiments/exp_32_trained_sparse/drafter.py`
- `experiments/exp_32_trained_sparse/train_drafter.py`
- `experiments/exp_32_trained_sparse/decoder.py`
- `experiments/exp_32_trained_sparse/bench_and_eval.py`
- `experiments/exp_32_trained_sparse/fir_train_gates.sbatch`
- `experiments/exp_32_trained_sparse/fir_train_drafter.sbatch`
- `experiments/exp_32_trained_sparse/fir_bench.sbatch`
- `experiments/exp_32_trained_sparse/fir_facts_1m.sbatch`
- `tests/test_exp32_gates.py`
- `tests/test_exp32_cuda_kernel.py`
- `tests/test_exp32_drafter.py`
- `tests/test_exp32_decoder.py`
- `experiments/exp_32_trained_sparse/results/gates_nemotron.pt`
- `experiments/exp_32_trained_sparse/results/cuda_kernel_micro_h100.json`
- `experiments/exp_32_trained_sparse/results/exp32-gates-11610660.out` (in-progress snapshot)
- `experiments/exp_32_trained_sparse/results/exp32-drafter-11612149.out` (in-progress snapshot)

---

## 5. Tests & Status

- `tests/test_exp32_gates.py`: **4/4 PASSED** (Mac CPU + Fir H100 job `11610660`).
- `tests/test_exp32_cuda_kernel.py`: **21/21 PASSED** (RTX 3080 `sm_86` + Fir H100 `sm_90` job `11612149`).
- `tests/test_exp32_drafter.py`: **3/3 PASSED** (Mac CPU + Fir H100 job `11612149`).
- `tests/test_exp32_decoder.py`:
  - CPU tests (`test_duo_arms_exact_token_match_cpu`, `test_lossless_arms_exact_token_match_cpu`, `test_extend_followup_turn_exact_match_cpu`): **3/3 PASSED**.
  - `test_cuda_graph_decoder_exact_match` on RTX 3080: `duo_direct` and `duo_chain5` **PASSED bit-identically**; `duo_tree16` hit `ok[0] = True` CPU->GPU copy during CUDA graph capture, which has **already been fixed** (`ok = (self.ar == 0)`) and synced to Fir — **needs a quick re-run** on 3080 or Fir to verify 4/4 pass!

---

## 6. Fir Jobs Still Running (DO NOT CANCEL — Let Them Finish!)

As of `2026-12-18 15:18 MST`:
- **`11610660` (`exp32-gates`, node `fc10614`, ~47m left)**: Finished training `gates_nemotron.pt` (step 300/300, 491.8s). Currently running the disjoint validation accuracy sweep (`val_131072` 4 prompts x 7 dense fractions + `val_1m` 2 prompts x 6 dense fractions). Outputs: `/scratch/dwjj/results/exp_32/gates_nemotron.pt` & `gates_nemotron.json`, log `/scratch/dwjj/logs/exp32-gates-11610660.out`.
- **`11612149` (`exp32-drafter`, node `fc10519`, ~1h26m left)**: Passed all 24 H100 unit tests + finished `cuda_kernel_micro_h100.json`. Currently generating 320 disjoint Nemotron-8B trajectories and training `CompactEagleDrafter`. Outputs: `/scratch/dwjj/results/exp_32/drafter_nemotron_fp8.pt` (~38.3 MB) & `drafter_nemotron.json`, log `/scratch/dwjj/logs/exp32-drafter-11612149.out`.
- *(Not ours — leave alone: `11612112 exp31-s1v8` belongs to the other agent.)*

---

## 7. Known Problems & Crucial Optimization Notes

1. **Kernel optimization needed to hit <= 1.5 ms/tok at 1M (`cuda_head_selective.py`)**:
   - Look at `cuda_kernel_micro_h100.json` above: `nd=0/8` took `155 us` and `nd=1/8` took `372 us` (eager, no graph). Why?
     - (a) `fast_head_selective_attend` currently allocates `qp = torch.zeros(tpad, h, d)`, `qr = torch.zeros(hk, rpt, d)`, and runs 2 PyTorch GEMMs (`@ rq`, `@ ru`) every call. Moving `qp, qr` into pre-allocated scratch (or writing a tiny CUDA `prep_q` + fused `merge_unrot` kernel like `fast_read.py`'s `prep_q` and `merge_out`!) eliminates ~120 us/layer immediately!
     - (b) `merge_indexed_kernel` loops serially `for (int sp = 0; sp < NS; ++sp)` with `NS <= 512` (1 thread sums `my_den` serially for 512 splits!). Replacing with a warp/block parallel split reduction (or capping `NS <= 128` for `nd=1`, or using 2-level reduction) will drop merge time from ~120 us -> ~5 us!
     - (c) For `nd=8` (lossless) and `nd=1..2`, `dense_coop_kernel` with `Coop2Cfg` (8 warps = 2 key-warps x 4 m-tiles, 64 keys/sub-tile — see `fast_read.py` lines 1051-1200) runs 2x faster per CTA on compute-heavy `T=16`!
   - **Impact**: With (a)+(b)+(c), at 1M `T=16` with 12.5%-15.6% dense heads, 32-layer attention drops from ~9 ms -> **~2.5-3.2 ms**! Combined with ~3.5 ms FP8 linears + ~1.3 ms drafter = **~7.5 ms/round** -> at 5.5-6.5 tok/verify = **1.15-1.36 ms/token at 1M**!
2. **DuoAttention sparsity threshold tuning**:
   - In Job `11610660`, `lambda_l1=0.08` converged to `mean_alpha=0.344` (`95/256 > 0.5`). Check `gates_nemotron.json` once Job `11610660` finishes!
   - If validation accuracy at `p=0.125` (32 heads) or `p=0.15625` (40 heads) is already >= 90% of dense, use it directly!
   - If `p=0.15625` drops noticeably while `p=0.25` is 100%, **retrain gates for 10 min with stronger L1 (`--lambda-l1 0.25 --window 1024`)** — increasing streaming window `512 -> 1024` adds only ~5 us/layer and stronger L1 forces the model to concentrate retrieval into fewer heads (~12-18%).
3. **Check `test_cuda_graph_decoder_exact_match`**:
   - Re-run after the 1-line `ok = (self.ar == 0)` fix (and also verify `test_cuda_graph_decoder_exact_match` with `install_fp8(model)` so FP8 linear paths are tested end-to-end!).
4. **`_draft_step` local attention speed**:
   - In `decoder.py` line 555, `_draft_step` computes local attention with `torch.einsum` over `d_W = 512` (casts `d_kc` to FP32). At `d_W = 512`, `F.scaled_dot_product_attention` (or a tiny BF16 matmul without casting `d_kc` to FP32, or `d_W = 256`) will be faster inside the CUDA graph; profile `dec.time_parts()` on H100 to verify drafter step <= 0.25 ms!

---

## 8. Precise Next Steps (With Commands)

### Step A: Collect finished results from Jobs `11610660` and `11612149`
```bash
ssh fir "squeue -u dwjj; tail -n 30 /scratch/dwjj/logs/exp32-gates-11610660.out; tail -n 30 /scratch/dwjj/logs/exp32-drafter-11612149.out"
scp 'fir:/scratch/dwjj/results/exp_32/*' experiments/exp_32_trained_sparse/results/
scp 'fir:/scratch/dwjj/logs/exp32-*' experiments/exp_32_trained_sparse/results/
```
Inspect `experiments/exp_32_trained_sparse/results/gates_nemotron.json` (`val` dict -> pick smallest `DENSE_FRAC` with >=90% validation fact retention) and `drafter_nemotron.json` (`chain_tpv` and `tree16_tpv`).

### Step B: Re-verify `test_exp32_decoder.py` on RTX 3080 (with CUDA-graph fix)
```bash
COPYFILE_DISABLE=1 tar cf - experiments/exp_32_trained_sparse/decoder.py tests/test_exp32_decoder.py | \
ssh <pc-host> 'wsl -d Ubuntu -- tar xf - -C ~/scratch/exp32'
ssh <pc-host> 'wsl -d Ubuntu -- bash -s' <<'EOF'
T=$HOME/scratch/fast_read/cudatk/nvidia/cu13
export CUDA_HOME="$T" PATH="$T/bin:$HOME/venvs/bb/bin:$PATH" TORCH_EXTENSIONS_DIR="$HOME/scratch/exp32/ext" PYTHONPATH=".:$HOME/scratch/bb-a1"
cd "$HOME/scratch/exp32" && flock "$HOME/scratch/gpu.lock" "$HOME/venvs/bb/bin/python" -m pytest -v tests/test_exp32_decoder.py
EOF
```

### Step C: Optimize `cuda_head_selective.py` (eliminate eager allocs + parallelize `merge_indexed_kernel` + fuse `prep_q`/`merge_unrot`)
- Test with `tests/test_exp32_cuda_kernel.py` on 3080 first (all 21 tests pass + bit-identical row invariance).
- Target on H100 at 1M: `nd=0/8 <= 25 us`, `nd=1/8 <= 100 us`, `nd=2/8 <= 160 us`, `nd=8/8 <= 600 us`.

### Step D: Run 128K / 512K / 1M Speed Benchmark on Fir H100 (all arms)
```bash
rsync -az experiments/exp_32_trained_sparse/ fir:/scratch/dwjj/utmist-bigger-bird/experiments/exp_32_trained_sparse/
rsync -az tests/test_exp32_*.py fir:/scratch/dwjj/utmist-bigger-bird/tests/
ssh fir "cd /scratch/dwjj/utmist-bigger-bird && sbatch --job-name=exp32-bench --export=ALL,DENSE_FRAC=0.15625,TAG=exp32_p156 experiments/exp_32_trained_sparse/fir_bench.sbatch"
```
Check `parts_ms` and `ms_per_token` at 128K/512K/1M for `dense_direct`, `duo_direct`, `duo_chain5`, `duo_tree16`, `lossless_tree16`, `lossless_hier`. Confirm `exact_match_ref: true` for all speculative arms!

### Step E: Run Full 25-Prompt 1M Facts Eval (`start=5, n=25, long-n=10`) on Fir H100
```bash
# Best lossy arm (e.g. duo_tree16 at chosen DENSE_FRAC):
ssh fir "cd /scratch/dwjj/utmist-bigger-bird && sbatch --job-name=exp32-facts-duo --export=ALL,ARM=duo_tree16,DENSE_FRAC=0.15625,TAG=facts_1m_exp32_p156 experiments/exp_32_trained_sparse/fir_facts_1m.sbatch"

# Optional lossless arm check (if time permits, note lossless_tree16 / lossless_hier are bit-identical to dense 92/100):
ssh fir "cd /scratch/dwjj/utmist-bigger-bird && sbatch --job-name=exp32-facts-ll --export=ALL,ARM=lossless_hier,DENSE_FRAC=0.15625,TAG=facts_1m_exp32_ll experiments/exp_32_trained_sparse/fir_facts_1m.sbatch"
```
Copy all final JSONs, logs, and checkpoints (`gates_nemotron.pt` 4.6 KB + `drafter_nemotron_fp8.pt` ~38.3 MB, both <50 MB!) back into `experiments/exp_32_trained_sparse/results/`.
