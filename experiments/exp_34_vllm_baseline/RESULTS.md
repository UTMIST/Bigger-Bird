# Exp 34: outside baseline (vLLM 0.28.0, EAGLE-3, DFlash, FOLD + DFlash) vs our decode

Batch 1 on one H100 (Fir). Model: Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct, greedy. Prompts are exp 31
`bench_honest`'s held-out set: exp 33 eval_plan_v2, 6 documents per length (pg19 ×2, arxiv, govreport, wiki, code).
The token ids are byte-identical to exp 31's cached `honest_exp33_evalv2.pt`. We generate 256 and 1024 new tokens,
and many answers stop earlier at EOS.

Files: `experiments/exp_34_vllm_baseline/results/`. Per arm it holds the JSONL with output ids, tpot and acceptance, plus
`compare_*.json` and the Fir logs.

## Setup

- **vLLM:** 0.28.0 (the version FOLD pins), torch 2.13.0+cu130, flashinfer 0.6.16.post3. It lives in its own venv
  (`/scratch/dwjj/venvs/vllm`) and never touches `venvs/bb`. FOLD is installed from commit 22beb43a.
- **Engine settings:** FOLD's `run.py` defaults (max_num_seqs 1, chunked prefill 8192, no prefix caching, CUDA
  graphs at the spec sizes), adapted as `run_vllm.py`.
- **ms/token:** TPOT = (end − first token) / (tokens − 1). Prefill (TTFT) is excluded, as in our numbers.
  "tw" weights by tokens; "mean" averages per prompt.
- **tpv:** 1 + accepted / verify rounds, the same definition as exp 31's tpv.
- **Ours:** the exp 32 decoder with every head dense (`dense_direct`): FP8 weights, 4-bit TurboKV, prefix kernels,
  CUDA graphs. This is the plain step exp 31 builds on. Script: `our_greedy.py`.
- **Drafters:**
  - EAGLE-3: `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`, 4 speculative tokens.
  - DFlash: `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`, 9 tokens, block-parallel.
  - FOLD: the same DFlash drafter with FOLD's far-memory attention, window 2048, α = 2 (the paper's Llama setting).
  - All three were trained for Llama-3.1-8B-Instruct, which UltraLong is fine-tuned from.
- **FOLD is draft-side only.** The target and verification are unchanged (FOLD README), so it fits the
  "approximate only on the draft side" rule.

## 128K (6 prompts)

| arm | weights / KV | new | ms/token tw (mean) | tpv | vs stock 11.7 | vs ours 6.97 | same output as own AR |
|---|---|---:|---:|---:|---:|---:|---:|
| **ours** dense plain | FP8 / 4-bit | 1024 | **6.97** (6.98) | 1 | 1.68× | 1.00× | - |
| exp 31 honest spec (8 prompts, 6 shared) | FP8 / 4-bit | 256 / 1024 | 6.31 / 6.33 (mean) | 4.87 / 4.85 | 1.85× | 1.10× | 8/8 (`match=True`) |
| vLLM AR | BF16 / BF16 | 256 / 1024 | 12.49 / 12.54 | 1 | 0.94× | 0.56× | (ref) |
| vLLM AR | FP8 / FP8 | 256 / 1024 | 8.20 / 8.23 | 1 | 1.43× | 0.85× | (ref) |
| vLLM EAGLE-3 | BF16 / BF16 | 256 / 1024 | 13.29 / 14.22 | 1.06 / 1.07 | 0.85× | 0.50× | 4/6, 3/6 |
| vLLM DFlash | BF16 / BF16 | 256 / 1024 | 9.35 / 9.65 | 1.54 / 1.47 | 1.23× | 0.73× | 3/6, 3/6 |
| vLLM DFlash | FP8 / FP8 | 256 / 1024 | 6.34 / **5.79** | 1.51 / 1.66 | 2.02× | 1.20× | 6/6, 5/6 |
| **vLLM FOLD + DFlash** | BF16 / BF16 | 256 / 1024 | 5.24 / **4.77** (5.18) | 2.76 / 3.03 | 2.45× | 1.46× | 3/6, 2/6 |
| vLLM FOLD + DFlash | FP8 / FP8 | | fails: FOLD's drafter attention rejects an FP8 KV cache | | | | |
| vLLM FOLD + DFlash (`fold_w8`) | FP8 / BF16 | 256 / 1024 | **4.52** (4.64) / engine died (CUDA OOM, note 6) | 2.78 / - | 2.59× (256) | 1.54× (256) | no AR run at this precision; 1/6 vs every reference |

"vs" columns use the 1024 tw number (the 256 number for `fold_w8`, whose 1024 run died). "Same output as own AR" compares against vLLM's own greedy run at the same
precision: the BF16 arms against BF16 AR, the FP8 arms against FP8 AR.

## 512K (6 prompts, 1024 new tokens)

BF16 KV at 512K needs about 64 GiB on top of the weights. It does not fit with BF16 weights, so all 512K arms run FP8.

| arm | weights / KV | ms/token tw (mean) | tpv | vs stock 23.8 | vs ours 11.85 | same output as own AR |
|---|---|---:|---:|---:|---:|---:|
| **ours** dense plain | FP8 / 4-bit | **11.85** | 1 | 2.01× | 1.00× | - |
| exp 31 honest spec (8 prompts) | FP8 / 4-bit | 7.77 / 6.17 (mean, 256 / 1024) | 5.20 / 6.82 | 3.06× / 3.86× | 1.53× / 1.92× | 8/8 |
| vLLM AR | FP8 / FP8 | 18.08 (18.12) | 1 | 1.32× | 0.66× | (ref) |
| vLLM DFlash | FP8 / FP8 | 13.41 (14.30) | 1.56 | 1.77× | 0.88× | **0/6** |
| vLLM FOLD + DFlash (`fold_w8`) | FP8 / BF16 | does not fit: 74.29 GiB of BF16 KV needed for max-model-len 526,336, 62.28 GiB available at gpu_memory_utilization 0.96 (vLLM: max length 441,232) | | | | |

Prefill (TTFT, not in ms/token):
- 128K: 8.8 s (vLLM FP8), 10.3 s (vLLM BF16), 8.5-10.4 s (ours)
- 512K: 117 s (vLLM FP8), 44-53 s (ours)

## What this says

1. **Plain decode: ours is the fastest plain step measured.**
   - 128K: 6.97 ms, against 8.23 ms for vLLM's best (FP8 weights + FP8 KV) and 12.5 ms for vLLM BF16.
   - 512K: 11.85 ms against 18.08 ms.
   - The gap is the 4-bit KV read (about half the bytes of FP8 KV) plus our fused step. The gap grows with length:
     1.18× at 128K, 1.53× at 512K.
2. **Spec decode: FOLD + DFlash in stock vLLM is faster per token than exp 31 at 128K.**
   - 4.77 ms (BF16) vs 6.33 ms, even though its plain step is 1.8× slower (12.5 vs 7.0 ms).
   - It wins on cost per verify round, not on acceptance:
     - FOLD: about 4.8 × 3.0 ≈ 14.5 ms per round, which is 1.16× its own AR step.
     - exp 31: about 6.3 × 4.85 ≈ 30.6 ms per round, which is 4.4× its own plain step.
   - Derived figures, ms/token × tpv, not measured per round.
   - With FP8 weights (`fold_w8`, BF16 KV) FOLD reaches 4.52 ms at 256 new tokens, 1.40× faster than exp 31's
     6.31 ms on the same 256-token setting.
   - So exp 31's drafting plus verify overhead per round is the thing to attack. FOLD's draft (one block-parallel
     forward of a small drafter) plus verify (10 query tokens over the cache) costs barely more than one AR step.
3. **Acceptance: the stock drafters are near useless at 128K without FOLD.**
   - EAGLE-3 reaches tpv 1.07, which makes it slower than AR. DFlash reaches 1.5.
   - FOLD lifts DFlash to 2.8-3.0 with no training.
   - Our drafter tpv on this text was 1.15-1.21 (exp 32 section 12). exp 31 reaches 4.85 by mixing in lookup/n-gram
     drafts.
   - FOLD's far-memory trick is a draft-side, training-free idea we could port to our drafter.
4. **512K, same weight/KV precision:** vLLM DFlash FP8 (13.4 ms) does not beat our plain step (11.85 ms).
   FOLD has no 512K number on one H100:
   - with FP8 KV, FOLD's drafter attention fails (note 5)
   - with BF16 KV, the cache does not fit (74.3 GiB needed, 62.3 GiB available)
   - exp 31 (6.17-7.77 ms) is the fastest measured at 512K

## Agreement with greedy (lossless check)

- **vLLM vs our greedy: 0-1/6 identical at every arm and length.**
  - The first divergence is at tokens 1-12 on 5/6 prompts at 128K, and at tokens 0-17 at 512K.
  - vLLM's own BF16 and FP8 AR runs diverge from each other just as early (tokens 1-11).
  - So this is precision (4-bit vs FP8/BF16 KV, kernel order) at near-ties, not a bug. Decoded text on both sides is
    coherent.
  - At 512K the two stacks often answer about a different part of the multi-document prompt. Examples: govreport
    (DOD aircraft vs federal records) and code (DifferentialExtension vs Graph). Our 4-bit KV changes what the model
    attends to at that length.
  - "Lossless" for us therefore means equal to our own 4-bit greedy. That holds: exp 31 / exp 32 chain spec ==
    direct, 4/4 and 8/8.
- **vLLM spec vs vLLM's own AR at the same precision: not bit-exact.**
  - At 128K: BF16 EAGLE-3 4/6, 3/6; DFlash 3/6; FOLD 3/6, 2/6; FP8 DFlash 6/6, 5/6.
  - At 512K: FP8 DFlash 0/6.
  - The verify kernels see T = 10 query rows, while AR sees 1. vLLM's attention and GEMM numerics are not
    row-invariant, so a near-tie can flip.
  - Under our rule (output must equal the model's own greedy decode), none of the vLLM spec arms pass as shipped.
  - Their speedups are for "same distribution" decoding, not bit-equal greedy. Our row-invariant kernels
    (`fp8_gemv`, exp 31 verify) are what make bit-equality hold for us.

## Problems hit (all fixed)

1. **Alliance's `_manylinux` shim rejects PyPI wheels.** Fixed by installing with `PYTHONPATH` unset.
2. **The Fir checkout lacked exp 31's `bench_honest.py`.** The exp 31 worker runs from `/scratch/dwjj/bbdev*`.
   Fixed by copying it unchanged, plus their cached prompt file.
3. **Repo shadowing (job 11706448).** The repo's top-level `kernels/` package hides HF `kernels`, which vLLM's model
   registry imports, because engine subprocesses put the cwd on `sys.path`. The vLLM stage now runs from
   `/scratch/dwjj/vllm_run` and asserts which `kernels` it imports.
4. **FP8 + DFlash: "hf_overrides must be a dict for get_quant_config".** FOLD's `DraftRopeCache` is a callable.
   Fixed with a drafter copy, `/scratch/dwjj/models/DFlash-UltraChat-maxpos1M`: weights symlinked,
   `max_position_embeddings` 40960 → 1,050,000 in `config.json`, unscaled default RoPE, which is exactly what
   `DraftRopeCache` does.
5. **FOLD + FP8 KV: FlashAttention "query and key must have the same dtype".** This is in FOLD's drafter path, and
   FOLD documents BF16 only. Ran FP8 weights + BF16 KV instead (`fold_w8`).
6. **`fold_w8` at 128K / 1024 new tokens: EngineDeadError from a CUDA OOM (job 11728176, not rerun).**
   - The engine died 52 s after launch, before the first request finished, so the output file is empty.
   - The OOM was in the target's compiled forward: inductor's `empty_strided_cuda((s72, 28672), bf16)` asked for
     448 MiB, the gate_up output of one 8192-token prefill chunk. It failed with 77.67 GiB already allocated and
     0.34 GiB free.
   - Most likely cause: gpu_memory_utilization 0.96 (set so 512K might fit) left about 3 GiB above vLLM's profiled
     peak. FOLD's far-memory side cache is allocated outside that profile and grows with the context.
   - The 256-token run on the same prompts and config survived, so the margin is borderline. The sbatch keeps only
     the last 40 lines per arm, so the log does not show the side-cache size.
   - A rerun at gpu_memory_utilization 0.90 (the 0.90 BF16 `fold` arm ran fine) would very likely complete.

## Fir jobs

All jobs used one H100.

| job | what | time |
|---|---|---|
| 11694217 | first try: bb stage lost pyarrow (PYTHONPATH overwritten) | 3 min |
| 11706448 | ours 128K ok; vLLM arms hit the `kernels` shadowing (cancelled) | 4 min |
| 11708622 | 128K: ar_bf16, ar_fp8, eagle3, dflash, fold at 256 + 1024 | 36 min |
| 11716294 | ours 512K, ar_fp8 512K; dflash_fp8 / fold_fp8 failed (hf_overrides) | 32 min |
| 11723964 | dflash_fp8 128K + 512K; fold_fp8 fails (FP8 KV) | 29 min |
| 11728176 | fold_w8: 128K/256 ok; 128K/1024 CUDA OOM; 512K KV does not fit | 10 min |

## Reproduce

```
sbatch --job-name=exp34-vllm --export=ALL,VCUDA=13.2,LENS="131072 524288",ARMS="ar_fp8 dflash_fp8 fold_w8" \
    experiments/exp_34_vllm_baseline/fir_vllm.sbatch
```

Outputs that already exist are skipped. `compare.py` runs at the end of each length.
