# Prior art for lossless batch-1 long-context decode (exp 25 / 31 / 32 / 33)

Date: 2026-12-18. Scope: Nemotron-8B-UltraLong-1M (Llama-3.1-8B architecture), FP8 weights, 4-bit TurboKV, one H100,
batch 1, output identical to the model's own greedy decode. Approximation is allowed in the draft only.

How this was gathered: papers read through arXiv HTML or PDF (HiDraft through `pdftotext`), plus repo READMEs.
Numbers come from the paper text or tables unless marked **[sum]**. That mark means the number came from a
model-extracted summary of a part I did not read verbatim, so check it before quoting it. "τ" is the paper's accepted
length per target forward, bonus token included, so it matches our tpv. When a paper gives a speedup, its baseline
follows it in brackets.

Our reference numbers, from `exp_31_fast_spec/HANDOFF.md`, `exp_32_trained_sparse/RESULTS.md` and Neon's review 2:

| | 128K | 512K | 1M |
|---|---:|---:|---:|
| stock `StaticDecoder` | 11.7 | 23.8 | 40.6 ms |
| our best plain (exp 32 `dense_direct`, prefix + split-K) | 6.81 | 11.83 | 18.84 ms |
| honest spec best | ~5.0–5.9 (leak-free NIAH) | 11.6 | 12.9 ms, free-form long answers, tpv 3.2 |

At 1M, the verify step costs 744 µs/layer for the wg read at T = 16 against 442 µs/layer for the v8 read at T = 1–4.
The whole KV is about 35.4 GB per verify. Reading it takes 10.6 ms at the 3.35 TB/s HBM peak.

---

## 0. Headline findings

1. **Nobody publishes lossless speculative decoding at 1M on one GPU.** The longest on-GPU results are about 256K: HiDraft
   with DSpark on Qwen3.8-Flash-Next, and FOLD with Qwen3.5-9B and Gemma-4-12B. For Llama-3.1-8B, the longest is
   128K (FOLD, SpecExtend). TriForce goes to 512K, but only with CPU offloading on an L40, against an offloaded AR
   baseline (11.8x at 256K, 12.1x at 512K). That baseline is not comparable to ours. A 1M result would be new.
2. **At 128K a published outside system probably beats us today.** FOLD (training-free, on z-lab's DFlash
   Llama-3.1-8B drafter) runs on one H100 at batch 1 in vLLM. It gets τ 3.77 and 3.40x over vLLM AR on average across
   7 long benchmarks, and up to 4.22x (τ 5.03) on LCA at ~122K. Its Fig. 1 says attention is 46% of an AR step at 128K.
   With BF16 8B weights (~16 GB) that puts vLLM AR near 10 ms/token, which puts FOLD at about **3 ms/token at 128K**.
   Our best at 128K is ~5–6 ms. This is my estimate, not a measurement. Running FOLD on our model (section 3) is
   the most important outside check.
3. **The verify kernel is the largest single lever, and the 2026 kernel papers show how to fix it.** On H100,
   FOSCAR's INT4 decode reaches 91.3% of HBM peak. Zhang's kv4-hopper reaches 82–90% for INT4 at batch ≥ 8. Our wg
   kernel reaches ~45%. Both papers attribute their gains mostly to **structure**: decoded K as the
   *register A operand* of wgmma (S^T = K·Q^T), a cache layout permuted at write time for 128-bit loads, and a TMA
   producer warp feeding two consumer warpgroups. Both report less of the gain from unpack instruction counts, which
   matches our own ablation: "no unpack" saves only 144 µs of 756. Our kernel stages unpacked K/V through SMEM as
   wgmma B operands, which is BitDecoding's layout. Zhang measured BitDecoding at 25% of BW, with 38% of its
   instructions spin-waits.
4. **The draft's distant context should be refreshed from the target's attention at every verify, and given slot
   positions.**
   - HiDraft (Table 3): target-scored pages refreshed every verify give τ 9.73. Selection frozen at prefill gives
     4.79, random pages 4.53, original positions instead of slot positions 5.40.
   - RIFT at 100K: a dynamic draft cache keeps 95.5% of full-KV acceptance, a static one 85.6%.
   - Exp 31's evicted view is scored once at prefill and never refreshed. That is the configuration these papers
     find weakest. Exp 33's drafter has no far context apart from the taps.
5. **Off-the-shelf EAGLE-3 collapses at long context in every paper that tests it.**
   - OWL: τ 1.28 on 4–64K inputs.
   - MASW: 0.44–1.06x at 8–32K.
   - HiDraft: Llama-3.1-8B EAGLE-3 runs at 0.76–0.82x from 8K, and only τ 1.99–2.51 with HiDraft up to 128K.

   The collapse comes from full attention at positions beyond the training length. Exp 33's window-capped, relative
   positions avoid it; that is the same fix as HiDraft's and FOLD's position handling. But our offline zero-shot
   2.9 tpv at 1M is *higher* than any published EAGLE-3 long-context τ. Before trusting `sim.py` for decisions, check
   it against an online run.
6. **Block-parallel drafters now beat EAGLE-3 on τ by a wide margin.** In DFlash's Table 1 (Qwen3-8B, short context),
   DFlash with block 16 gets τ 6.49 / 4.86x and EAGLE-3 with a 16-node tree gets τ 2.96 / 1.76x. A Llama-3.1-8B DFlash
   checkpoint exists (z-lab). FOLD and HiDraft get their best long-context numbers with DFlash-family drafters, not
   EAGLE-3.
7. **The 7–10x at 1M target needs both levers.** That is 4.1–5.8 ms/token vs stock, which is 3.2–4.6x vs our own
   optimized plain step (18.84 ms).
   - Verify near plain-read speed (~14–17 ms per round) with τ ≈ 4 gives about 4.5–5 ms/token, 8–9x.
   - On today's 28 ms verify, even τ = 5 gives about 6 ms, 6.8x.
   - The best published long-context τ for an 8B dense target is 3.8–5.0, at ≤ 128K and on retrieval-heavy text.
   - So 7x at 1M is plausible; 10x is at the edge of anything published.

---

## 1. Map: our components vs the closest prior work

Labels for the last column: **known** = reproduced-known, **improved** = improved-on (same idea, a measurable step
past prior art in scale or exactness), **novel** = no prior art found.

| Our component (where) | Closest prior work | What they did | Context / hardware | Reported result (baseline) | Code / ckpt | Ours |
|---|---|---|---|---|---|---|
| Self-speculation, target weights over a sparse draft view of its own cache (exp 25 / 31) | TriForce [2404.11912]; MagicDec [2408.11049]; SpecAttn [2602.07223] | **TriForce:** full weights over a 4K retrieval cache of chunks scored by mean key, plus a 68M StreamingLLM draft. **MagicDec:** StreamingLLM 512 budget. **SpecAttn:** KV selected from the verify's attention logits, 7% of KV | **TriForce:** 128K on A100; 256K/512K offloaded on L40. **MagicDec:** ≤100K, 8×A100 TP8, batch 32–256. **SpecAttn:** 96–120K on 2×H100 NVL, batch ≤ 20 | **TriForce:** 2.31x (HF + CUDA graphs); acceptance rate 0.92 at 122K. **MagicDec:** τ 2.45 at 100K; ~1.0x at batch 32 for short S; batch 1 never shown. LongSpec measured it at 0.80–1.05x vs FlashDecoding at batch 1. **SpecAttn:** 2.81x throughput (vLLM); τ 6.13 at γ = 7 on LongBench-v2 | TriForce, MagicDec: github.com/Infini-AI-Lab; SpecAttn: none | **known**. Running it at 1M on GPU with a 4-bit cache is past prior art, so **improved** on scale |
| Evicted draft view: score every key from the last 64 prompt queries, keep top 8–16K, never rescan (exp 31 `evict`) | SnapKV-style static selection; RIFT-stat [2610.31098]; HiDraft "w/o per-step refresh" | Static selection after prefill | RIFT: 32K/100K; HiDraft: up to 256K on H100 | **RIFT (Qwen3.5 4B→122B):** 100K retention of full-KV acceptance: SnapKV 59.7%, RIFT-stat 85.6%, RIFT-dyn 95.5%. **HiDraft:** τ 4.79 static vs 9.73 refreshed. **SpecExtend at 16K:** refresh interval barely matters (46.8–48.5 tok/s) | RIFT: none | **known**; the literature finds static selection weakest at ≥ 100K |
| Working set and harvest from verify attention, plus residual tail (exp 31 `ws`) | SpecExtend CMR [2505.20776]; SpecAttn; HiDraft | SpecExtend: last-layer attention of the last accepted token, 32-token chunks, top-64, refresh every 8 steps | SpecExtend: 128K on 1×A100 | SpecExtend + EAGLE on Llama-3.1-8B at 128K: τ 1.73 → 2.72, 2.67x over standard spec decode | github.com/jycha98/SpecExtend | **known**. The residual-tail correction looks **novel**, but exp 31 found dropping it helps |
| GPU prompt lookup + Token Recycling tables (exp 31 / 33 `Lookup`) | PLD; Token Recycling [2408.08696]; REST; SuffixDecoding / HOWL [2510.07535]; TokenSwift [2502.18890] | **Token Recycling:** \|V\|×8 adjacency (1.95 MB) and a static ~80-node, 6-deep tree. **HOWL:** OWL drafter merged with a suffix-tree lookup | **Token Recycling:** short context, A100. **HOWL:** 4–64K on H200. **TokenSwift:** 100K output on A100 | **Token Recycling:** τ 2.70, ~2x (AR); PLD τ 1.75. **HOWL on long inputs:** τ 6.14 vs OWL 4.00 vs EAGLE-3 1.28. **TokenSwift:** 3.1–3.4x at 100K output (AR) | TR: github.com/Luowaterbi/TokenRecycling; TokenSwift: github.com/bigai-nlco/TokenSwift | **known** |
| Confidence-branched trees: chain plus top-2 siblings at low-margin depths (exp 31) | EAGLE-2 dynamic tree; Sequoia [2402.12374]; DSpark confidence scheduling [2607.05147] | EAGLE-2: 60 nodes, depth 6 **[sum]**; Sequoia: DP-optimal hardware-aware tree | Short context; A100 / L40 | Sequoia: up to 4.04x on A100 (baseline not stated in the abstract) | yes | **known** |
| Single-pass wgmma 4-bit verify, T ≤ 16 (64 rows), 744 µs/layer at 1M (`wg_read.py`) | Zhang "Faster than FP8…" [2611.30027]; FOSCAR [2611.09722]; BitDecoding [2503.18773]; BiTonic [2612.13790]; LongSpec hybrid tree attention | **Zhang / FOSCAR:** TMA producer + 2 consumer WGs, register-operand decode, write-time layout. **BitDecoding:** SMEM B operand (like ours). **LongSpec:** FlashAttention over the prefix plus a Triton kernel over the tree, merged by LSE | **Zhang:** H200/H100 at batch ≥ 8, ≤ 16K × batch. **FOSCAR:** H100 at batch 1/8/64, KV 32K | **FOSCAR INT4:** 91.3% of HBM peak (batch 128, 32K); BitDecoding 70%. **Zhang:** INT4 82–90%, NVFP4 79–86% on H100 at batch ≥ 8. **LongSpec:** verify attention 49.9 → 12.5 ms vs HF. Nobody reports batch-1 verify at T = 16 | FOSCAR: github.com/FutureMLS-Lab/FOSCAR; Zhang: github.com/thomaszhang2661/kv4-hopper **[sum]**; BitDecoding: github.com/OpenBitSys/BitDecoding | **known** structure, behind the 2026 state of the art (~45% vs 80–90% of BW). 64-row multi-token packing: **improved** |
| PATHS tree verify that is bit-equal to the committed chain; row-invariant kernels; split-K FP8 GEMV with fixed reduction (exp 31 / 32) | Thinking Machines, "Defeating Nondeterminism" (2025); SGLang / vLLM deterministic modes | Batch-invariant matmul, fixed split *size* for split-KV | Qwen3-8B on vLLM | Deterministic run 26 s → 42 s with the improved attention kernel; batch-invariant matmul ~20% slower than cuBLAS | blog says the split-KV changes are not released | **improved**: I found no published speculative verify that is bitwise equal to plain greedy decoding for tree nodes |
| EAGLE-3 head with a window-capped own KV (W = 1024, relative positions) and taps from layers 2 / 16 / 29 (exp 33) | EAGLE-3 [2503.01840]; LongSpec [2502.17421]; DFlash2 / EAGLE-4 windowed drafters; FOLD [2610.20392]; HiDraft [2612.14420] | **LongSpec:** 1 block, a 512-token sliding window, plus cross-attention to the *target's* KV (GliDe). **FOLD:** window plus all older entries at one virtual position. **HiDraft:** window plus target-selected pages, slot positions | **LongSpec:** ≤ 32K, A100. **FOLD:** ≤ 128K for Llama, ~250K for others, 1×H100 at batch 1. **HiDraft:** ≤ 256K, H100 | **LongSpec:** τ 3.15–4.46, up to 3.26x (FlashDecoding), RepoBench-P. **FOLD on Llama-3.1-8B:** τ 2.28 → 3.77, 2.11 → 3.40x (vLLM AR). **EAGLE-3 on Llama-3.1-8B short context:** τ 6.23, 4.44x | LongSpec ckpts (no 3.1-8B; Llama-3-8B-262k exists); FOLD: github.com/NuyoahNasuS/FOLD; HiDraft: "code coming soon" | **known** (window plus position by slot). A window-only draft at 1M without far context is untested elsewhere |
| Self-distillation on Nemotron greedy outputs at 2K–128K, TTT k = 7, Σ 0.8^k CE on argmax (exp 33 `train.py`) | EAGLE-3 (target-generated responses); EAGLE3-L in OWL (32K); DFlash long adaptation; LongSpec 3-stage recipe; DSpark / DFly2 losses | **DFlash:** CE weighted exp(−(k−1)/γ). **DSpark:** 0.1 CE + 0.9 TV + confidence BCE **[sum]**. **DFly2:** LK distillation. **LongSpec:** CE + anchor-offset indices + noisy training | EAGLE3-L trained at 32K; DFlash adapted with 1.6K LongAlign samples | **EAGLE3-L:** τ 1.28 → 3.23 on LongSpecBench. **DFlash long-adapted:** τ 2.09 → 3.56 at 32K gov_report. **LongSpec:** noisy training +14.7% τ | DeepSpec: github.com/deepseek-ai/DeepSpec; SpecForge | **known**; 128K training is longer than most, a slight **improved** |
| Offline acceptance simulator replaying recorded greedy trajectories (`sim.py`, `sim_accept.py`) | Standard practice (Sequoia acceptance profiling, DSpark offline τ) | | | | | **known** |
| Trained DuoAttention gates (lossy, failed at 1M) (exp 32) | DuoAttention; RIFT / SnapKV for the draft side | | | Our negative result agrees with the literature's static-sparsity losses at ≥ 100K | | **known** negative |
| INT4 W4A16 draft weights (lost) (exp 31 00A) | QuantSpec [2502.10424] (4-bit KV hierarchy plus 4-bit weights) | Self-spec with an INT4 upper half of INT8 KV | ≤ 128K end to end, A6000, batch 1 | 1.35–2.49x (AR); acceptance 94.3% at 128K **[sum]**. The target runs on INT8 KV, so this is not lossless against FP16 | none found | **known**; our negative is consistent |

---

## 2. Reuse list, ranked by expected effect on 1M lossless ms/token

The round-cost arithmetic uses today's 1M parts: verify ~28.5 ms, of which ~24 ms is attention, plus draft plus
~1 ms commit.

### R1. Rebuild the verify read to the Zhang / FOSCAR structure (exp 31 `wg_read.py`)

**What to adopt** (Zhang §4, Table 3 ablation at H200 32×16K; FOSCAR §4):
- **Operand swap, S^T = K·Q^T.** The decoded K becomes the wgmma **A operand in registers**, so decoded K never goes
  back to SMEM. Our 64 query rows map to N = 64, which is valid. Zhang measured 1.28x for this step.
- **Write-time permuted K/V layout.** Each thread does one 128-bit load per row. Zhang measured 1.45x; it was his
  largest single step. TurboKV's cache-write kernel can permute codes for free.
- **One TMA producer warp, mbarrier double buffering on 256-token stages, two consumer warpgroups** with independent
  online softmax, merged at the end. Our `WG_READ_VARIANT=2` is a start, but it is register-starved at 255 regs.
  Splitting the 64 rows or the keys across two consumer warpgroups halves each one's accumulators.
- **Unpack.** Our 11 ops per 8 values (shift / lop3 / hfma2) is already near the published floor: Zhang's INT4
  magic number is 0.625 per value, FOSCAR's 0x4300|q BF16 trick 1.0 per value. Don't spend effort there.
  - Don't fold the (code − 7.5) offset into a z·ΣQ correction. With magic-number offsets of 128 or 1024 that
    subtracts large FP32 terms and invites cancellation.
  - The per-token norm scale stays a per-(row, key) FMUL either way. Folding gives nothing at 64 rows: FOSCAR's cost
    model gives 2·64/128 = 1 op per value, the same as unpacking.
- **Don't use FP8 wgmma** (int4 → E4M3 is exact, q·2^-9). It needs Q in E4M3, which changes the target's arithmetic
  well beyond a reduction-order change. Under the lossless rule it would need a new reference and a facts gate,
  and Zhang has no paired test of FP8 Q against BF16 Q.

**Expected gain.**
- 744 → ~400–450 µs/layer at 1M (75–80% of peak; FOSCAR shows 91% is reachable at batch).
- That saves ~9–11 ms per verify: about −30% ms/token on today's rounds and about −40% once the draft is cheap.
  Plain decoding gets the same gain.
- Caveat: no paper measures batch-1 decode with 64 rows. The split-KV grid at 1M gives enough CTAs, so batch-level BW
  should transfer, but this has not been shown.

**Cheapest test.** First, the `bench_wg.py` synthetic 1M KV microbench of a prototype with only the operand swap and
the permuted layout. Each step is independently measurable, as in Zhang's Table 3. Second, run FOSCAR's or Zhang's
public kernel at G = 4, B = 1, 1M keys on our H100 to learn the achievable BW for the structure before writing ours.
Keep `test_exp31_wg_read.py`'s row-invariance and PATHS tests as the gate. Any reduction-order change needs the 1M
facts rerun, as in 00H.

### R2. Target-guided, per-verify-refreshed far context for the draft

This covers exp 33, and the view in exp 31. **What to adopt** from HiDraft §3.1, Table 3:
- After each verify, score 64-token pages with the queries of the last Q = 8 committed tokens at **one middle
  target layer**. Middle and last scored the same: 9.73 vs 9.74; first layer gave 8.09.
- Fill the far budget with the top pages, keep a 512-token local window, and use a 2K total budget.
- **Give positions by slot, not by origin.** Cache keys unrotated and rotate inside the kernel.
- Our verify already computes exactly these attention scores, since the wg harvest exists. The scoring is about one
  layer's worth of extra reads at most. For exp 31 the same rule applies, so re-score the evicted view from verify
  queries every round.

**For exp 33 the drafter needs KV for the far pages. Two options:**
- **(a) LongSpec / GliDe style.** The drafter cross-attends to the *target's own* 4-bit KV of the selected pages at one
  layer. That costs no extra memory, but the drafter must be trained with that cross-attention.
- **(b) HiDraft style.** Run the 1-layer drafter over the prompt at prefill and keep its KV on the GPU. At BF16 that is
  1M × 8 × 128 × 2 × 2 B ≈ 4.2 GB; at 4-bit, ~1.1 GB. Then read the selected pages at slot positions. HiDraft is
  training-free for drafters trained with a window, which ours is.

**Expected gain.**
- HiDraft: τ 4.47 → 9.73 with DFlash2 on Qwen3.8-27B on retrieval-heavy sets. Its 8-dataset mean speedup goes
  2.82 → 4.04x.
- On Llama-3.1-8B EAGLE-3 the gain is only to τ 1.99–2.51.
- FOLD (all far context at one virtual position, no selection) on Llama-3.1-8B: τ 2.28 → 3.77.
- Gains are largest on retrieval / aggregation and small on short-horizon generation. For free-form long answers
  expect +10–30% τ rather than 2x.

**Cheapest test.**
- `sim.py` replay: dump, per round, the mid-layer page scores from the recorded `tapped_forward` (or recompute them from
  the saved cache). Mask the drafter's teacher-forced attention to the selected pages plus the window, with slot
  positions. Compare tpv at 128K / 512K / 1M with a frozen prefill selection and with random pages. Those are HiDraft's
  controls and catch a no-op.
- For option (a) this needs a short fine-tune first. Option (b) is zero-train.

### R3. Try a block-parallel drafter: DFlash (z-lab Llama-3.1-8B-Instruct) plus FOLD far memory (alongside exp 33)

**What to adopt.**
- One draft forward proposes 10–16 tokens. Block 10 for LLaMA-3.1; the drafter has 5 layers with KV injection of target
  hidden states from 5 layers.
- In DFlash's Table 1 (Qwen3-8B, short context), τ 6.49 vs EAGLE-3's 2.96 with a 16-node tree. The 16-node tree
  matches our verify budget.
- FOLD makes the released Llama-3.1-8B DFlash work to 128K without training.
- Cost for us: one 5-layer forward per round instead of k chained EAGLE-3 steps. That is comparable at batch 1, about
  ~1–1.5 ms.
- It fits our T ≤ 16 verify: a block of 10–15 plus the root.

**Risks.**
- Its taps come from Llama-3.1-8B-Instruct. Nemotron-UltraLong is continued-trained, but zero-shot EAGLE-3
  transferred (2.9 tpv), so this is likely OK.
- The drafter is trained at 3K, so it needs FOLD or HiDraft-style far-context handling at 1M.

**Cheapest test.** Load the z-lab checkpoint (https://hf.co/collections/z-lab/dflash) into `sim.py`. Tap the 5 layers it
expects; `taps.tapped_forward` takes arbitrary layers, but the dumps would need regenerating. Replay the exp 33 eval
trajectories at 128K–1M with and without FOLD's far memory. This is a zero-train tpv number to set against the
fine-tuned EAGLE-3.

### R4. Drafter training choices (exp 33 `train.py`, `gen_data.py`)

- **Loss.**
  - DSpark trains with 0.1·CE + 0.9·TV against the target distribution **[sum]**. DFly2 uses LK distillation. DFlash
    uses position-decayed CE w_k = exp(−(k−1)/γ). Ours is 0.8^k CE on argmax.
  - Dump top-32 logits in `gen_data.py` to enable a KL or TV term. Neon's rank 1 de-risk is the right test: re-score
    ~200 shards and compare tpv for k = 4 and 8 trees in `sim.py`.
- **Small long-context adaptation data is enough.** DFlash: 1.6K LongAlign samples took τ 2.09 → 3.56 at 32K. OWL's
  EAGLE3-L: 32K training took 1.28 → 3.23. Exp 33's 2K–128K mix already covers this. Don't scale data before scaling
  far context (R2).
- **LongSpec "flash noisy training"** (+14.7% τ, text only) and **anchor-offset indices** (needed only when the drafter
  uses absolute positions; ours are window-relative, so skip).
- **Training-time test** is already EAGLE-3-faithful. DFlash notes TTT makes long-context EAGLE training costly; ours
  is window-capped, so that is fine.

### R5. Stronger lookup branch (exp 31 / 33 lookup)

- HOWL (a suffix-tree lookup merged with a learned drafter) raised τ from 4.00 to 6.14 on 4–64K long-input chat. That
  is the largest lookup-hybrid gain published at long context.
- Replace the tri / bi / uni hash with a **suffix structure over prompt plus generation** (SuffixDecoding-style
  longest match), and **allocate lookup rows only when they hit**. Exp 33 already saw a fixed `+lookup_n4` *hurt* at
  1M: 2.864 vs 2.963.
- Test: `sim.py` offline, no GPU.

### R6. Verify width beyond 16

- Published trees are larger: EAGLE-2/3 use ~60 nodes **[sum]**, Token Recycling ~80, LongSpec [4,16,16,16,16].
- At 1M, a 64-row tile is already near the FP16 tensor ridge. The compute floor is ~278 µs/layer at T = 16, against a
  321 µs byte floor. T = 32 would make the read compute-bound.
- Only pursue it if `sim.py` shows tpv(31)/tpv(15) > ~1.35 (Neon's threshold). The literature gives no reason to expect
  that for free-form text.

### R7. Existing checkpoints worth a zero-shot sim run

| Checkpoint | Notes |
|---|---|
| `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` | Already used |
| `lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge` | Alternative init |
| z-lab DFlash Llama-3.1-8B (R3) | |
| `sail/longspec-Llama-3-8B-Instruct-262k` | Llama-3 vocabulary, same 128,256 tokens. Cross-attends to the target's KV, so it needs the target KV layout in BF16. Low priority |

No public drafter exists for Nemotron-UltraLong or any other 1M model. NVIDIA's speculative collection has
`gpt-oss-120b-Eagle3-long-context`, but no Llama-3.1-8B EAGLE-3 and no long-context acceptance numbers.

---

## 3. Outside baselines on our model and hardware

Nemotron-8B-UltraLong-1M is a Llama-3.1-8B architecture, so Llama-3.1-8B tooling loads it. Memory decides what fits:
BF16 KV at 1M is ~128 GB and does not fit, FP8 KV is ~64 GB, and our 4-bit cache is ~35 GB.

| System | Runs on our setup? | Effort | Number to beat (theirs, on their setup) |
|---|---|---|---|
| **vLLM AR, FP8 weights + FP8 KV** (honest non-spec baseline) | 128K / 512K yes; 1M marginal (64 GB KV + 8 GB weights on 80 GB) | Low | Expect ~5 / ~12 / ~22–25 ms at 128K / 512K / 1M from bytes / ~80% BW (my estimate). Our plain 6.81 / 11.83 / 18.84 should already be competitive. Report this next to "stock" so the speedups don't rest on a weak baseline |
| **FOLD + DFlash (z-lab Llama-3.1-8B) in vLLM** | 128K yes (BF16 KV); 512K maybe with FP8 KV; 1M no | Low–medium: training-free, public code and checkpoint | τ 3.77 avg, 3.40x avg / 4.22x best over vLLM AR at ≤ 128K, 1×H100 at batch 1. My estimate is **~3 ms/token at 128K**. Our honest 128K is ~5–6 ms |
| **SGLang / vLLM EAGLE-3 (yuhuili ckpt)** | 128K yes | Low | Expect collapse: HiDraft measured 0.76–0.82x from 8K on Llama-3.1-8B. Worth running once to show the window and position fix matters |
| **SpecExtend + EAGLE (HF)** | 128K yes (A100-tested) | Medium | Llama-3.1-8B at 128K: τ 2.72, 22.59 tok/s on A100 (= 44 ms/token, HF-based, slow AR) |
| **MagicDec (gpt-fast)** | 128K yes | Medium | At batch 1 it is weak (0.80–1.05x per LongSpec). A good "self-spec done naively" control for exp 31 |
| **TriForce** | Needs a port to Llama-3.1 and our cache | Medium–high | 2.31x at 128K on A100 (HF + CUDA graphs) |
| **LongSpec** | Needs a drafter trained for our target, and BF16 target KV for its cross-attention | High | τ 3.2–4.5, ≤ 3.26x vs FlashDecoding at ≤ 32K on A100 |
| HiDraft, DFly2 | HiDraft code not released ("coming soon"); DFly2 needs a native DSA-sparse target | n/a | DFly2 is not applicable to a dense target |

The minimum honest comparison is two runs: vLLM AR with FP8 KV at 128K / 512K, and FOLD + DFlash at 128K. If FOLD
beats us at 128K, say so and use it as the bar.

---

## 4. Are our targets sane?

**Best published lossless speedups at ≥ 128K** (all batch 1 unless noted):

| Work | Target, context | Hardware | τ | Speedup (baseline) |
|---|---|---|---|---|
| FOLD | Llama-3.1-8B, ≤ 128K | 1×H100, vLLM | 3.77 avg / 5.03 LCA | 3.40x avg, 4.22x best (vLLM AR) |
| SpecExtend | Llama-3.1-8B, 128K | A100 | 2.72 | 2.67x (standard spec, HF) |
| HiDraft | DSpark on Qwen3.8-Flash-Next, 32K–256K | H100 / 2×H100 | 5.43 at 256K | 3.75–3.87x (target alone). Hybrid / linear-attention target, so attention is a small share of the step |
| HiDraft | DFlash2 on Qwen3.8-27B, retrieval sets | H100 | up to 9.7 (Table 3) | 6.22–7.90x (target alone), the largest published long-context speedup. Retrieval-heavy, context length per dataset not broken out |
| DFly2 | 3 DSA targets, 128K | H20 TP8 | 3.8–4.0 | 2.4–3.2x decode (target) |
| TriForce | Llama2 / LWM 128K; LWM 256K / 512K | A100; L40 offload | acceptance 0.92 at 122K | 2.31x on-chip; 11.8x / 12.1x at 256K / 512K **vs an offloaded AR**, not comparable |
| SpecAttn | Qwen3-8B, 96–120K | 2×H100 NVL | 6.1 (γ = 7) | 1.29x over the best sparse self-spec; 2.81x throughput vs vLLM (mostly short input) |

**Longest context reported anywhere:** 512K (TriForce, offloaded) and ~256K on GPU. **Nobody reports 1M.**

**Plausibility of 7–10x at 1M vs stock 40.6 ms** (4.1–5.8 ms/token). Round cost ≈ verify + draft + ~1 ms.

| Scenario | Round | τ (tpv) | ms/token | vs stock |
|---|---:|---:|---:|---:|
| Today's verify (~28.5 ms), EAGLE-3 draft ~1.5 ms | ~31 ms | 3.2 (our free-form now) | 9.7 | 4.2x |
| Today's verify, EAGLE-3 draft ~1.5 ms | ~31 ms | 4.0 | 7.8 | 5.2x |
| Today's verify, EAGLE-3 draft ~1.5 ms | ~31 ms | 5.0 | 6.2 | 6.5x |
| Verify at 80% BW (~13.5 ms attention + ~4 ms linears) + draft | ~19.5 ms | 3.2 | 6.1 | 6.7x |
| Same | ~19.5 ms | 4.0 | 4.9 | 8.3x |
| Same | ~19.5 ms | 5.0 | 3.9 | 10.4x |

- So 7x needs R1 plus τ ≈ 3.5, and 10x needs R1 plus τ ≈ 5 on free-form 1M text. τ ≈ 5 is FOLD's best single
  benchmark (code completion, LCA) at 128K, with a drafter that reads far context.
- Against an optimized AR baseline, which is how papers report, 10x vs stock is ~4.7x vs our own 18.84 ms plain step.
  That is above every published ≥ 128K number except HiDraft's retrieval-heavy DFlash2 runs.
- 7x is plausible. 10x is a stretch goal that needs both levers and favourable text.
- **Always quote speedups against our optimized plain step and vLLM AR as well as stock.**

**What the best papers do that we don't:**
1. A drafter that reads target-selected far context, refreshed every verify, at slot positions (HiDraft, SpecExtend,
   FOLD; DFly2 for sparse targets).
2. Block-parallel drafters (DFlash / DSpark) with τ well above EAGLE-3 at a single draft pass.
3. Verify and decode kernels at 80–90% of HBM BW for 4-bit KV.
4. Suffix-style lookup hybrids (HOWL).
5. Honest outside baselines: vLLM / SGLang AR on the same GPU.

---

## 5. Published evidence against some of our planned directions

1. **Static (prefill-frozen) draft selection loses at ≥ 100K.**
   - HiDraft Table 3: τ 4.79 frozen vs 9.73 refreshed. Its refresh-interval sweep goes 7.0 at k = 1 down to 4.9
     with no refresh.
   - RIFT: stat 85.6% vs dyn 95.5% of full-KV acceptance at 100K.
   - This argues against keeping exp 31's `evict` view static.
   - Counterpoint: SpecExtend at 16K saw almost no sensitivity to refresh interval. Our own D / D2 tables, invalidated
     by the leak, favoured the static view only together with dropping the tail. Re-test on the leak-free bench.
2. **Off-the-shelf full-attention EAGLE-3 at long context** (OWL τ 1.28; MASW 0.44–1.06x; HiDraft 0.76–0.82x). This
   is the failure mode exp 33's window-capped relative positions avoid. Don't drop that cap.
3. **Self-speculation with full target weights at batch 1 has a weak draft cost profile.**
   - LongSpec measured MagicDec at 0.80–1.05x at ≤ 32K.
   - HiDraft's related work notes that drafting "still executes the target model's full weights."
   - At 1M our self-spec still wins because KV dominates, but 4 × ~5 ms of draft per round caps it (Neon rank 5).
     The literature agrees this path is dominated once a small drafter reaches τ ≥ 4.
4. **INT4 draft weights.** QuantSpec's positive result (≤ 2.49x at 128K) is on A6000 vs AR with 7B models, and its
   target runs INT8 KV, so it is not lossless against FP16. Our negative result (slow Triton W4 kernel, −10%
   agreement) is not contradicted by it.
5. **FP8 tensor-core verify.** int4 → E4M3 is exact, but FP8 wgmma requires Q in E4M3. No paper shows a paired test of
   FP8 Q against BF16 Q, and BiTonic's SimDQ is approximate by design. Using it would change the target, not just the
   reduction order. Keep FP16 / BF16 operands for the verify.
6. **Lossy target-side sparsity.** Our DuoAttention failure has no published counter-example at 1M. Every lossless
   paper above keeps the target dense; DFly2 uses a target that was *natively trained* sparse.
7. **Larger verify trees at 1M.** Nobody shows a gain above ~16 verify rows at long context, and the compute ridge
   (above) makes T = 32 expensive. Low priority unless `sim.py` says otherwise.

---

## Sources

- LongSpec: https://arxiv.org/abs/2502.17421 · https://aclanthology.org/2026.acl-long.83/ · https://github.com/sail-sg/LongSpec
- HiDraft: https://arxiv.org/abs/2612.14420 · https://github.com/sgl-project/sglang/issues/57142 · https://github.com/sharar-project/HiDraft
- DFly2: https://arxiv.org/abs/2611.34776 (code pointer: https://github.com/Tencent/AngelSpec, not checked)
- FOLD: https://arxiv.org/abs/2610.20392 · https://github.com/NuyoahNasuS/FOLD
- SpecExtend: https://arxiv.org/abs/2505.20776 · https://github.com/jycha98/SpecExtend
- RIFT: https://arxiv.org/abs/2610.31098
- OWL / LongSpecBench: https://arxiv.org/abs/2510.07535
- MASW ("Strong Drafts Need Compact Memories"): https://arxiv.org/abs/2608.30252
- SpecAttn: https://arxiv.org/abs/2602.07223
- DFlash: https://arxiv.org/abs/2602.06036 · https://github.com/z-lab/dflash · https://hf.co/collections/z-lab/dflash
- DSpark: https://arxiv.org/abs/2607.05147 · https://github.com/deepseek-ai/DeepSpec
- TriForce: https://arxiv.org/abs/2404.11912 · MagicDec: https://arxiv.org/abs/2408.11049 · QuantSpec: https://arxiv.org/abs/2502.10424
- EAGLE-3: https://arxiv.org/abs/2503.01840 · https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B · SpecForge: https://github.com/sgl-project/SpecForge · https://huggingface.co/lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge
- NVIDIA drafters: https://huggingface.co/collections/nvidia/speculative-decoding-modules · https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context
- Token Recycling: https://arxiv.org/abs/2408.08696 · Sequoia: https://arxiv.org/abs/2402.12374 · TokenSwift: https://arxiv.org/abs/2502.18890 · RAPID (not lossless): https://arxiv.org/abs/2502.20330
- 4-bit KV kernels: https://arxiv.org/abs/2611.30027 (Zhang) · https://arxiv.org/abs/2611.09722 (FOSCAR, https://github.com/FutureMLS-Lab/FOSCAR) · https://arxiv.org/abs/2503.18773 (BitDecoding, https://github.com/OpenBitSys/BitDecoding) · https://arxiv.org/abs/2612.13790 (BiTonic)
- Batch invariance: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- TurboQuant (our KV format): https://arxiv.org/abs/2504.19874

Not read: EAGLE-4, "Native Draft Architectures for Speculative Decoding in the Coding Era" (arXiv 2612.05048), ASPIRE
(arXiv 2609.17943), SpecStream (arXiv 2609.33184, abstract only), and the AngelSpec code.
