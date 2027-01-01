# Exp 35: DFlash Block-Diffusion Drafter Fine-Tuning (Preparation)

Fine-tuning preparation for a DFlash block-parallel drafter (`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`, 5 Qwen3-style
layers, block size 10, ~1.05B trainable params) targeting `Nemotron-8B-UltraLong-1M` (FP8 weights, 4-bit TurboKV,
lossless batch-1 speculative decoding at 128K–1M on 1×H100).

All exp 35 code lives in `experiments/exp_35_dflash_ft/` and imports from `experiments/exp_33_long_drafter/` without
editing any exp 33 files.

## 1. Data Plan Verdict

Inspection of Fir scratch (`$SCRATCH/results/exp_33/`):
- **`train/`** (79 shards, 2,471 conversations, 2,151,972 rows, 1,442,829 gen tokens): `taps.shape = (n, 3, 4096)`,
  `tap_layers = None` — **ONLY EAGLE-3's 3 entering layers `(2, 16, 29)`**.
- **`train_soft/`** (21 shards, 645 conversations): `taps.shape = (n, 3, 4096)`, `tap_layers = [2, 16, 29]` — also
  3 layers only.
- **`evalv2/`** (4 shards, 30 held-out trajectories): `taps.shape = (n, 6, 4096)`, `tap_layers = [2, 16, 29, 9, 23, 30]`
  — **already contains all 5 DFlash layers**; no eval regeneration needed.

DFlash conditions on `target_layer_ids = [1, 8, 15, 22, 29]` = entering layers `(2, 9, 16, 23, 30)`. It is missing
layers `(9, 23, 30)` in the existing training shards.

**Solution (`gen_dflash_data.py`, resumable):**
- **Recommended `--mode replay` (~1.2 H100-h total for all 2,471 conversations):** Verified on Fir that exp 33's
  deterministic `train_plan(seed=3300+part, part, nparts=2)` reproduces every `pos0` and prompt tail `ext0`
  token-for-token. Replay prefills each document once (`~0.65 H100-h`) and teacher-forces the already-recorded `fed`
  sequences in 16-row chunks via `TapSession(..., extra_taps=(9, 23, 30)).extend(...)` with `--read-kernel cuda`
  (the kernel exp 33 recorded with), slicing to the 5 DFlash layers `[2, 9, 16, 23, 30]` (~88 GB). Section 5 lists
  what bit-exact replay actually needed. This is **4–5×
  cheaper** than fresh autoregressive decoding (~5.0 H100-h) and keeps the exact same 2,471 conversations as exp 33.
- **Fallback `--mode generate`:** Resumable fresh self-distillation with `--extra-taps 9,23,30`.

**Disjointness (`disjoint.py`):**
- Enforces and verifies zero overlap between training docs and `evalv2` (different dataset splits, wiki rows `i%20!=0`,
  disjoint `CODE_TRAIN` vs `CODE_EVAL`, zero colliding doc names against `experiments/exp_33_long_drafter/results/v2/evalv2_log.json`).
- Blocks all 14 RULER/NIAH haystack fillers (`bigger_bird/eval/ruler/ruler_dataset.py`) and all 4 fact + question templates from
  `experiments/exp_21_kascade/eval_facts.py`.

## 2. Training & Evaluation Pipeline

- `dflash_loss.py`: Packed-SDPA differentiable DFlash forward (`create_dflash_attention_mask`), position-weighted
  block-diffusion CE loss $w_k = \exp(-(k-1)/\gamma)$ (default `gamma=auto`: the DFlash paper's 7/5/4 for
  block 16/10/8, so $\gamma = 5$ here; chunked `lm_head` to keep logit VRAM
  under 150 MB), explicit single-anchor reference loss for unit tests, and atomic z-lab safetensors checkpoint I/O.
- `train_dflash.py`: Fine-tuning CLI starting from `LLaMA3.1-8B-Instruct-DFlash-UltraChat`, with AdamW + cosine decay,
  val-tpv hook via exp 33's `dflash_accept` + `rounds_tpv`, atomic `last/` / `best/` / `final/` checkpoints, and
  `--resume` across Slurm restarts.
- `eval_dflash.py`: Offline evaluation on Neon's exact held-out `evalv2` test half (odd slots `{1, 3, 5}` =
  `{arxiv, wiki, pg19#2}` at 128K, 512K, 1M; full generations + first-256) using exp 33's `sim.py` and `cost.py`,
  compared side-by-side against fine-tuned EAGLE-3 (`fixed_k8_D6_T15` and `adapt_k8_tau0.20_D15_T15_dmin2`).

## 3. H100-Hours & Draft-Round Cost Estimate

| Stage | Est. H100-hours | Notes |
|---|---|---|
| Data replay (`part 0` + `part 1`, 2,471 convs, 5-layer taps) | **~1.1–1.3 h** | 0.65h prefill + 0.25–0.45h 16-row `wg` extend + I/O (vs ~5.0h fresh gen) |
| Fine-tune (4 epochs, ~1,177 steps, `anchors=128`, `accum=8`) | **~0.4–0.6 h** | ~100 PFLOP BF16 + 5 val evals + ckpt I/O (EAGLE-3 1-layer took 0.20h) |
| Offline eval (`eval_dflash.py`, 9 held-out docs) | **~0.05 h** | ~3 min on H100 (or ~5 min on `<pc-host>` RTX 3080, 0 H100-h) |
| **Total (replay + train + eval)** | **~1.6–2.0 h** | Resumable across 3h Fir jobs (`--resume`) |

**Expected DFlash draft-round cost on H100 (`B = 10`, 9 draft tokens in 1 parallel forward, `W = 1024`):**
- Measured BF16 (unfused torch CUDA graph, `bench_dflash.json`): **2.93 ms**.
- Projected unfused FP8: **~1.9–2.1 ms**.
- Projected fused FP8 (1.60 GB streamed: 84 MB `fc` + 965 MB 5 layers + 525 MB `lm_head` + 21 MB ring KV):
  **~1.4–1.7 ms** (`1.65 ms` default in `eval_dflash.py`, comparable to fused EAGLE-3 `k8_D6 = 1.32 ms` / `k4_D8 = 1.73 ms`).

## 4. Verification & Submission Commands

Run CPU unit tests locally or on `<pc-host>`:
```bash
python -m pytest -q tests/test_exp35_dflash_ft.py
```

Submit on Fir (when approved — DO NOT submit automatically):
```bash
cd $SCRATCH/utmist-bigger-bird
D0=$(sbatch --parsable --job-name=exp35-data0 --export=ALL,PART=0 experiments/exp_35_dflash_ft/scripts/exp35_data.sbatch)
D1=$(sbatch --parsable --job-name=exp35-data1 --export=ALL,PART=1 experiments/exp_35_dflash_ft/scripts/exp35_data.sbatch)
sbatch --dependency=afterok:${D0}:${D1} --job-name=exp35-train experiments/exp_35_dflash_ft/scripts/exp35_train.sbatch
```

## 5. Modal run (Dec 2026): replay, fine-tune, eval

The full pipeline ran on Modal (`modal_app.py`, one H100 per function) because Fir queue waits were long. Results and
logs: `experiments/exp_35_dflash_ft/results/`. Total metered spend: about $20.

### Bit-exact replay: what it needed

Replaying exp 33's recorded trajectories reproduces the target's argmax and taps bit-for-bit only if every one of these
matches the recording run (exp 33 on Fir: torch 2.13.0 + CUDA 13.2, triton 3.9.0, transformers 5.16.1):

1. **KV capacity.** The `--read-kernel cuda` split plan depends on capacity (`splits = ceil(cap/256)` below 25,344
   slots), and the merge order follows the split count. The capacity exp 33 used is *not* the one its budget formula
   gives today. A budget sweep on part 0 item 32 matched only at budgets ≤ 1458; the rebuilt budget is 1484.
   1,055 of 1,197 docs replayed exactly at the rebuilt budget **−32** (tried first). The other 142 used +0, some
   only because the first pass could not try −32.
   `replay_search` tries offsets in order (−32, 0, −64, 32, …), floored at `max(fed) + 1`. A floor of `rows + 64`
   skipped the −32 candidate for trajectories that ran into their budget. Every first-pass drop had −32 skipped this way.
2. **cuBLAS / cuDNN.** Prefill GEMMs (M > 1) pick an algorithm by cuBLAS version. The pip wheel (13.4.0.1) differs
   from Fir's 13.3.0.5, so the image symlinks the system 13.3.0.5 and pins cuDNN 9.21.1.3.
3. **Triton autotune.** The choice is timing-based, per process. For `bigger_bird.kernels.fp8_gemv._gemv` at (14336, 4096), the
   pick between BK 512 and BK 1024 decides whether chats (a 1-token BOS prefill) replay exactly; a process that picks
   the wrong one fails every chat at every budget. Replay pins the choices from a process that passed
   (`--pin-autotune`; the choices are in `replay/autotune_pinned_choices.json`).

Result: 2,454 of 2,471 trajectories kept (part 0: 1,400/1,410, part 1: 1,054/1,061), 2,133,116 rows. Every
tap-checked trajectory is bit-exact (22/22, max diff 0.0). The 17 dropped trajectories (11 docs: 6 chats, plus
pg19 2K/8K, govreport 16K, arxiv 8K, wiki 64K, at 92–99% argmax agreement) all came from the first pass, before the
floor fix. After the fix, none of the remaining 547 docs dropped. They were not re-run (0.7% of the data), so whether
the −32 candidate recovers them is untested. Drops are counted against `--max-drop`, and only trajectories at
≥ 99.9% agreement are written.

### Fine-tune

4 epochs, 1,172 steps (2,337 train / 117 val trajectories, accum 8, 128 anchors, γ = 5, lr 1e-4 cosine). Took 32 min.

| Epoch | 0 (zero-shot) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| val tpv | 2.157 | 2.537 | **2.583** | 2.579 | 2.570 |
| val loss | 3.370 | 2.816 | 2.797 | 2.833 | 2.871 |

Train loss kept falling (to ~1.9) while val flattened after epoch 2. `best/` (epoch 2, picked on val) is the
checkpoint scored below.

### Held-out eval (evalv2 test half, 9 docs; +1 ms/round overhead on every arm)

Full generations (`limit=all`). Projected ms/token: DFlash fused FP8 1.65 ms/round; EAGLE-3 fused, measured.

| L | DFlash zero-shot tpv / ms | DFlash ft tpv / ms | EAGLE-3 k8 D6 T15 tpv / ms | Default k4 D8 T12 + lookup3 tpv / ms | ft vs default |
|---|---|---|---|---|---|
| 128K | 2.35 / 4.63 | 2.90 / 3.75 | 3.62 / 2.94 | 3.53 / 3.14 | +17% slower |
| 512K | 3.78 / 5.13 | 4.29 / 4.53 | 4.69 / 4.15 | 4.98 / 4.00 | +13% slower |
| 1M | 3.08 / 10.27 | 3.78 / 8.35 | 4.49 / 7.08 | 4.48 / 7.19 | +16% slower |

First 256 tokens: fine-tuned DFlash is 13–23% slower than the default. Adding lookup to DFlash changes it by <2%.
Fine-tuning raised DFlash's tpv 15–25%, but it is still 0.4–0.7 tokens/round short of EAGLE-3. At 512K it would need
tpv ≈ 5.1 to beat the default by 5%. **The ≥ 5% bar for an e2e run is not met, so there is no e2e run.**
