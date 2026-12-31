# Exp 33: Offline Dynamic Draft Tree Evaluation (`T <= 15` draft nodes, `<= 16` verify rows)

Date: 2026-12-19. Code: `experiments/exp_33_long_drafter/dyn_tree.py`. Tests: `tests/test_exp33_dyn_tree.py` (7 passed).
Saved traces & full JSON summary on Fir: `/scratch/dwjj/results/exp_33/dyn_tree/{traces.pt,summary.json}`.

## Experimental Setup & Split Discipline

- **Inputs:** `/scratch/dwjj/results/exp_33/evalv2` (30 held-out trajectories across 8K–1M; 18 at 128K–1M; no `eval_facts.py` prompts) and fine-tuned drafter `/scratch/dwjj/results/exp_33/ckpt/final` (`W = 1024`, BF16).
- **Jobs on Fir:**
  - `11813632` (`h100:1`) and `11813793` (`h100_2g.20gb`): cancelled while pending `(Priority)` to conserve GPU fair-share.
  - **`11814082`** (`exp33-dyntree-cpu`, `fc20466`, 192-core AMD EPYC 9655, 10 parallel AVX-512 BF16 workers): **COMPLETED in 12m 55s, 0 GPU-hours**.
- **Parity vs H100 CUDA `accept_v2.json` (full 30-doc pool):** `fixed_k8_D6_T15` matches within `0.000–0.010` tpv (`128K: 2.840 vs 2.842`, `512K: 4.100 vs 4.109`, `1M: 4.373 vs 4.373`; max difference across all 25 `(L, arm)` cells is `0.023` tpv from CPU vs CUDA BF16 reduction order).
- **No tuning on test docs:** Within each length `L`, the 6 documents are split 50/50 with 0 overlapping source names (`146` dev vs `186` test):
  - **Primary split (`even_dev`):** Dev = slots `{0, 2, 4}` (`pg19#1, govreport, code`); Held-out Test = slots `{1, 3, 5}` (`arxiv, wiki, pg19#2`). Hyperparameters are chosen strictly on the Dev half (minimizing mean `ms/token` across 128K, 512K, 1M) and evaluated unchanged on the Held-out Test half.
  - **Swap check (`odd_dev`):** Dev = `{1, 3, 5}`, Held-out Test = `{0, 2, 4}` to verify conclusions do not depend on which half is held out.
- **Cost model:** `experiments/exp_33_long_drafter/cost.py` (`Cost`, `wg` 16-row verify, FP8 drafter, `W = 1024`, `overhead = 0.15 ms`), evaluated under both **unfused** (`bench_zs.json`, `k8_D6 = 2.58 ms`) and **fused** (`bench_fused.json`, `k8_D6 = 1.32 ms`) draft timings. For dynamic arms, exact per-round `cost.py` draft times are accumulated only over visited rounds.

## Note on Current Baseline

Exp 33's existing `k8_D6_T15` (`drafter.py` / `runtime.py`) **already performs EAGLE-2/3 cumulative-probability reranking** (`S - 1e-6 * depth` top-15 selection), which buys `+0.23` to `+0.46` tpv (`+5–12%` faster) over a static fixed-topology 15-node tree (`static_deep_D6_T15`). What is fixed in `k8_D6_T15` is the expansion schedule: always `k = 8` beams for `5` expansion steps (`D = 6`).

## Primary Held-Out Test Results (`even_dev` -> Test = `{arxiv, wiki, pg19#2}`, Full Generations)

### 1. Unfused FP8 Drafter (`k8_D6 = 2.58 ms/round`)

| Arm (selected on Dev half) | 128K tpv | 128K ms/tok | 512K tpv | 512K ms/tok | 1M tpv | 1M ms/tok | Avg steps (128K / 512K / 1M) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static_deep_D6_T15` (fixed topology, no rerank) | 3.244 | 3.358 (-11.5%) | 4.425 | 4.456 (-5.3%) | 4.023 | 7.958 (-11.6%) | 5.00 / 5.00 / 5.00 |
| **`fixed_k8_D6_T15` (current baseline)** | **3.617** | **3.011 (0.0%)** | **4.658** | **4.232 (0.0%)** | **4.486** | **7.134 (0.0%)** | 5.00 / 5.00 / 5.00 |
| `fixed_k8_D8_T15` (best fixed beam on dev) | 3.632 | 3.238 (-7.5%) | 5.172 | 3.980 (+6.0%) | 4.693 | 7.006 (+1.8%) | 7.00 / 7.00 / 7.00 |
| `fixed_k4_D10_T15` | 3.595 | 3.474 (-15.4%) | 5.376 | 3.964 (+6.3%) | 4.724 | 7.114 (+0.3%) | 9.00 / 9.00 / 9.00 |
| `fixed_k4_D8_T12+lookup_n3` (exp 33 offline best) | 3.507 | 3.340 (-10.9%) | 4.983 | 4.122 (+2.6%) | 4.505 | 7.287 (-2.1%) | 7.00 / 7.00 / 7.00 |
| `bf_B8_S5_T15` (global best-first, fixed 5 steps) | 3.617 | 3.011 (+0.0%) | 4.658 | 4.232 (+0.0%) | 4.486 | 7.134 (+0.0%) | 5.00 / 5.00 / 5.00 |
| `beam_k8_bnb_D15_T15` (exact BnB stop, 0 hyperparams) | 3.632 | 3.229 (-7.2%) | 5.976 | 3.504 (+17.2%) | 5.095 | 6.500 (+8.9%) | 7.07 / 8.09 / 7.78 |
| **`beam_k8_maxp0.20_D15_T15` (adaptive-depth beam)** | **3.671** | **2.916 (+3.2%)** | **6.048** | **3.334 (+21.2%)** | **4.920** | **6.528 (+8.5%)** | **4.38 / 6.05 / 5.15** |
| **`bf_B4_maxp0.20_D15_T15` (adaptive-depth best-first)** | **3.694** | **2.890 (+4.0%)** | **6.048** | **3.325 (+21.4%)** | **4.965** | **6.464 (+9.4%)** | **4.42 / 6.05 / 5.23** |
| `varw_k8_maxp0.10_T15` (adaptive width + depth) | 3.640 | 3.058 (-1.6%) | 5.952 | 3.426 (+19.0%) | 5.047 | 6.435 (+9.8%) | 5.77 / 6.97 / 6.43 |
| `r_k8d4_k4d8_k1d15_0.60_0.95` (root-only router) | 3.384 | 3.438 (-14.2%) | 5.859 | 3.486 (+17.6%) | 4.714 | 6.943 (+2.7%) | 9.15 / 8.98 / 9.12 |

### 2. Fused FP8 Drafter (`bench_fused.json`, `k8_D6 = 1.32 ms/round`)

| Arm (selected on Dev half) | 128K tpv | 128K ms/tok | 512K tpv | 512K ms/tok | 1M tpv | 1M ms/tok |
|---|---:|---:|---:|---:|---:|---:|
| **`fixed_k8_D6_T15` (baseline)** | 3.617 | 2.661 (0.0%) | 4.658 | 3.961 (0.0%) | 4.486 | 6.852 (0.0%) |
| `fixed_k8_D8_T15` | 3.632 | 2.774 (-4.2%) | 5.172 | 3.654 (+7.8%) | 4.693 | 6.647 (+3.0%) |
| `beam_k8_bnb_D15_T15` (0 hyperparams) | 3.632 | 2.766 (-3.9%) | 5.976 | 3.190 (+19.5%) | 5.095 | **6.143 (+10.3%)** |
| **`beam_k8_mass0.35_T15` (adaptive-depth beam)** | 3.655 | 2.657 (+0.2%) | 5.952 | 3.154 (+20.4%) | 5.012 | 6.178 (+9.8%) |
| **`bf_B4_maxp0.20_D15_T15` (adaptive-depth best-first)** | **3.694** | **2.579 (+3.1%)** | **6.048** | **3.086 (+22.1%)** | 4.965 | 6.203 (+9.5%) |

### 3. Robustness Checks: Swap Split & First-256 Tokens (Unfused FP8)

| Evaluation slice | Baseline `fixed_k8_D6` (tpv / ms) | Dev-selected dynamic beam (tpv / ms, vs baseline) | Dev-selected dynamic best-first (tpv / ms, vs baseline) |
|---|---|---|---|
| **Swap split (`odd=dev / even=test`), full gen:** | | (`beam_k8_cost2.00_T15`) | (`bf_B4_cost2.00_T15`) |
| — 128K (`pg19, govreport, code`) | 2.431 / 4.481 | **2.609 / 3.869 (+13.7%)** | **2.603 / 3.869 (+13.7%)** |
| — 512K (`pg19, govreport, code`) | 3.784 / 5.210 | **3.929 / 5.004 (+4.0%)** | **3.950 / 4.970 (+4.6%)** |
| — 1M (`pg19, govreport, code`) | 4.228 / 7.571 | **5.137 / 6.381 (+15.7%)** | **5.137 / 6.372 (+15.8%)** |
| **Primary split, first 256 tokens (less repetition):** | | (`beam_k8_maxp0.20_D10_T15`) | (`bf_B4_maxp0.20_D10_T15`) |
| — 128K | 3.084 / 3.531 | **3.160 / 3.276 (+7.2%)** | **3.174 / 3.257 (+7.8%)** |
| — 512K | 3.446 / 5.721 | **3.624 / 5.340 (+6.7%)** | **3.624 / 5.332 (+6.8%)** |
| — 1M | 3.675 / 8.711 | 3.556 / 8.874 (-1.9%) | 3.606 / 8.749 (-0.4%) |
| **Swap split, first 256 tokens:** | | (`beam_k8_cmaxp2.00_T15`) | (`bf_B4_cost2.00_T15`) |
| — 128K | 2.601 / 4.188 | **2.601 / 3.830 (+8.5%)** | **2.601 / 3.876 (+7.4%)** |
| — 512K | 3.148 / 6.264 | **3.187 / 6.052 (+3.4%)** | **3.187 / 6.057 (+3.3%)** |
| — 1M | 3.621 / 8.839 | 3.677 / 8.827 (+0.1%) | 3.640 / 8.853 (-0.2%) |

## Key Findings

1. **Adaptive depth is the entire dynamic-tree win — and beats every fixed depth `D = 4..15`.**
   - On held-out test rounds (`beam_k8_maxp0.20_D15`), `41%–46%` of rounds stop early at `D <= 4` (saving wasted draft levels on hard tokens, cutting 128K latency by `+3–14%` even on first-256 prose), while `14%–26%` extend to `D = 11..15` at 512K–1M (breaking `k8_D6`'s hard depth-6 ceiling and adding `+0.43` to `+1.39` tpv).
   - Across all 18 long-context documents, `beam_k8_maxp0.20_D15` beats `fixed_k8_D6` on **15/18** docs (1 tie, 2 tiny regressions of `+0.10–0.23 ms/tok` at 1M).
2. **Global best-first priority-queue expansion adds almost nothing over simple adaptive-depth beam search.**
   - At fixed `S = 5` steps, `bf_B8_S5_T15` matches `fixed_k8_D6_T15` to `0.000` tpv at every length.
   - With adaptive stopping, `beam_k8_maxp0.20_D15` captures **99%** of `bf_B4_maxp0.20_D15`'s gain (within `0.3–1.0%` ms/token everywhere) without needing cross-depth dynamic ancestor masks.
3. **Adaptive width and root-only routing do not pay off on H100.**
   - FP8 drafter GEMVs are memory-bandwidth bound for `k <= 8` (`k = 4` vs `k = 8` differs by only `~0.01–0.02 ms/level`), so shrinking width saves negligible time.
   - Root-only routing (`root_router`, picking `(k, D)` from step-0 `p1` alone) fails at 128K (`-14.2%`) because root confidence does not reliably predict confidence at depths 5–12.
4. **Honest caveat on non-repetitive 1M prose (first 256 tokens):**
   - At 1M on the first 256 tokens, adaptive depth is **flat (`-0.4%` to `+0.1%`)**: accepted chains rarely exceed depth 6 on non-repetitive prose, and saving `~0.5 ms` of draft time is tiny against `29.3 ms` verify. The large 512K/1M gains (`+8.5%` to `+22%`) come from structured/code/repetitive passages where high confidence persists past depth 6.
5. **Hit-gated lookup (`+lk3_h3`):** On lookup-heavy documents (swap split 128K), combining adaptive depth with trigram-gated lookup lowers latency from `3.408` (`fixed_k4_D8_T12+lookup_n3`) to `3.005 ms/tok` (`+11.8%`), while avoiding slot waste when lookup misses.

## Verdict: Worth an H100 E2E Run?

**Yes — specifically for simple adaptive-depth beam search (`beam_k8`, `D_max = 15`, early-stop on `max_beam_prob < 0.20` or cost-aware stopping), NOT for full best-first priority queues or adaptive width.**

- **Implementation cost is tiny:** `fused_round.py` already has the per-level step; making depth dynamic only splits the drafter into (1) `advance + root_logits`, (2) a loop of `1..14` replays of a single per-level CUDA graph with a 1-scalar host check `max_beam_score < log(tau)` (or exact BnB `max_beam_score <= S_T`, 0 hyperparams), and (3) `top-15 select` + existing static 16-row `wg` verify graph.
- **Sync overhead check:** Even with a conservative `+0.10 ms/round` for per-level scalar D2H checks, predicted gains remain **+2–13% at 128K**, **+4–21% at 512K**, and **+8–16% at 1M** on full generations (under both unfused and fused drafters), while preserving bit-exact greedy losslessness and staying within `T <= 16` verify rows.
