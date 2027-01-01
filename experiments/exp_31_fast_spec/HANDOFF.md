# Exp 31 (`FastSpecDecoder` + Extended `fast_read`) — Handoff

Date: 2026-12-18
Repo checkout: `<repo>` (branch `david-test`; no commits/pushes/branches made).

---

## 0000. Update 4 (Claude, 2026-12-19): exp 33 drafter integrated, fused round bookkeeping, lookup branch

### 0000A. Fused external-round bookkeeping (`ext_round.py`)

exp 33 measured ~1 ms per round of exp 31 bookkeeping (`tree_paths` and `accept_tree` are 15–16-step torch gather
loops, plus the commit and the lookup-table update: ~200 launches). It is now two single-CTA Triton kernels:
- `ext_prep`: drafter nodes + the lookup branch → node tokens, parents, depths, and the wg PATHS buffer.
- `ext_accept`: deepest correct path, then the whole commit (out / recent / token / counters / acc_log / rounds),
  table learning on the accepted rows, and the K / V move list for `kv_move_seq`.

Details:
- `_round_external` = `rt.tree` → `ext_prep` → tapped PATHS verify → `ext_accept` → `kv_move_seq` → `rt.advance`.
- `dec.ext_fused = False` runs the torch reference (`ext_round.prep_torch` / `accept_torch`).
- Tests:
  - `tests/test_exp31_ext_round.py` (any CUDA GPU): fused == torch on every output and side effect, 24 seeds ×
    5 tree shapes (with and without lookup); the lookup chain follows trigram → bigram → TR → 0. RTX 3080: 121/121.
  - `tests/test_exp31_ext_hook.py` (H100): ext rounds == plain, fused and torch, with and without the lookup
    branch; fused and torch leave identical tokens, acceptance, counters and tables; `extend()` advances the
    drafter.
- Measured with graph-timed parts (`time_ext_parts`): see 0000D.

### 0000B. Lookup branch and drafter plumbing

- `generate(ext=(k, D, T, n_lookup))`: T drafter nodes plus an n_lookup chain from the trigram → bigram → Token
  Recycling tables under the root (exp 33's "+lookup_n" arms, same chain as `sim.Lookup`). 1 + T + n ≤ 16.
- **`extend()` with a drafter attached** runs tapped chunks and advances the drafter on (fed id, next id) rows, so
  multi-turn chat keeps the drafter in sync. `warm_extend()` warms that path too.
- **A stop inside a round** rewinds the drafter's row count by the rows emitted past it.
- `snapshot_drafter()` + `rewind_to(..., reset_drafter=True)`: every benchmark arm starts the drafter from the
  same primed state. `detach_drafter()` is also new.
- **`drafter_glue.py`:** `load_drafter` (exp 33 ckpt → FP8 `DraftRuntime`, W = 1024) and `prefill_with_drafter`.
  The latter prefills all but the last 1024 prompt tokens, then `extend()`s those tapped, which primes the drafter
  on its full window. `default_ext(n_ctx)` gave `DEFAULT_EXT = (4, 8, 12, 3)`, exp 33's dev-selected tree+lookup
  arm, at every length (see Default drafting below). Since 2026-12-20 it is `default_arm(n_ctx)`: ext (4, 8, 15, 0)
  + lsfx (6, 5, 2, 3); the old arm is `LOOKUP_EXT`, `default_arm(n, lsfx=False)` (0000O).
- **`bench_honest`** runs drafter arms by default (`--drafter` defaults to `DRAFTER_CKPT`; `--drafter none` = self-draft
  only). They start from the same state as plain and self-draft, and add `ext_parts` per prompt.
- **`eval_facts --drafter CKPT --ext k,D,T,n`** runs the facts chat with drafter rounds.
- **`pred_stack.py`** gives predicted vs measured, and drafter vs self-draft per length.

**Default drafting (David, 2026-12-19):** exp 33's trained drafter is the default at EVERY length, 128K included
(`drafter_glue.default_ext(n) = DEFAULT_EXT` for all n; `tests/test_exp31_leaks.py::
test_drafter_is_the_default_at_every_length`). Self-drafting (`generate(**fast_spec.DEFAULT_ARM)`, no drafter
attached) stays available as an opt-out, and is no longer the default anywhere. This holds until a better method
beats the drafter. The 128K select-half pick no longer chooses the default. Every full-stack bench still reports
drafter vs self-draft at each length, so a length where the drafter loses is visible.
The `match=False` blocker (job 11729251) is fixed (see 0000D); the default holds once stackS / stackM confirm
match=True on H100.

### 0000C. 1M facts gate, splitk + wg2 FAST: PASSED (see "Combined facts gate" in 000D)

### 0000D. Full-stack honest bench (jobs 11729250 128K + 512K, 11729251 1M)

Both FAILED, so there are no numbers yet:
- **Bug in the torch-reference path:** `prep_torch` copied a host tensor to the GPU, which CUDA graph capture
  rejects. Five H100 tests failed (11729250), and `time_ext_parts` crashed (11729251). Fixed with `arange` / `where`.
- **Losslessness failure at 1M** (11729251): `ext_k4_D8_T12_l3` was `match=False` at 256 and 1024 tokens;
  self-draft on the same target matched.

**Root cause (diag job 11812408, 128K pg190):** the fused bookkeeping kernel, not the target.
- With wg / wg2 exact / wg2 FAST and exp31 / splitk linears, **every torch-bookkeeping drafter arm matched**, and
  **every fused one diverged**. It diverged at token 1–2 even on a 1-node tree, where it accepted 0 every round.
- `_ext_accept_kernel` set `recent` to `(recent0 ++ emit)[a .. a+2]` instead of the last three, `[a+1 .. a+3]`.
  The pending token became the second-to-last emitted token.
- The 3080 test missed it because its fake decoder used `ar3 = arange(3)`, while the real decoder's `ar3` is
  `[1, 2, 3]`. The torch reference and the kernel agreed on the fake's wrong layout.
- Fixed in `ext_round.py`. `tests/test_exp31_ext_round.py` now uses the real `ar3` and checks an independent oracle:
  `out[s0:s0+n] == emit`, and recent / token are the last 3 of `recent0 ++ emit`. 3080: 121/121 with the fix,
  120/121 fail with the old line.
- Also: the drafter's measured tpv on pg190 at 128K with torch bookkeeping (2.6–2.7) matches exp 33's offline sim
  for that document (2.53). Self-draft gets 9.8 tpv there, so the drafter loses on this document.
- New H100 test `tests/test_exp31_paths_long.py`: PATHS tree verify at 128K / 1M / split- and tile-straddling L0,
  with drafter-shaped trees of up to 15 leaves and the production call (no harvest, no LSE). Each row must equal
  the committed-chain plain step, for wg and wg2. On CPU, `tree_paths` == both kernels' `paths_from_parents` on
  3001 random trees.
- Review fixes (parent, 2026-12-19), all in the rerun:
  1. **Fused drafter runtime:** `drafter_glue.load_drafter` now returns exp 33's `FusedDraftRuntime` (same
     interface and state; k4 D8 ~3.4 → ~1.7 ms per draft). `fused=False` gives the reference runtime. On Fir,
     bbdev2 takes the exp 33 files from `/scratch/dwjj/exp33_snap` (fused_round.py exists only there and on the
     Mac). New test `test_fused_drafter_trees_feed_ext_round` (3080): its trees feed the fused bookkeeping
     (PATHS == `paths_from_parents`), and `_rt_state` save / restore replays the same tree. exp 33's own
     `test_tree_agrees_with_reference[True]` fails on the 3080 (28/80 same node sets); that is draft side only and
     exp 33's file.
  2. **Self-draft bias:** `prefill_with_drafter` prefilled `ids[:, :-1024]`, so the evicted view was scored by
     queries 1024 tokens before the question, and the paired self-draft arm used that view.
     `extend(..., reindex_evict=True)` now captures the pre-RoPE q rows of the last ev_obs appended rows and reruns
     `index_evict` over the full prompt.
     - Prompt-block overlap with a full-prompt prefill's view: 0.88–0.94 (3080, random tiny model), against
       0.09–0.28 for the stale view.
     - Not bit-equal: the tail's K / q come from the decode path. That is draft side only.
     - `index_evict_s` now includes both indexings.
  3. **Stop inside an ext round:** `generate` only did `rt.n -= drop`, which left `rt.last` (the next tree's root
     state) at a dropped row. Each round now keeps its drafter rows (`_ext_last`), and `_rewind_drafter` undoes the
     round and re-advances the kept rows. Tests: `test_rewind_drafter_redoes_the_last_round_cpu`, and
     `test_stop_inside_a_round_leaves_the_drafter_at_the_cut_cuda` (H100; checks `last` is the cut row's).
  4. **Prefill-cache key:** the source hash is now transitive over bigger_bird.* imports from
     turbo_kv / attention / fp8. It adds bigger_bird.kernels.bigger_bird_flash(_ref) and bigger_bird.kernels.turbo_decode.
- Rerun: stackS 11832136 / stackM 11832137.

> **SUPERSEDED: do not quote these numbers (3.00 / 5.27 / 8.05 etc.).** They ran with the old split priming: the
> last 1024 prompt tokens were encoded by the decode kernels, a target that scored 17 / 89 / 0 on the gate (0000D2).
> They also predate the capacity fix (0000F), so their kernel split plan depended on max_new and gamma. The
> re-baseline on the correct target is in 0000G. Files moved to `experiments/exp_31_fast_spec/results/stack/v1_split_prime/`.

**Results (superseded): stackS 11832136 (128K + 512K) and stackM 11832137 (1M).** Setup: full stack (exp 33 fused drafter +
wg2 FAST + splitk), 8 held-out prompts per length, every arm match=True. H100 tests: 220/220 on the exact build,
16/16 on the FAST build (ext hook, PATHS at 1M, prefill cache, stop inside a round). Files:
`experiments/exp_31_fast_spec/results/stack/`.

ms/token (mean over 8 prompts), 256 / 1024 tokens; drafter = default k4 D8 T12 + lookup 3:

| length | plain | self-draft | drafter | drafter vs stock | drafter vs best plain | drafter vs self-draft | drafter slower on |
|---|---|---|---|---|---|---|---|
| 128K | 7.20 | 5.09 / 4.96 | **3.07 / 3.00** | 3.81x / 3.90x (11.7) | 2.30x / 2.35x (7.05) | 1.66x / 1.65x | pg190 |
| 512K | 14.07 | 7.72 / 7.27 | **5.62 / 5.27** | 4.23x / 4.51x (23.8) | 2.14x / 2.28x (12.03) | 1.37x / 1.38x | none |
| 1M | 23.44 | 10.43 / 9.03 | **8.95 / 8.05** | 4.53x / 5.05x (40.6) | 2.10x / 2.34x (18.84) | 1.17x / 1.12x | code4, niahdoc0, niahdoc1 |

- **Drafter as default:** it wins at every length on the mean. Per prompt it loses at 128K on pg190 (self-draft
  tpv ~9.8 on a verbatim continuation) and at 1M on code4 and the two NIAH documents.
- **Pure tree k8 D6 T15 (1024 tokens):** 3.14 / 5.46 / 8.06, against the default's 3.00 / 5.27 / 8.05. The
  default stays.
- **Predicted vs measured** (pred_stack: exp 33 offline tpv × graph-timed fused round, on the 6 documents in the
  sim), default arm:

  | length | 256 tokens | 1024 tokens | tpv sim vs measured (256) |
  |---|---|---|---|
  | 128K | +8.6% | +0.6% | −10.9% (a finding: the sim under-predicts) |
  | 512K | +2.2% | −2.3% | |
  | 1M | −4.9% | −6.7% | |

  Per-prompt gaps reach 11–29%, because the recorded trajectories differ from this run's.
- **Round parts (graph-timed, ms), k4 D8 T12 + l3:**

  | length | round (fused) | round (torch) | verify | drafter tree | advance | bookkeeping (fused) | bookkeeping (torch) |
  |---|---|---|---|---|---|---|---|
  | 128K | 10.35 | 10.98 | 8.34 | 1.55 | 0.29 | 0.014 | 0.66 |
  | 1M | 30.04 | 30.34 | 28.35 | 1.58 | 0.30 | 0.014 | 0.68 |

  The verify is ~93% of a 1M round. The fused drafter's tree is 1.55 ms (exp 33 measured ~3.4 unfused).
- **Prefill cache at scale:**
  - Reload of a 1M prompt: 9.2–9.5 s, against 72–87 s to compute it (~9x). The one-time save is 22–49 s.
  - The reloaded runs match the computed ones in first token, plain length, and every drafter arm's per-round
    acceptance log.
  - Open: the self-draft arms (still match=True) accept differently after round 5–6 in the reloaded process.
    Within one process they are deterministic (fixed_256 and fixed_1024 agree at every length). On the 3080,
    computed / miss / hit processes agree. Suspect: `index_evict`'s float32 GEMM + top-k block choice at 1M varying
    across processes. Bench rows now carry `state_sha` (ev_blocks / ws_blocks / KV fingerprints) to settle it on
    the next paired run. Draft side only.

### 0000D2. Full-stack 1M facts gate: PASSED with `prime_drafter` (failed on the old priming)

Config for both runs: exp 33 drafter k4 D8 T12 + lookup 3, wg2 FAST, splitk.

| run | jobs | needle | facts | long |
|---|---|---|---|---|
| old split priming | 11837099 GA (41 min) / 11838676 GB (35 min) | 17/25 (6/10 + 11/15) | 89/100 (35/40 + 54/60) | 0/10 |
| **`prime_drafter`** | **11846252 GA / 11846254 GB** | **19/25** | **90/100** | **3/10** |
| combo gate (splitk + wg2 FAST, self-draft g12 d4 s3) | 11720735 / 11720736 | 19/25 | 90/100 | 3/10 |
| pass bar | | ≥ 19 | ≥ 90 | ≥ 3 |

Files are in `experiments/exp_31_fast_spec/results/gate_stack/`: `v1_split_prime/` (failed run) and `v2_prime/` (passing run,
facts JSONs + logs). The H100 ext-hook tests at the start of each gate job: 8 passed (both jobs).

**Old run: why it failed.** `drafter_glue.prefill_with_drafter` prefilled `ids[:, :-1024]` and appended the last
1024 prompt tokens (the question) with `extend()`, so the decode kernels encoded them instead of the prefill
attention. Spec decoding stayed lossless against that state's own plain decode, but that state is not the gated
target (the gate's plain path prefills the whole prompt). Its answers differed from the combo gate's at many items;
long items 5, 11 and 14 flipped from right to wrong.

**Fix (`fast_spec.prime_drafter`; `prefill_with_drafter` uses it):**
1. Prefill the WHOLE prompt, as the plain path does.
2. Rewind length / position by `tail` and rerun the tail as tapped `extend()` chunks; their taps advance the
   drafter's ring. The last row pairs with the prefill's first token (`extend(..., last_next=)`).
3. Restore the target bit for bit: the tail's K / V slots, every `_state()` buffer (counters, tables, ws / ev views,
   outputs), `_lookup0`, `_ev_q` and `ev_index_s`.

Only the drafter's context comes from decode-path hidden states, which is draft side. `dec.prime_tail_agrees`
(bench rows: `prime_tail_agrees`) records whether the decode path re-derived `first`.

**Passing run vs the combo gate, output by output:**
- All 25 facts / needle outputs are identical.
- 9 of 10 long outputs are identical. Long idx 14 differs (151 vs 172 tokens; both correct). Two lossless decoders
  of the same target should not differ. Ruled out: `tile_mode` (v8 vs auto; both wg kernels ignore it) and the wg2
  kernel version (bbdev2's `wg_read_v2.py` dates from 00:25, before the combo gate at 01:08).
- Diag job 11860059 (PART=D) runs idx 14 four ways: plain from the gate's cached prefill, plain from a fresh prefill
  (prefill determinism across processes), the drafter, and the combo gate's self-draft config.

**Decode speed inside the gate** (ms/token at tokens/verify):

| | facts chat | long answers |
|---|---|---|
| drafter (this gate) | 6.83 at 4.37 (GA), 6.86 at 4.31 (GB) | 9.07 at 3.23 |
| self-draft (combo gate) | 5.81 at 9.34 (A), 6.03 at 9.18 (B) | 9.49 at 4.90 |

- On the short facts answers the self-draft is ~15% faster: its lookup chain copies the planted values from the
  prompt (9.3 tokens/verify).
- The drafter is ~4% faster on the long answers.

**Prefill cache in the gate:** all 35 prompts missed (new full-prompt keys); compute 65–85 s, async save ~16 s,
overlapped with decoding. They are now cached for set "facts".

**Tests:** in `tests/test_exp31_ext_hook.py`.
- `test_prime_drafter_leaves_the_target_untouched_cpu` (torch backend, fake taps):
  - KV, state, tables and the pending token are restored exactly.
  - The drafter's rows are `tail[1:] + [first]`.
  - Plain decode afterwards equals a fresh prefill's.
  - Mac CPU passes, and fails if the KV restore or `last_next` is removed.
- `..._cuda` (H100, in the gate jobs): the same with real wg taps, plus drafter rounds after priming equal plain.

**The 0000D bench numbers used the old split priming** (a different target state), so they are superseded by the
rerun below.

### 0000D3. Review item 5, step 1: suffix-match lookup vs the trigram chain (offline, standalone)

`suffix_lookup_sim.py` scores both on the 24 held-out bench_honest dumps (128K / 512K / 1M, 109–1024 generated
tokens each; Mac CPU, 2.4 min). It finds the context's longest earlier-seen suffix and proposes the n tokens after
its most recent occurrence; with fewer than g matching tokens it proposes nothing (the drafter alone).
Output: `experiments/exp_31_fast_spec/results/stack/suffix_lookup_step1.json`.

Pooled standalone tokens/verify (lookup only, no drafter):

| arm | n=3 | n=8 | n=16 | fires | accepted when it fires (n=16) | fires but 0 accepted |
|---|---|---|---|---|---|---|
| trigram chain (today's branch, l=3) | 1.69 | 1.88 | 1.96 | always | | |
| suffix g ≥ 2 | 1.76 | 1.99 | 2.09 | 77% | 8.1 | 30% |
| suffix g ≥ 4 | 1.56 | 1.73 | 1.80 | 52% | 11.5 | 11% |
| suffix g ≥ 8 | 1.44 | 1.57 | 1.62 | 41% | 13.7 | 2.8% |

- The suffix structure alone is no better than the chain at equal length. Its value is the gate: with a ≥ 8-token
  match it is right 97% of the time and averages 13.7 of 16 tokens.
- The gain sits in a few docs whose continuations repeat the context (512K / 1M code4 and wiki3, 512K govreport2 and
  pg195): the chain at n=16 reaches 4.6–9.2 tokens/verify there, against 2.8–3.5 at today's n=3. Elsewhere matches are
  rare (fires < 10%).
- So the candidate is a hit-gated LONG branch: with a ≥ g match, give most of the 16 verify rows to the copied span;
  otherwise keep the drafter tree + 3-token chain.
- Step 2 (GPU, not run): the combined per-root score max(drafter A, lookup A) using exp 33's `drafter_accept` on the
  same held-out trajectories. That decides whether it beats the current arm.

### 0000F. Capacity fix: the target's kernel plan depended on max_new and gamma (review A1)

**Bug.**
- `from_prefill` allocated `cap = n + max_new + round_slack_max(gmax)`: 48 slots of slack for plain and drafter
  decoders, 66 for self-draft g12.
- The wg / wg2 reads plan their splits from the allocated capacity (`plan(kc.shape[1])`:
  `split_len = ceil(ceil(cap / splits) / 128) * 128`, 66 splits on an H100). Each split keeps its own running max
  and partial sums, so another `split_len` is another floating-point reduction order.
- So the target's own plain output depended on max_new and the draft config, not only on the prompt.

**What it caused.** Long gate idx 14 (n = 979,504, max_new 400):
- cap 979,952 (plain / drafter) → split_len 14,848; cap 979,970 (self-draft g12) → 14,976. The boundary is
  979,968 = 66 × 14,848.
- Diag 11860059 (before the fix): plain from the cached prefill, plain from a fresh prefill and the drafter all
  give 151 tokens; the combo self-draft config gives 172. Both are correct.
- So the 1M prefill is deterministic across processes, and the difference is the capacity.
- It is the only one of the 35 gate prompts whose two capacities straddle a boundary, and the only differing
  output.
- `match=True` could not see it: it compares a decoder with its own plain decode, at the same capacity.

**Fix (`FastSpecDecoder.capacity_for`).**
- `cap = n + 8192 * ceil((max_new + round_slack_max(16)) / 8192)`, the slack sized for any gamma ≤ 16 (the verify
  caps gamma at 15).
- So one plan per prompt length for every max_new + slack ≤ 8192: every bench and gate run.
- `gen_capacity` keeps the tight budget for the evicted view's generated-token blocks, so the self-draft view does
  not grow by 256 blocks.
- Cost: ≤ 8K extra KV slots (~0.25 GB at 32 KB / token).

**What changes, exactly.**
- The kernels and the `plan` function are untouched, so bit-identity with `wg_read` holds as before: same capacity
  → same plan → same bits.
- What changes is the capacity each decoder allocates, so every prompt's split plan moves from
  `n + max_new + 48..66` to `n + 8192`: another reduction order for every target, of the same kind the plan
  already varied by prompt length.
- Gate runs before the fix certified the old plans. The re-gate on the new plans: 0000G.

**Tests:**
- `test_kernel_split_plan_is_independent_of_max_new_and_gamma_cpu`: plan at 979,504 / 128K / 512K / 1M for
  max_new 0–8000; it also asserts the old capacities split idx 14 differently.
- `test_plain_output_and_capacity_independent_of_max_new_and_gammas_cpu`.

**H100 check (job 11866241, PART=D2):** idx 14 under plain, the drafter and the combo self-draft config must now
give the same text.

**Prefill cache.** The cached content never depended on `from_prefill` (capacity, decoder setup), so the key now
hashes only `_prefill_forward` and the prefill modules.
- Entries saved before that change migrate on first use: `_load` tries the legacy key, rebuilt from the
  `from_prefill` source they were saved with (`prefill_cache_legacy_from_prefill.txt`), and renames the entry.
- This saves recomputing ~60 1M-class prefills (~1.3 GPU-hours).
- Test: `test_legacy_entries_migrate_to_the_new_key_cpu`.

**Also fixed (review A8):** `rewind_to` now clears the evicted view's harvested tail (`_ev_dyn_update`), as it
does `ws_blocks`. Before, a later self-draft arm's first round read blocks harvested by the previous arm (≤ 512K,
draft side). Test: `test_rewind_clears_the_evicted_views_harvested_tail_cpu`.

### 0000O. Default = drafter + gated suffix lookup; best-plain baseline; review fixes (2026-12-20)

**Default changed (David, 2026-12-20, after the lsfx facts gate 0000N: Rorqual jobs 29864960 / 29864961 / 29865969 /
29865971).** The default drafting is now the exp 33 drafter with the hit-gated suffix round: ext (4, 8, 15, 0) +
lsfx (6, 5, 2, 3). The drafter-only arm (k4 D8 T12 + lookup 3, the default before) is the opt-out.
- `drafter_glue`: `DEFAULT_EXT = (4, 8, 15, 0)`, `DEFAULT_LSFX = (6, 5, 2, 3)`, `LOOKUP_EXT = (4, 8, 12, 3)`;
  `default_arm(n_ctx, lsfx=True)` gives generate()'s keywords (replaces `default_ext`). The decoder needs
  `suffix_lookup=True`.
- `bench_honest`: `--lsfx` defaults to 6,5,2,3 and its arm `ext_k4_D8_T15_lsfx6_5_2_3` is the default; `--no-lsfx`
  drops it. `--ext-arms` (4,8,12,3 and 8,6,15,0) still run next to it.
- `eval_facts --drafter`: lsfx 6,5,2,3 unless `--no-lsfx` (or another `--lsfx`).
- `exp31_stack.sbatch`: the facts parts (R1-R4, GA / GB) run the default; `LSFX=off` gives `--no-lsfx`. SMOKE, D and
  D2 compare against the drafter-only Fir reference, so they pass `--no-lsfx`.
- `pred_stack` / `rebaseline` report the default arm (`DEFAULT_ARM_NAME`, `DRAFTERS["default"]`) and the
  drafter-only arm side by side.
- Tests updated: `test_drafter_is_the_default_at_every_length` (leaks), `test_exp31_eval_facts_lsfx.py` (parser
  defaults, `--no-lsfx`, no lsfx without a drafter).

**Baseline correction (review #2).** The "plain" column of 0000G / 0000M is the spec decoder with drafting off
(gamma 0, wg2 read, the lossless reference of every arm). It is not the fastest plain decoder: wg2 is built to verify
16 rows at once. Fir's gamma 0 step (7.34 / 14.15 / 23.87, v3) and Rorqual's (7.44 / 14.29 / 24.04, v4r) agree within
~1%, so Rorqual is not slower. The best plain decoder is exp 25's tile-aligned CUDA read at T = 1 (`read_kernel
"cuda"`, tile v8; exp 32 `dense_direct` and exp 34 "ours" use it), with split-K linears and a CUDA graph. Fir measured it
at 7.05 / 12.03 / 18.84 on other prompts.
- New `bench_honest --best-plain` times it on the same prefilled state (switches the read kernel, recaptures the
  plain graph, restores); `--plain-only` skips every other arm.
- Rorqual, same 14 prompts per length, 1024 tokens (jobs 29867636 `PART=BPA` 128K + 512K, 29867637 `PART=BPB` 1M; ms/token, mean / token-weighted):

| length | best plain (cuda/v8) | drafting off (gamma 0, wg2), same job | drafter only (v4r) | default (v4r) | default x best plain | drafter only x best plain |
|---|---|---|---|---|---|---|
| 128K | 6.76 / 6.75 | 7.46 | 2.89 | 2.69 | **2.51x** (token-weighted 2.72x) | 2.34x |
| 512K | 11.85 / 11.84 | 14.24 | 5.10 | 4.74 | **2.50x** (2.72x) | 2.32x |
| 1M | 18.67 / 18.66 | 23.83 | 8.64 | 8.43 | **2.22x** (2.64x) | 2.16x |

- Per prompt the best plain step is flat: 6.74-6.78 / 11.75-11.97 / 18.49-18.86 ms.
- Its greedy text differs from the wg2 plain step on 41 of 42 prompts (another reduction order). Both are exact
  greedy decodes of the 4-bit-cache model; the spec arms are lossless against the wg2 step they verify with.
- The default and drafter-only columns are the v4r jobs (same prompts, same cluster, other jobs); the drafting-off
  step agrees across the two runs within 0.4% (7.44 / 14.29 / 24.04 in v4r).

- Speedups below are against best plain; "x drafting off" keeps the old ratio under its correct name.
- Files: `experiments/exp_31_fast_spec/results/stack/v5_bestplain_rorqual/`.

**Review fixes (code).**
- **#11 suffix index on an early stop.** A stop inside a round (EOS or max_tokens) rewound the target and the drafter
  but left the dropped rows' windows in the suffix tables. That was draft-side only: the query checks the candidate
  window against ctx below P, so a stale entry can only miss. But it shadowed an older valid occurrence in its
  bucket. Now `SuffixIndex.truncate(n)` rebuilds the tables from ctx[:n] after the cut (outside the timed region).
  Test (CPU): `test_truncate_is_a_fresh_index_of_the_kept_slots_cpu`. Test (H100):
  `test_gated_suffix_multi_turn_after_a_stop_inside_a_round_cuda` (EOS inside a gated round, extend() a turn,
  generate again: both turns equal plain, tables equal a fresh index after the cut and after the extend).
- **#11 ext with block > 1.** `generate(ext=...)` now refuses `block` other than 1: a stop before a block's last
  round could not be rewound on the drafter (`_rewind_drafter` raised). No caller used block > 1 with ext.
- **#11 test for the gamma bug.** `test_ext_rounds_without_lsfx_under_the_fast_host_check_cuda` runs ext rounds
  without lsfx (k4 D8 T12 + lookup 3, and T15) under FAST_HOST_CHECK and the old reads, with stops on max_tokens and
  inside a round: same tokens, round log, drafter row count and state. It would have caught the f2a5ea4 gamma bug.
- **#4 BK pinned.** `fused_rows._fused_lin_kernel` autotuned BK over (128, 256), which sets the K reduction order;
  the BF16 LM head's two BK options timed within 0.6% on Rorqual. BK is now fixed: 256 for `_fused_lin_kernel` and
  128 for `_fused_gate_up_silu_kernel`. Those are the values autotune chose for every production shape in Rorqual's
  cache, so certified outputs do not move: gate item 14 (drafter only) is still byte-identical to Fir D2 (job
  29867637). BN / warps / stages stay tuned (they tile N only). Test: `test_reduction_tile_is_pinned_cuda`, plus a
  BK == 256 check in the two-process test.
- **#7 ratio of means.** `rebaseline.py` reported drafter vs self-draft as the mean of per-prompt ratios. It now
  reports mean(self) / mean(drafter), for both the default and the drafter-only arm, and prints "x best plain" on Fir.
  `rebaseline_v3.json` and `rebaseline_v4r.json` / `.txt` were regenerated; the 0000M table above is corrected. 1M,
  drafter only vs self-draft: in-template 1.23x / 1.24x, OOD 1.02x / 1.04x, NIAH 0.98x (256 / 1024 tokens).
- **#9 logs.** Cleaned logs of the v4r jobs (S, MA, MB, SO, MO, FD) are in `experiments/exp_31_fast_spec/results/stack/
  v4_rorqual/`; Fir job 11890016 (wg2 main-tile addressing A/B) is in `experiments/exp_31_fast_spec/results/wgv2_mainaddr/`.
- **H100 tests (BPA 29867636):** determinism (with the BK pin), suffix_lookup, ext_hook, eval_facts_lsfx and leaks:
  119 passed, 1 failed. The failure was the new multi-turn test's own EOS search: the tiny random model's greedy
  output repeats one token, so no token makes its first appearance past index 0 (jobs 29868835 / 29869170 /
  29869383 narrowed this down). The test now tries the first token too; a stop there is still inside the first
  round, which it asserts. Rerun 29869526: suffix_lookup 18 passed (exact build), multi-turn + stop-inside 2 passed
  (FAST build). Host check: 2 passed.

**lsfx selection caveat (review #6).** The gate was picked on 3 of the 14 prompts per length (in-template pg190,
govreport2, code4). On the other 11, at 1024 tokens, ratio of means against drafter only: −5.3% / −7.7% / −2.4% at
128K / 512K / 1M, and −42% to +1.8% per prompt. Over all 14: −7.0% / −7.1% / −2.5%.

### 0000N. 1M facts gate with the hit-gated suffix round ON (Rorqual): PASSED, same text as lsfx off

**What ran.**
- `eval_facts --lsfx 6,5,2,3` (opt-in at the time; the default since 2026-12-20, 0000O) with
  `--ext 4,8,12,3`. That gives the bench's lsfx arm, ext=(4, 8, 15, 0) + lsfx `6_5_2`: the suffix copy rows (5 or 3)
  replace the 3-token lookup branch, and the drafter's top-(15 - copy) tree fills the rest.
- Same 25 prompts (`--start 5`), same R1-R4 split, same build as 0000M's Rorqual gate.
- No prefill cache: on Rorqual it would reload more slowly than it computes (bigger_bird/runtime/clusters/README.md), and the
  1 TB /project cannot hold one.
- Jobs: R1 29864960, R2 29864961, R3 29865969, R4 29865971, all on `def-guerzhoy`, 11-21 min each.
- Tests: `tests/test_exp31_eval_facts_lsfx.py`, 3 passed on Rorqual. They cover `drafter_arm` (default unchanged,
  lsfx opt-in) and FastSpecChat handing lsfx to `generate`.

**Score, counted from the 4 result JSONs:** needle **19/25**, facts **91/100**, long **3/10**. That passes, and it is
the same score as lsfx off.

**Against the lsfx-off Rorqual gate (0000M, R1-R4):**
- All 25 needle answers and all 100 fact answers are byte-identical.
- All 10 long answers have the same token count, the same correctness and the same last 200 characters.
- eval_facts kept only the last 200 characters of a long answer, so full-text identity of the long answers is not
  proven by these files. It now also records `ids_sha256` of the whole answer, for future diffs. The same caveat
  applies to the Fir-vs-Rorqual long-answer comparison in 0000M.
- No divergence was found.

**Timing (Rorqual; same prompts, tokens and cluster):**

| | lsfx off | lsfx on | change |
|---|---|---|---|
| facts answers (1602 tokens) | 6.66 ms/token, tpv 4.25-4.40 | 6.21 ms/token, tpv 4.51-4.68 | −6.8% |
| long answers (1411 tokens) | 8.91 ms/token | 8.67 ms/token | −2.7% |

- The facts-dev sim predicted 0.81x; measured is 0.93x. The answers are short, and the first rounds of each are
  drafter-only until the suffix index has a hit.
- Files: `experiments/exp_31_fast_spec/results/gate_stack/v5_lsfx_rorqual/` (4 JSONs, cleaned logs).
- The default was not changed by this run (`--lsfx` was opt-in then). On this evidence David made it the default on
  2026-12-20 (0000O): eval_facts, bench_honest and drafter_glue now default to it, with `--no-lsfx` to turn it off.

### 0000M. 1M facts gate on the capacity-fix build: PASSED (Fir 11893587 + 11893606); work moves to Rorqual

**Gate (Fir, both halves started 22:43 after about 4 h in the queue).** The build is bbdev2: the capacity fix (0000F),
`prime_drafter`, last-write-wins tables (0000H), the autotune pin (0000I) and wg2 main-tile addressing. It does not
include the host-check, lsfx or facts-dev code. Drafter k4 D8 T12 + lookup 3.

| half | needle | facts | long | time |
|---|---|---|---|---|
| GA3 11893587 (idx 5-14 + 10 long) | 6/10 | 35/40 | 3/10 | 12.5 min (prefill cache reloads, ~11 s per item) |
| GB3 11893606 (idx 15-29) | 13/15 | 56/60 | n/a | 11 min |
| **total** | **19/25** (bar 19) | **91/100** (bar 90) | **3/10** (bar 3) | |

- Tests in both halves: ext_hook prime / stop_inside / external_tree 8 passed, ext_round 127 passed.
- Diff against the pre-fix gate (v2_prime, 11846252 / 11846254):
  - Scores are the same, except one more fact correct (idx 21, 4/4 against 3/4).
  - Long idx 11 and 12 swap (correct before / now), so long stays 3/10.
  - Long idx 5, 6, 10 and 14 keep their score with different text.
  - All of this is the capacity fix moving every split plan (0000F). Long idx 14 gives 172 tokens, the same as the
    D2 check, where plain, the drafter and self-draft agree.
- Files: `experiments/exp_31_fast_spec/results/gate_stack/v3_capfix/` (both JSONs, cleaned logs).

**Bug found by the first Rorqual smoke run, now fixed.**
- What it was: in `generate`, the `gamma = ext total + lookup` assignment had moved into the `lsfx` branch (0000L
  edit), which is in commit f2a5ea4. A plain drafter call (`ext` without `lsfx`) then ran with gamma 0.
- The new host check caught it at once: window 2 tokens, so a round emitting more raised "a block emitted more tokens
  than its window".
- Before the host check, the same bug would have sized `slack` for 1 token per round, which risks a capacity
  overrun near the end of the KV allocation.
- None of the CPU or 3080 tests run ext rounds (they need the Hopper verify). The H100 ext tests in the smoke job
  cover it.
- Fix: the assignment is back under `if ext is not None:`, and the lsfx branch only validates.

**Clusters.** Timings from here on are per cluster and are never mixed with Fir numbers. Setup and differences are in
`bigger_bird/runtime/clusters/README.md`. In short, Rorqual /scratch reads compressible files at 25-50 MB/s, so the model,
venv, drafter checkpoint and repo live on /project behind symlinks, and the gate runs with no prefill cache
(`PFC=off`, parts R1-R4).

**Rorqual smoke run (job 29826855, 13 min, current build with the fix): PASSED.**
- Gate item 14 with the drafter, prefilled fresh: the needle answer, all 4 fact answers and the 172-token long
  answer are byte-identical to Fir's D2 run (job 11888599).
- This holds across clusters even though Rorqual picked its own autotune configs: Fir has no saved autotune entries
  to copy, because the pin had not run in a job there yet.
- Tests: ext_hook + ext_round + suffix_lookup + determinism, 228 passed. FAST_HOST_CHECK block 1 / 3, 2 passed.
- Item 14 timing on Rorqual (not comparable with Fir): facts 6.42 ms/token, long 9.04 ms/token, prefill 86 s.

**Rorqual 1M facts gate on the current build: PASSED, byte-identical to Fir.**

| part | job | items | needle | facts | long | time |
|---|---|---|---|---|---|---|
| R1 | 29828045 | idx 5-9 + long | 3/5 | 17/20 | 1/5 | 15.6 min |
| R2 | 29828046 | idx 10-14 + long | 3/5 | 18/20 | 2/5 | 14.3 min |
| R3 | 29828964 | idx 15-22 | 7/8 | 29/32 | n/a | 11.4 min |
| R4 | 29828979 | idx 23-29 | 6/7 | 27/28 | n/a | 11.6 min |
| **total** | | | **19/25** | **91/100** | **3/10** | |

- Every needle answer, every fact answer and every long answer (text and token count) equals the Fir GA3 / GB3
  output, for all 25 items and all 10 long items.
- So these all leave the drafter path's arithmetic unchanged: the move to Rorqual, the build change (bbdev2 → current:
  FAST_HOST_CHECK, the lsfx code with its flag off, the gamma fix above), and fresh prefill instead of the reloaded
  cache. Rorqual also ran without Fir's autotune choices.
- Prefill without the cache: 68-86 s per 1M item. Rorqual decode ms/token (facts 6.5-6.8, long 8.7-9.1) are not
  compared with Fir here.
- Files: `experiments/exp_31_fast_spec/results/gate_stack/v4_rorqual/` (4 part JSONs, the smoke JSON, cleaned logs).

**Rorqual re-baseline (v4r), first attempt discarded.**
- Jobs 29830060 (S), 29830065 (M), 29831497 (SO) and 29831664 (MO) ran on a degraded prompt set:
  - Rorqual had no copy of the exp 33 source documents (`EXP33_DATA`, Fir `/scratch/<user>/data/exp33`).
  - exp 33's `eval_plan_v2` silently skipped every source but code, so the bench cached 1 of 6 documents per length
    (code0, plus the 2 NIAH documents).
- Those results are set aside on Rorqual (`results/exp_31/degraded_promptset/`) and not used.
- What still counts from S 29830060: its H100 tests (paths_long + prefill_cache + fast_spec, 37 passed; the FAST-build
  rerun, 16 passed).
- Fix:
  - Fir's built prompt files were copied to Rorqual and Nibi, md5-identical to the v3 prompt sets.
  - So were the eval-split source documents (548 MB, md5-identical), which facts_dev builds from. The first FD job,
    29834281, stopped on the new check before this copy, as intended.
  - `bench_honest.check_six_docs` now refuses to cache a set with fewer than 6 documents per length, in both
    bench_honest and facts_dev. Test: `test_short_prompt_sets_are_refused_cpu`.
- Rerun on the full set, chained 2 at a time with no prefill cache (`PFC=off`):
  - S 29832047: 128K + 512K, bench only, `NO_TESTS=1`.
  - MA 29832048 and MB: 1M, split by labels.
  - Then MO, SO and FD.

**Rorqual re-baseline v4r (all timings Rorqual H100; not comparable with the Fir v3 table in 0000G).**
- Jobs: S 29832047 (128K + 512K), MA 29832048 + MB 29832586 (1M), SO 29833545, MO 29833461.
- Same 14 prompts per length as v3: 6 in-template, 6 OOD, 2 NIAH. Every arm on every prompt `match=True`, no errors.
- Build: current, with FAST_HOST_CHECK on, main-tile addressing and the 0000H tables. No prefill cache.
- Files: `experiments/exp_31_fast_spec/results/stack/v4_rorqual/` (`rebaseline_v4r.json` / `.txt`).

ms/token, per-prompt mean / pooled:
- self = self-draft g12 d4 s3 (default view).
- drafter = k4 D8 T12 + lookup 3 (the default until 2026-12-20; now the `--no-lsfx` arm, 0000O).
- lsfx = k4 D8 T15 + hit-gated suffix `lsfx_6_5_2` (0000L; the default since 2026-12-20, 0000O).
- "x plain" = this run's own plain step on Rorqual (FAST + splitk build, gamma 0: the spec decoder with drafting
  off): 7.44 / 14.29 / 24.04 ms. It is not the fastest plain decoder; the best-plain baseline on the same prompts and
  cluster is in 0000O. Fir's stock and best-plain constants are not used here.
- Ratios between arms are ratios of means (corrected 2026-12-20, review #7; this table first printed means of
  per-prompt ratios, which gave 1.07x / 1.11x for 1M OOD).

| length | group (n) | tokens | self | drafter | lsfx | drafter vs self | lsfx vs drafter |
|---|---|---|---|---|---|---|---|
| 128K | in-template (6) | 256 / 1024 | 5.35 / 5.01 | 3.18 / 2.95 | 2.96 / 2.73 | 1.68x / 1.70x | −6.9% / −7.5% |
| 128K | OOD (6) | 256 / 1024 | 5.35 / 4.94 | 3.30 / 2.99 | 3.01 / 2.73 | 1.62x / 1.65x | −8.8% / −8.5% |
| 128K | NIAH (2) | 256 / 1024 | 4.91 / 4.91 | 2.45 / 2.45 | 2.43 / 2.43 | 2.01x / 2.01x | −0.6% / −0.6% |
| 512K | in-template (6) | 256 / 1024 | 7.93 / 6.36 | 6.03 / 4.93 | 5.46 / 4.34 | 1.32x / 1.29x | −9.5% / −12.0% |
| 512K | OOD (6) | 256 / 1024 | 8.28 / 7.21 | 6.20 / 5.39 | 5.99 / 5.17 | 1.34x / 1.34x | −3.4% / −4.1% |
| 512K | NIAH (2) | 256 / 1024 | 7.42 / 7.42 | 4.71 / 4.74 | 4.58 / 4.65 | 1.58x / 1.57x | −2.8% / −1.8% |
| 1M | in-template (6) | 256 / 1024 | 10.36 / 9.78 | 8.40 / 7.91 | 8.12 / 7.65 | 1.23x / 1.24x | −3.3% / −3.3% |
| 1M | **OOD (6)** | 256 / 1024 | 10.12 / 9.57 | 9.92 / 9.17 | 9.74 / 8.99 | **1.02x / 1.04x** | −1.8% / −1.9% |
| 1M | **NIAH (2)** | 256 / 1024 | 9.03 / 9.04 | 9.26 / 9.26 | 8.98 / 9.09 | **0.98x / 0.98x** | −3.0% / −1.8% |

All 14 prompts, 1024 tokens (mean; "plain" = gamma 0, drafting off):

| length | plain (gamma 0) | self | drafter | lsfx | drafter x plain | lsfx x plain | drafter vs self |
|---|---|---|---|---|---|---|---|
| 128K | 7.44 | 4.96 | 2.89 | 2.69 | 2.57x | 2.77x | 1.72x |
| 512K | 14.29 | 6.88 | 5.10 | 4.74 | 2.80x | 3.01x | 1.35x |
| 1M | 24.04 | 9.58 | 8.64 | 8.43 | 2.78x | 2.85x | 1.11x |

- **The Fir picture holds on Rorqual:** the drafter's margin over self-draft shrinks to 1.02–1.04x at 1M on OOD and
  to 0.98x on NIAH (1.23–1.24x in-template).
- **lsfx (H100 confirmation of 0000J / 0000L):**
  - Lossless on every prompt, and faster than the default drafter by more than 1% in 16 of 18 (length, group,
    tokens) cells, and faster in all 18. The other two are 128K NIAH, at −0.6%. Per prompt it is slower on a few
    (up to +2.2%), e.g. ood_govreport2 at 128K.
  - The sim picked it on the dev half of the in-template documents (pg190, govreport2, code4); arxiv1, wiki3 and
    pg195 are its test half. On the test half alone:
    - 128K: −1.4% / −1.7%. The dev half's −12% is mostly pg190, at −29%.
    - 512K: −14% / −19%.
    - 1M: −4.3% / −4.7%.
  - OOD and NIAH, never seen by the sim: −0.6% to −8.8%.
  - The sim predicted −2.4 / −1.3 / −6.3% on test. On the H100, 512K gains much more than predicted and 1M less.
  - The default since 2026-12-20 (0000O), after the facts-dev refit (FD, below) and the facts gate with lsfx on
    (0000N) both passed.
- **FAST_HOST_CHECK A/B (`--host-check-ab`, 1024 tokens, mean over 8 in-template + NIAH prompts per length; new
  host check against the old blocking reads, negative = new is faster):**

  | arm | 128K | 512K | 1M |
  |---|---|---|---|
  | plain | −0.27% | −0.10% | −0.08% |
  | self-draft | −0.06% | −0.09% | −0.02% |
  | drafter | −0.17% | −0.20% | −0.13% |
  | pure tree k8 D6 T15 | −0.17% | −0.12% | +0.30% |

  It gives the same tokens (`match=True`). The gain is within noise on the H100 and far below the ~0.2 ms/round seen
  on the 3080, so most of the host check was already hidden behind the GPU. It stays on: it costs nothing and does
  one wait per block.
- **Facts-style dev refit (FD, job 29835163, Rorqual, 20 min).**
  - Data: facts_dev.py on the 3 dev documents at 1M (pg19, govreport, code), with dev-only fact templates; 12 answers,
    168 tokens. Then exp 33 drafter traces and `lookup_gate_sim --facts --online-bits 22`.
  - Result: base drafter tpv 3.17, against 3.91 for `lsfx_6_5_2` (and for sfx_2 / sfx_3 / lsfx_4_*, all tied). The
    sim's e2e model predicts 0.81x the ms/token.
  - So the facts-style answers, which copy from the context, confirm the dev pick with no change. Pure T15 is worse
    (tpv 2.75).
  - Caveats: the sample is small, and the sim's ms come from the Fir round model (relative numbers only).
  - Files: `experiments/exp_31_fast_spec/results/stack/v4_rorqual/lookup_gate_facts_v4r.json`. Trajectories (82 MB) stay on
    Rorqual (`results/exp_31/facts_dev_v4r/`).
- **lsfx in the facts gate:** done, see 0000N. It passed, with the same answers as lsfx off. It became the default
  on 2026-12-20 (0000O).

### 0000G. Re-baseline on the correct target

**Target:** `prime_drafter` + canonical capacity (0000F) + the rewind fix (A8). The NIAH group is the same 2 NIAH
documents as before.

**Groups:**
- **in-template:** exp 33 eval_plan_v2 questions on held-out documents.
- **OOD:** `bench_honest.OOD_TASKS`, six question templates outside the drafter's training pools, on the SAME
  documents (checked token by token; `tests/test_exp31_bench_prompts.py` checks the templates).
- **NIAH:** the 2 NIAH documents.

**Jobs (v3, old wg2 addressing, all `match=True`):** stackS5 11888599 (128K + 512K, in-template + NIAH), stackM3
11866243 (1M), OOD 11872124 (all three lengths). Every prefill reloaded from the cache or was saved for reuse.
Files: `experiments/exp_31_fast_spec/results/stack/v3/` (`rebaseline_v3.json`: every arm, group, length).

ms/token as **per-prompt mean / pooled** (token-weighted); tpv pooled; drafter = k4 D8 T12 + lookup 3,
self-draft = default view g12 d4 s3:

| length | group (n) | tokens | self-draft | drafter | drafter tpv | drafter vs self (mean / pooled) | drafter loses on |
|---|---|---|---|---|---|---|---|
| 128K | in-template (6) | 256 | 5.07 / 4.96 | 3.14 / 3.15 | 3.26 | 1.66x / 1.58x | pg190 |
| 128K | in-template (6) | 1024 | 4.78 / 4.26 | 2.87 / 2.81 | 3.65 | 1.71x / 1.52x | pg190 |
| 128K | OOD (6) | 256 | 5.27 / 5.21 | 3.17 / 3.13 | 3.28 | 1.67x / 1.67x | code4 |
| 128K | OOD (6) | 1024 | 4.82 / 4.18 | 2.90 / 2.66 | 3.86 | 1.67x / 1.57x | code4 |
| 128K | NIAH (2) | 256 / 1024 | 4.76 / 4.79 | 2.42 / 2.43 | 4.18 | 1.97x / 1.97x | none |
| 512K | in-template (6) | 256 | 8.46 / 8.47 | 6.02 / 6.03 | 3.17 | 1.45x / 1.41x | pg195 |
| 512K | in-template (6) | 1024 | 6.28 / 5.82 | 4.96 / 4.93 | 3.87 | 1.32x / 1.18x | pg195 |
| 512K | OOD (6) | 256 | 8.17 / 8.06 | 6.33 / 6.23 | 3.06 | 1.46x / 1.29x | wiki3 |
| 512K | OOD (6) | 1024 | 7.08 / 6.25 | 5.49 / 4.79 | 3.98 | 1.44x / 1.31x | wiki3 |
| 512K | NIAH (2) | 256 / 1024 | 7.22 / 7.21 | 4.72 / 4.86 | 3.91 | 1.53x / 1.49x | none |
| 1M | in-template (6) | 256 | 10.43 / 10.38 | 8.83 / 8.73 | 3.60 | 1.20x / 1.19x | wiki3, code4 |
| 1M | in-template (6) | 1024 | 9.87 / 8.13 | 8.29 / 7.00 | 4.49 | 1.20x / 1.16x | wiki3, code4 |
| 1M | **OOD (6)** | 256 | 10.12 / 9.98 | 10.29 / 9.85 | 3.18 | **1.03x / 1.01x** | govreport2, wiki3, code4, pg195 |
| 1M | **OOD (6)** | 1024 | 9.59 / 8.45 | 9.52 / 7.81 | 4.00 | **1.07x / 1.08x** | govreport2, wiki3 |
| 1M | NIAH (2) | 256 / 1024 | 9.15 / 9.16 | 9.55 / 9.63 | 3.24 | **0.96x / 0.95x** | both |

All 14 prompts per length:

| length | plain | self-draft 256 / 1024 (mean) | drafter 256 / 1024 (mean) | drafter pooled 256 / 1024 | drafter vs stock (mean, 256 / 1024) | vs best plain (mean) | drafter vs self (mean) |
|---|---|---|---|---|---|---|---|
| 128K | 7.35 | 5.11 / 4.80 | 3.05 / 2.82 | 3.07 / 2.72 | 3.84x / 4.15x (11.7) | 2.31x / 2.50x (7.05) | 1.71x / 1.73x |
| 512K | 14.15 | 8.16 / 6.76 | 5.97 / 5.17 | 5.99 / 4.87 | 3.99x / 4.60x (23.8) | 2.02x / 2.33x (12.03) | 1.47x / 1.40x |
| 1M | 23.87 | 10.11 / 9.65 | 9.56 / 9.01 | 9.31 / 7.58 | 4.25x / 4.51x (40.6) | 1.97x / 2.09x (18.84) | 1.09x / 1.11x |

**What the OOD split shows (review A5):**
- At 128K and 512K the drafter's margin holds out of template (1.67x / 1.45x OOD against 1.66–1.71x / 1.32–1.45x
  in-template).
- At **1M it nearly vanishes**: 1.03–1.07x by mean on OOD questions (it loses on 4 of 6 at 256 tokens), and 0.95x
  on the NIAH documents. The 1M in-template margin (1.20x) is partly the training templates.
- Together with the gate's facts chat (self-draft 5.8–6.0 against the drafter's 6.8 ms/token), the drafter is not a
  clear win at 1M. The default stays the drafter at every length as instructed, but this is the length where a
  better method would replace it: self-draft is within noise or ahead at 1M on everything but in-template prompts.

**Caveats on these v3 numbers.**
- They predate the lookup-table determinism fix (0000H), so self-draft and drafter acceptance carried a small
  process-to-process noise. Outputs are unaffected.
- They predate the kernel agent's main-tile addressing (bit-identical; −1.39 ms / round at 1M, −0.49 at 512K). A
  timing rerun on the final build (cache hits, cheap) follows the gate.
- "x stock" divides by constants measured on other prompts (11.7 / 23.8 / 40.6).
- "best plain" is the exact-build plain decode (7.05 / 12.03 / 18.84). The plain column here is the FAST + splitk
  build's own plain step.

### 0000H. Lookup tables: deterministic last-write-wins

**Found from the flaky reload test.** `test_reloaded_prefill_evict_view_bit_identical_cuda` failed once in each of
stackS4 11871723 and stackS5 11888599 (H100); it passed in S3 and 6 / 6 on the 3080. With the per-item
diagnostic, the differing `_state()` item is 15: `tr_next`.

**Cause.**
- `index_prompt` filled the trigram / bigram / Token Recycling tables with `index_copy_`.
- The round updates (`_learn`, the tree round, and the fused ext-accept kernel's vector store) wrote them the same
  way.
- With duplicate keys, the winning write is unspecified on CUDA, and prompts repeat tokens and n-grams constantly.
  So two prefills of one prompt could build different tables.
- Draft side only, outputs unaffected. But self-draft / lookup acceptance varied across processes: this is the
  likely cause of the open "self-draft acceptance diverges after round 5–6 in the reloaded process" (0000D).
- The fused ext-accept kernel also disagreed with the torch reference on duplicate keys; the old test avoided this
  by sampling distinct tokens.

**Fix: last write wins, deterministically** (the rule exp 33's `sim.Lookup` and `sim_accept` assume):
- `index_prompt`: `FastSpecDecoder._lww_copy` (stable sort; the last occurrence of each key is written).
- Round updates: `_last_only` (graph-safe pairwise check; earlier duplicates go to the never-read dump slot).
- The Triton kernel masks the same rows.

**Tests:**
- `test_lookup_tables_keep_the_last_write_for_repeated_keys_cpu`.
- `test_duplicate_table_keys_keep_the_last_write` (fused kernel and torch reference against an independent
  oracle). 3080: 224 passed; with the old kernel store the duplicate test fails 4 / 4.

### 0000I. Autotune choices identical across processes (`autotune_pin.py`)

**Risk** (flagged by the exp 33 / 35 agent): Triton autotuning picks a tile config by timing in each process.
Configs that change the reduction order can make the target's arithmetic, and so its greedy text, differ between
jobs. This is the same class of problem as the capacity-dependent split (0000F).

**Audit of the target's decode path** (the stack: wg2 + splitk):

| kernel | autotuned? | changes the target's arithmetic? |
|---|---|---|
| exp 32 split-K FP8 linears | no: fixed per-shape table (`plan`) | — |
| wg / wg2 attention reads | no: CUDA extension, `plan(capacity)` (fixed by 0000F) | — |
| `rms_rows`, `fused_rope_split`, `fused_quant_write` | no | — |
| **`fused_rows._fused_lin_kernel`** | **yes**: BN 32 / 64 × BK 128 / 256 × warps × stages | **yes**: BK is the reduction tile |

- **`fused_rows._fused_lin_kernel` is the target's LM head even in the split-K stack:** `install_fp8` converts only
  the decoder layers, so `lm_head` stays BF16 and `_lin(..., s=None)` goes to it. With `linears="exp31"` it and
  `_fused_gate_up_silu_kernel` are every linear.
- **Other autotuned kernels** (exp 25 `causal_kernel`, `turbo_decode`, `verify_kernel`, `fp8_rows`,
  `bigger_bird/kernels/fp8_gemv`, `w4_rows`) run on other read-kernel configs, the stock / plain baselines, or the draft side.
- **Prefill:** FP8Linear multi-row is an elementwise dequant (autotuned, arithmetic-neutral) + cuBLAS; attention is
  `bigger_bird_flash`, not autotuned.
- **Control on the 3080:** three fresh processes without pinning picked different `_fused_lin_kernel` configs
  (num_stages 3 vs 4). BK matched in that run, so the logits agreed, but nothing guaranteed it.

**Fix: `autotune_pin.enable()`.**
- Called at `fast_spec` import and at the start of `eval_facts`; `BB_AUTOTUNE_PIN=0` disables it.
- It turns on Triton's own autotune disk cache for every autotuner, keyed by kernel source, GPU backend, tuning key
  and configs, in the Triton cache dir.
- It runs tune-or-load under an exclusive file lock. So the first process's timings decide, and every later process
  (including one starting at the same moment) loads the same choice.
- Kernels whose configs carry pre_hooks cannot be cached; it warns about them. None are on the target path.

**Test:** `tests/test_exp31_determinism.py`.
- Two fresh processes with an empty shared Triton cache decode the same prompt.
- It checks bit-identical plain tokens, bit-identical LM-head logits, the same LM-head autotune choice, and that the
  choice was cached on disk.
- 3080: passed. The H100 run is in the next S job.

**Caveat:** jobs before this (all gates and benches until 2026-12-19 evening) autotuned per process. Their target
could differ between jobs in the LM head's BK. Within one decoder (`match=True`) nothing changes.

### 0000J. Hit-gated lookup branch (follow-up A, offline; `lookup_gate_sim.py`)

**Question.** Today's drafter round always gives 3 of its 16 verify rows to the trigram / bigram / Token Recycling
chain (k4 D8 T12 + lookup 3). Can a per-round gate decide when those rows should go to the lookup?
- **Cost.** On a miss, the 3 rows go to the drafter tree instead (k4 D8 T15). Both choices fill the same 16 rows, so
  the verify (flat in T up to 16) and the drafter cost are unchanged. A gate changes only tokens per verify.
- **The parent's +1 ms/round term** is in the model, but it moves every arm equally.

**Data.**
- **Traces:** exp 33's per-root drafter traces (`/scratch/dwjj/results/exp_33/dyn_tree/traces.pt`). For every root
  they hold beam_k4's accepted length at T = 10 / 11 / 12 / 15, the chain's accepted length and hit level, and the
  tree's expected acceptance.
- **Trajectories:** the eval v2 trajectories behind those traces (`.../exp_33/evalv2/`), used for the suffix-match
  features.
- **Not the bench dumps:** the 24 bench dumps follow other greedy trajectories after a few tokens, so they cannot be
  joined with the traces.
- **Split:** exp 33's. Per length, the even document slots (pg19 #1, govreport, code) are dev and the odd slots
  (arxiv, wiki, pg19 #2) are test. The gate is chosen on dev and reported unchanged on test.
- **No eval_facts prompts are used.**
- **Check:** the simulator reproduces dyn_tree's own numbers for base and T15 (test 1M: 4.505 / 4.642 tpv).

**Gate inputs** (all known before the verify):
- the chain's hit level;
- the context's longest earlier-seen suffix (a suffix-match lookup);
- the tree's expected acceptance;
- an EMA of the chain's first-token hits over visited rounds.

The suffix copy repeats periodically past the context's end, so it never reads the future (review A9).

**Result (Mac CPU, 2.5 min).** Tokens per verify and ms/token. The ms/token uses the measured end-to-end v3 drafter
round (10.22 / 19.05 / 31.29 ms); the round from parts + 1 ms (11.36 / 19.62 / 31.95) gives the same ratios.

| arm | half | 128K tpv / ms | 512K tpv / ms | 1M tpv / ms |
|---|---|---|---|---|
| today: T12 + chain 3 always | dev | 3.44 / 2.97 | 3.82 / 4.98 | 4.71 / 6.65 |
| | **test** | 3.51 / 2.91 | 4.98 / 3.82 | 4.50 / 6.95 |
| never lookup (T15) | dev | 2.58 / 3.96 | 3.87 / 4.93 | 4.67 / 6.71 |
| | test | 3.60 / 2.84 | 5.12 / 3.72 | 4.64 / 6.74 |
| **gate picked on dev, `lsfx_6_5_2`** | dev | 4.25 / 2.40 | 4.05 / 4.71 | 5.04 / 6.21 |
| | **test** | 3.60 / **2.84** | 5.05 / **3.77** | 4.81 / **6.51** |
| `sfx_2` (runner-up on dev) | test | 3.58 / 2.85 | 5.07 / 3.76 | 4.74 / 6.61 |

What `lsfx_6_5_2` does:
- Suffix match of 6 or more tokens: copy 5 tokens, and the tree gets T10.
- Match of 2 to 5: copy 3 tokens, and the tree gets T12.
- No match: the tree gets all 15 rows.

- **Prediction on test:** −2.4% / −1.3% / −6.3% ms/token at 128K / 512K / 1M.
- **Long answers keep their gain.** Never-lookup loses 15% at 128K dev (2.58 vs 3.44 tpv: the repetitive dev pg19 and
  code documents), and the gate keeps and extends the lookup's gain there.
- **Hit level, tree confidence and EMA gates are worth ≤ 2%.** Most of the gain comes from swapping the trigram chain
  for a suffix copy, plus giving the rows back to the tree on a miss.
- **Small sample:** 3 documents per half and length. Dev and test disagree on the never-lookup arm.

**Not answered: facts-chat at 1M** (drafter 6.83 vs self-draft 5.8–6.0 ms/token in the gate).
- No facts-style dev trajectory with drafter traces exists, and the gate test set may not be used.
- A facts answer repeats its planted context sentence, which is the suffix copy's best case. The size of the gain is
  unmeasured.
- **Proposal (H100, after the gate is scored, ~10 min):** collect dev facts trajectories with dyn_tree's collector.
  Use haystack indices outside the test range (eval_facts uses `--start 5 --n 25`) and dev-only fact templates, then
  score the same gate on them.

**Built since then: the online suffix match (0000L).** The parent approved `lsfx_6_5_2`.

Files:
- `experiments/exp_31_fast_spec/lookup_gate_sim.py`;
- `experiments/exp_31_fast_spec/results/stack/lookup_gate_sim.json` (every arm, dev / test / all, both round models).

### 0000L. Hit-gated suffix round, online (`suffix_lookup.py`; flag, off by default until H100-confirmed)

**Use.** Build the decoder with `FastSpecDecoder(..., suffix_lookup=True)` (passed through `from_prefill`), then call
`generate(..., ext=(4, 8, 15, 0), lsfx=(6, 5, 2, 3))`. In the bench it is `bench_honest --lsfx 6,5,2,3`: arm
`ext_k4_D8_T15_lsfx6_5_2_3_{256,1024}`, wrapped so that a failure records an error instead of stopping the bench.

**Index (`SuffixIndex`).** All integer and deterministic.
- `ctx` (int32 per cache slot) holds the context tokens.
- Per order (32 / 16 / 12 / 8 / 6 / 5 / 4 / 3 / 2) there is a 2^22-bucket table from the hash of the k tokens ending
  at e to the largest such e.
- Hash: sum of (tok + 7) * 1000003^j mod (2^31 − 1). No int64 overflow, so torch and Triton give the same values.
- Memory: 151 MB of tables + 4 bytes per slot.
- Maintenance:
  - Built at `from_prefill` by scatter-amax, so the most recent end wins whatever the launch order.
  - Extended by every `extend()` turn and by each committed round. The round commit is a Triton kernel after
    `ext_accept` that inserts in increasing slot order.
  - Rebuilt from the post-prompt / post-turn context by `rewind_to(reset_lookup=True)`.
  - Part of `_state()`, so graph warmup / capture restores it.

**Round (`_round_external(..., gate)`).**
1. The fused drafter runtime builds its k4 D8 tree once. Its `select()` re-ranks the same candidates for the top-15,
   top-12 and top-10 subtrees (two extra single-kernel selections).
2. `_lsfx_prep_kernel` queries the index at the root:
   - It takes the highest order whose stored end is earlier than the root and whose k tokens equal the context's
     suffix (a hash collision is a miss, never a wrong copy).
   - Gate: order ≥ 6 gives a 5-token copy + top-10 tree; order ≥ 2 gives a 3-token copy + top-12; otherwise the
     top-15.
   - It writes the 16-row tree. The copy reads slots e + 1 .. root and repeats them with period root − e, so it never
     reads the future.
3. ext_round's own prep kernel builds depths and PATHS.

Draft side only: output == plain greedy for any index state.

**Checks.**
- **CPU (Mac):** `tests/test_exp31_suffix_lookup.py` checks, against a brute-force oracle:
  - the query at every root of random sequences with planted and self-overlapping repeats, committed online in
    random chunks;
  - boundary cases: context shorter than the order, a match ending right before the root (period-1 copy), a match at
    the very start, no match;
  - that the copy equals lookup_gate_sim's `periodic_copy`;
  - that `reset()` equals a fresh build, and online commits equal one bulk build.
- **3080:** the prep kernel equals the reference (order, e, copy length and the whole 16-row tree, all three gate
  modes seen), and the commit kernel equals the reference (context and tables, keys repeated within one commit).
  13 passed. A mutation that lets the copy read past the root fails 3 / 3.
- **H100 only** (wg PATHS verify), in the next S job:
  - gated rounds emit the plain tokens, eager and graph, with both copy modes firing;
  - an EOS or max_tokens stop inside a gated round gives the plain prefix, and a following generate continues the
    plain sequence.
- **Sim with the exact online index** (`lookup_gate_sim --online-bits 22`, hashed tables, collision misses):
  identical to the ideal sim on test (2.84 / 3.77 / 6.51 ms/token). On dev: 128K 2.408 vs 2.403, 1M 6.191 vs 6.210.
  The gate pick is unchanged. File: `experiments/exp_31_fast_spec/results/stack/lookup_gate_sim_online22.json`.

**Facts-style dev set (`facts_dev.py`, sbatch PART=FD, H100 ~10 min).**
- Data: eval_facts-style single-question chats on exp 33's eval v2 dev-half 1M documents (pg19 #1, govreport,
  code). Four facts are planted with dev-only templates (pallet / desk / padlock / case; fruits / cities / metals /
  instruments) at depths 0.2 / 0.4 / 0.6 / 0.85.
- `tests/test_exp31_facts_dev.py` checks that no object word, frame noun, sentence or depth is shared with
  eval_facts.
- Pipeline: trajectories from exp 33's `run_doc` (taps), then `dyn_tree collect`, then `lookup_gate_sim --facts`.
  The sim scores every arm and reports the dev pick against the best arm on these chats (refit), before any e2e.

### 0000K. Per-round host overhead (follow-up B)

**The "~1 ms/round" figure is stale** (review A10).
- v3 bench, end-to-end drafter round minus graph-timed round, mean over 8 prompts: −0.05 / +0.27 / +0.45 ms at
  128K / 512K / 1M. Per prompt it ranges from −0.6 to +0.95 ms at 1M and is negative on most 128K prompts.
- So it is mostly GPU-time spread between the timed round and the real rounds, not a fixed host cost.
- Fused bookkeeping is 0.014 ms.

**Measured on the 3080.**
- Setup: synthetic 8B-shaped Llama with 16 layers, FP8 linears, 32K context.
- Isolation: `generate(block=1)` (one host check per round) against `block=4` (4 rounds per check), same output.
- Plain step: 17.34 vs 17.12 ms/round, so the host check costs ~0.2 ms per round (1.3%).
- Hierarchical self-draft round: 59.84 vs 59.50 ms (0.6%).
- The drafter round's wg PATHS verify is Hopper-only, so it is not runnable on the 3080. It shares the same host
  loop.

**Where the host time went (torch profiler, 6 plain rounds).**
- 29 `cudaStreamSynchronize` from 22 `.item()` calls, so 3–4 blocking device reads per round: `int(self.length)`
  for the capacity check, `int(self.step_i)`, and a `.tolist()` of every token emitted so far (growing each round).
- `cudaGraphLaunch` is ~0.5 ms of host time per plain-graph launch.
- There are no other host-side kernels or Python of note inside the loop: the round itself is one CUDA graph, with
  bookkeeping fused.

**Fix (`FastSpecDecoder.generate`, bit-identical).**
- After each block: three async copies (step_i, length, the block's new output slots) into a pinned buffer behind
  the block, then one event wait.
- New tokens are appended. The capacity check uses the length read back.
- `FastSpecDecoder.FAST_HOST_CHECK = False` restores the old reads.

| 3080, ms/round (3 reps, warm) | old reads, block 1 | new, block 1 | new, block 4 (floor) |
|---|---|---|---|
| plain | 17.32 / 17.36 | 17.15 / 17.36 / 17.36 | 17.03 / 17.03 / 17.28 |
| hierarchical self-draft | 59.96 / 59.83 / 59.86 | 59.70 / 59.59 / 59.57 | 59.50 / 59.49 / 59.51 |

- So the fix saves ~0.25 ms per self-draft round and ~0.05 ms per plain step. It closes most of the gap to the
  4-rounds-per-check floor.
- **Projected H100 gain: ≤ 0.1–0.3 ms per round, about 1% at 128K and < 1% at 1M.** The H100 launches and syncs
  faster than WSL.
- The remaining gap would need launching round r + 1 before reading round r. With an EOS set, that means rolling back
  lookup-table learning and the drafter for an overrun round, a state change not worth ~0.1 ms.

**Bit-identity.**
- `test_fast_host_check_matches_the_blocking_reads_cuda[block 1, 3]` compares the old and new host checks for plain,
  chain and hierarchical rounds, stopping on max_tokens or on an EOS inside a round. Tokens, round logs and the full
  `_state()` must be identical.
- The profile script also checks that the output is the same.
- 3080: 100 passed (exp 31 fast_spec / leaks / prefill_cache / ext_hook / determinism). The only failure is the known
  `[cuda]` read-kernel build, which needs ninja.
- Mac CPU: 92 passed.

**H100 confirmation, bundled into the post-gate S / M timing rerun.** `bench_honest --host-check-ab` re-runs plain,
self-draft and each drafter arm at 1024 tokens with the old reads. The arms are `*_oldhost` and
`plain_1024_newhost`, each with match=True against plain.

### 0000E. Prefill cache (`prefill_cache.py`)

The 1M prefill (~90 s per prompt) was recomputed in every job: ~11 GPU-hours. Now
`FastSpecDecoder.from_prefill(..., prefill_cache=PrefillCache(set, attn_tag=...))` reloads it.

**What it stores:** the raw outputs of the prefill forward, under `/scratch/dwjj/cache/exp31_prefill/{set}/{key}/`
(meta.pt + one file per layer, written to a temp dir and renamed):
- the 4-bit KV codes and norms of the prompt rows (~32 KB / token, ~34 GB at 1M);
- the first token and the last logits;
- the last 64 prompt queries per layer.

`index_prompt`, `index_evict` and `start` then run as on a fresh prefill. One entry therefore serves every
draft-view config, and the decoder state is bit-identical.

**Key (sha256 over):**
- the set name ("bench" / "facts" / "test");
- the model config and a weight fingerprint (state-dict names / shapes / dtypes, so FP8 install changes it, plus
  sampled embedding and LM-head bytes);
- the attention class and the caller's `attn_tag` (the `rd.install` config);
- the source of from_prefill / _prefill_forward and of Bigger Bird turbo_kv / attention / fp8 and bigger_bird/kernels/fp8_gemv;
- the torch / transformers / triton versions and the GPU name;
- bits, position_offset, ev_obs, the tokenizer name, and the prompt ids.

**Failure handling:** a failed load counts as a miss and a failed save is skipped, so the cache never breaks a run.
I/O is parallel (8 threads).

**Users:**
- `bench_honest --prefill-cache on|read|off` (default on): rows carry `prefill_cache` (hit, load_s or compute_s +
  save_s) and `plain_sha256` / `first_token`.
- `eval_facts --prefill-cache` (default off; the stack gate passes `on`, set "facts"). It uses `async_save`: the
  host copy is synchronous (a few seconds), and the disk write runs on a background thread while decoding
  continues, one pending write at a time, with `flush()` at the end. The first gate run with synchronous saves
  (11837099 / 11838676) took ~2.8 min per prompt, against ~1.8 for the cache-free combined gate.

**Tests:** `tests/test_exp31_prefill_cache.py`.
- A reloaded decoder equals a fresh one in KV, state and evicted view, and decodes the same plain and spec tokens.
  CPU torch backend, plus the triton evict view on CUDA. Mac CPU 2/2; 3080 3/3.
- The key separates prompts, sets, attention tags, bits, ev_obs and weights.

At scale, stackM's reload pass reruns 2 of the 1M prompts read-only. It reports reload vs compute time and checks
`plain_sha256` against the computed run's.

## 000. Update 3 (Claude, 2026-12-18 late night): benchmark state leaks, honest rerun, offline acceptance

> **INVALIDATED: every speculative tokens-per-verify and ms/token number below this section** (sections 00, 0, 1, 2;
> everything measured before the leak fixes, 2026-12-18 21:07). That includes the headline 4.15 / 5.35 / 7.58
> ms/token at 128K / 512K / 1M, the 00B tree table, the D / D2 view tables, 0C, 2B, and the in-gate decode speeds.
> Benchmark arms leaked state into each other: the ground truth left in the draft slots and real capture runs.
> Outputs were lossless (`match=True`) and the accuracy gates stand; only acceptance and speed were inflated.
> Unaffected: plain-step ms/token, kernel µs/layer, graph-timed parts (draft / verify / round ms). Leak-free numbers
> are in 000D.

The earlier speculative numbers (00B–00H, 0C) were inflated by state leaking between benchmark arms. This round
fixes the leaks, reruns one fixed config on 8 prompts per length, and adds an offline acceptance simulator plus a
cost model, so that arms can be compared on a CPU before spending H100 time.

### 000A. Leak fixes (`fast_spec.py`; tests in `tests/test_exp31_leaks.py`)

Each fix has a test that fails on the old code. The CPU tests were checked against reverted code; the CUDA
graph-capture test was checked against the old `_state` set on the dev server (c05: `[3, 12, 12, …]` vs
`[12, 12, …]`).

1. **`self.out` leak (critical).** `rewind_to` left `out` / `out2` / `marg` untouched, and `_round_hier` /
   `_round_tree` read all gamma draft slots even when the round's draft produced fewer. After a plain arm those
   slots held the ground truth, so later arms "accepted" it. Fix: rounds mask slots ≥ produced (`valid`), so
   masked rows never verify as drafts, never count as accepted, and never update the lookup tables (they go to a
   dump slot: tables are sized vocab + 1 / HASH_SZ + 1). Tree siblings past `produced` are masked too.
   `rewind_to` clears `out` / `out2` / `marg` from `step` on.
2. **`capture()` leak (critical).** `_save` / `_restore` missed the lookup tables, `out*`, `sib_hits`,
   `ev_blocks`, and `recent0`, so the warmup and capture runs advanced round 0 for real. `_state()` now lists every
   buffer a round mutates. The benchmarks also capture before `rewind_to(..., reset_lookup=True)`.
3. **Capacity.** `room() < slack` really needed 2 × slack, while `from_prefill` allocated only gmax + 16.
   `round_slack_max(gmax) = max(2 TPAD, 4 gmax + 2) + 16` sizes both.
4. **Post-EOS rewind** passed `prev2 = prev1 = 0`; it now passes the real previous tokens.
5. **Guards.** `wg_read` raises on harvest with G ≠ 4; `fast_read` raises on G that isn't a power of 2 ≤ 16.

CUDA suite on the dev server (job `11674243`, run c02): `35 passed` over `test_exp31_leaks.py`,
`test_exp31_tree.py`, `test_exp31_fast_spec.py`, `test_exp31_wg_read.py`.

### 000B. Default config

`fast_spec.DEFAULT_VIEW` (evicted view: 8192 prompt tokens by eviction score + every generated token, no residual
tail) and `fast_spec.DEFAULT_ARM` (tree g12 / 4 draft forwards of 4 / 3 siblings), with `read_kernel="wg"`.
The constructor defaults stay `ws` + tail because exp 32 / exp 33 code builds decoders with them.

### 000C. Offline acceptance and cost model (`sim_accept.py`)

`FastSpecDecoder.dump_draft(seq, chunk)` records, along a plain greedy trajectory, the draft's top-1 / top-2 /
margin at every position. In each chunk it runs one draft forward, then one target forward that rewrites target
K/V and must reproduce the trajectory (`target_ok`). `sim_accept.simulate` replays chain / hierarchical / tree
rounds from that dump on a CPU, using exp 33's `sim.Lookup` for the lookup tables. It matches the decoder exactly
when draft == target (`test_offline_simulator_matches_decoder_cpu`).

The cost model is `ms/token = round_ms(view, arm) / tpv_sim`. `round_ms` comes from graph-timed parts of the same
view: the timed tree round, adjusted by (n_dfwd − 4) hierarchical draft forwards. The wg verify is flat in T up to
16 rows.

The draft inside a dump chunk reads draft K/V for the chunk's earlier rows, and that exposure matters. A smoke run
with 16-token chunks (dev c11, 128K, 4 prompts) under-predicted tpv by 1–22%. 13% of positions where the real
draft was right were wrong in the dump, many of them at real round starts, which see no draft K/V in a real round.
The honest jobs therefore dump at chunk 4 (close to a round's mean exposure), plus chunk 1 and 16 for the fixed
view to bracket it.

Selection caveat: the dumps come from the same held-out exp 33 documents as the reported fixed-config numbers.
Picking a view or arm from them and reporting it on the same documents would be selection on the report set.
Confirm any pick on fresh documents.

### 000D. Honest results (jobs `11683601` 128K + 512K, `11683602` / `11683603` 1M)

Setup:
- **Config:** one fixed config, `DEFAULT_VIEW` + `DEFAULT_ARM`, read kernel wg.
- **Prompts:** 8 per length. Six are exp 33 eval_plan_v2 held-out documents (pg19 ×2, arxiv, govreport, wiki, code;
  one task each). Two are the NIAH documents earlier tables used.
- **Generation:** 256 and 1024 tokens; many answers end at EOS sooner (token counts below).
- **Checks:** every arm `match=True`; lookup tables reset per arm; graphs captured before the reset.
- **Files:** `experiments/exp_31_fast_spec/results/honest/` (JSON, logs, dumps, `sim_all.txt`).
- **Reference points:** best plain = v8 plain (7.05 / 12.03 / 18.84 ms); own wg plain = 7.99 / 16.68 / 28.11 ms.

| Length | n | spec ms/token, mean (total) | tpv | vs stock | vs best plain | vs own wg plain |
|---|---:|---:|---:|---:|---:|---:|
| 128K | 256 | 6.31 (6.42) | 4.87 | 1.85× | 1.12× | 1.27× |
| 128K | 1024 | 6.33 (6.59) | 4.85 | 1.85× | 1.11× | 1.26× |
| 512K | 256 | 7.77 (7.77) | 5.20 | 3.06× | 1.55× | 2.15× |
| 512K | 1024 | 6.17 (5.65) | 6.82 | 3.86× | 1.95× | 2.70× |
| 1M | 256 | 10.19 (10.26) | 5.16 | 3.98× | 1.85× | 2.76× |
| 1M | 1024 | 9.14 (7.83) | 6.21 | 4.44× | 2.06× | 3.07× |

- **The 1024 column is mostly short answers.** At 1024 tokens most prompts stop early at EOS (128K: 109–432
  tokens for six of eight). The few that reach 1024 tokens fall into formulaic or repetitive text: 13.0 tpv windows
  on 1M wiki3 / code4. Those prompts dominate the "total" column; the per-prompt mean is the fairer number.
- **Old vs new.** The old-best arm, rerun leak-free on the same 2 NIAH prompts at 256 tokens. The leak inflated tpv
  by 24–36% and deflated ms/token by 26–35%.

| Length | old (INVALIDATED, job 11660230) | leak-free (same arm, same prompts) |
|---|---|---|
| 128K | 4.15 ms, tpv 7.39 | 5.59 ms, tpv 5.52 |
| 512K | 5.35 ms, tpv 6.39 | 7.18 ms, tpv 4.70 |
| 1M | 7.58 ms, tpv 6.85 | 9.19 ms, tpv 5.57 |

- **Timing (excluded from ms/token).** Prefill: 13.9 / 43.7 / 88.9 s. `index_evict`: 0.4 / 1.4 / 2.8 s. One 128K
  and one 1M prompt took 3–4 s of first-call warmup.
- **Predicted vs measured.** The fixed arm, sim from dumps, 8 prompts per length, mean (max) error. Chunk 1 is
  within ±5% mean everywhere, so it is the calibration to use. The other views were dumped at chunk 4 (about 4–6%
  low). That bias is the same for every view, so view comparisons stand.

| Dump chunk | 128K tpv / ms | 512K tpv / ms | 1M tpv / ms |
|---|---|---|---|
| 1 | −2.5 (7.6) / +0.2 (6.6) % | −3.0 (6.9) / +1.2 (6.0) % | −4.8 (13.6) / +3.3 (11.8) % |
| 4 | −7.6 (10.6) / +5.6 (10.1) % | −5.1 (10.3) / +3.4 (10.3) % | −6.1 (9.4) / +4.4 (7.8) % |
| 16 | −11.3 (22.4) / +10.6 (27.3) % | −8.1 (13.4) / +7.1 (13.9) % | −8.5 (15.7) / +7.5 (15.8) % |

  (256 tokens shown; 1024 is similar.)
- **Long generation** (`bench_long`, NIAH-essay long-summary prompts; `exp31_long.json`):
  - 128K, 887 tokens: static view 5.49 tpv (5.44 ms); with the generated-token blocks 6.18 (4.84 ms); +16
    refreshed blocks 6.31 (4.81 ms); ws + tail 6.01; 64K view 6.50 but slower (5.92 ms).
  - 1M, 2048 tokens: the summary turns formulaic ("The twenty-ninth section introduces …"), so windows climb to
    12+ tpv from the lookup tables for every view. Views differ by < 3%.
  - So long answers don't lose acceptance from a stale view. The gate's low long-answer tpv (3.2–3.7, leak-era) was
    harder text plus the leak.
- **View refresh (the HiDraft test).** Simulated per view, tree g12_d4_s3, ms/token from graph-timed rounds of the
  same view:

| Length | n | frozen ev8k_gen | ev8k_gen_dyn16 (+2K refreshed) | ev0_dyn64 (all 8K refreshed) | ev64k_gen |
|---|---:|---:|---:|---:|---:|
| 128K | 1024 | 6.90 (tpv 4.29) | 4.95 (6.06) | **4.87** (6.14) | 5.89 (6.43) |
| 512K | 1024 | 5.77 (6.69) | 5.56 (7.14) | **5.44** (7.28) | 6.41 (7.33) |
| 1M | 1024 | 7.87 (6.39) | 7.82 (6.69) | **7.70** (6.77) | 8.54 (6.88) |
| 1M | 256 | 10.67 (4.71) | 10.31 (5.06) | **10.23** (5.09) | 11.22 (5.24) |

  - Refreshing the selection every ~verify costs +1–2 ms per round (verify harvest + update). It wins clearly at
    128K (−29%), modestly at 512K (−6%), and slightly at 1M (−2 to −4%). That's far from HiDraft's 2×.
  - Chosen on the select half (arxiv1, govreport2, niahdoc1, pg195), the pick is `ev0_dyn64` at every length. On
    the report half (code4, niahdoc0, pg190, wiki3) it is predicted at 128K 4.41 vs 6.87 and 512K 5.12 vs 5.47
    ms/token; at 1M it's a wash (6.00 vs 5.96).
  - The H100 confirmation on the report half (`PART=V`, job 11706808) is below.

**View-refresh confirmation on H100** (job 11706808, `exp31_honest_V.json`):
- **Setup.** Report-half prompts only (code4, niahdoc0, pg190, wiki3); same prefill per prompt, lookups reset per
  arm. Every arm has `match=True`. Mean ms/token (tpv); in brackets, the chunk-4 sim prediction for the same
  prompts.

| Length | n | frozen ev8k_gen | ev8k_gen_dyn16 | ev0_dyn64 (select-half pick) |
|---|---:|---:|---:|---:|
| 128K | 256 | 6.21 (4.87) [6.59] | 5.20 (6.20) [5.45] | 5.33 (6.13) [5.47] |
| 128K | 1024 | 6.42 (4.80) [6.64] | **4.79** (6.67) [4.97] | 4.86 (6.61) [4.98] |
| 512K | 256 | 7.39 (5.47) [7.77] | **6.62** (6.34) [7.07] | 6.73 (6.40) [6.92] |
| 512K | 1024 | 5.93 (7.50) [6.27] | 5.78 (8.06) [6.10] | 5.79 (8.11) [5.93] |
| 1M | 256 | **9.27** (5.69) [9.89] | 9.30 (5.99) [9.59] | 9.44 (5.93) [9.86] |
| 1M | 1024 | **7.46** (7.62) [7.89] | 7.77 (7.81) [7.99] | 7.87 (7.75) [8.19] |

- **Predicted vs measured.** The sim (chunk 4) is +2.3% to +6.8% high on mean ms/token in all 18 cells, and −3.4%
  to −8.7% low on tpv. That is the known chunk-4 draft-K/V bias; chunk 1 removes most of it. Per-prompt max error is
  6–18%; the worst is 512K niahdoc0 with ev0_dyn64. No mean gap exceeds 10%.
- **Verdict.** The select-half pick held up on held-out prompts at 128K (−14% / −24% ms/token) and 512K (−9% / −2%).
  At 1M it is slightly worse (+2% / +5%): refresh costs ~1–2 ms per round on a ~50 ms round there, and the tpv gain
  is only +3–4%.
  - The +16-block variant (`ev8k_gen_dyn16`) is as good as or better than `ev0_dyn64` everywhere.
  - The biggest single effect: 128K pg190 goes from 4.85 to 9.0 tpv (3.66 to 9.2 at 1024).
  - niahdoc0 loses slightly with refresh at 512K and 1M.
- **Recommendation.** Use `ev8k_gen_dyn16` at ≤ 512K and the frozen ev8k_gen at 1M. This length gate was chosen
  after seeing the report half, so it is not a held-out claim. The held-out claim is only "`ev0_dyn64` everywhere",
  numbers above. It is still far from HiDraft's 2×. `DEFAULT_VIEW` has not been changed yet; that needs the
  parent's OK.

**Default view is now length-gated (parent approved, 2026-12-19).** `fast_spec.default_view(n_ctx)`:
- `REFRESH_VIEW` (`DEFAULT_VIEW` + `ev_dyn=16, ev_refresh=1`) for `n_ctx ≤ REFRESH_MAX_CTX = 524288`.
- `DEFAULT_VIEW` (frozen ev8k_gen) above that.
- **The cutoff is POST HOC**, chosen after seeing the held-out half. Re-check it on fresh docs in the next held-out
  bench: `bench_honest --extra-views ev8k_gen ev8k_gen_dyn16`. `bench_honest` now builds every prompt with
  `fixed_view(n) = default_view(n)` and records it per row as `view`. `test_benchmarks_use_the_default_config` pins
  it.
- Output is lossless either way.
- `eval_facts.py` has no `--ev-dyn` flag, so its fastspec chat uses the frozen view at every length. That is the
  default at 1M, where every gate runs.

**Default read kernel is now `wg2`, the exact build** (parent, 2026-12-19). It is bit-identical to `wg_read`, so no
gate is needed.
- `fast_spec.DEFAULT_READ_KERNEL = "wg2"`; `bench_honest` / `bench_long --read-kernel` now default to it.
- New H100 test `test_wg2_exact_build_matches_wg_tokens_cuda`: wg2 plain and tree tokens == wg's.
- `test_fast_spec_bit_identical_cuda_read_kernels` now covers `wg2` too.
- The 1M `match=True` check runs in job 11720736: `exp31_wg2_exact_1m.json`.
- Only `WG_V2_FAST=1` needs a gate.

**Combined facts gate: splitk linears + wg2 FAST** (`experiments/exp_31_fast_spec/scripts/exp31_facts_combo.sbatch`, jobs 11720735 A /
11720736 B; replaces the splitk-only gate).
- Pass: ≥ 19/25 needle, ≥ 90/100 facts, ≥ 3/10 long, and spec == its own plain. The last is `bench_honest`
  `match=True` on the 1M NIAH prompts with the same splitk + FAST target: `exp31_combo_lossless_{A,B}.json`.
- If it fails, gate the two separately.
- The splitk lossless unit test already passed on H100: job 11717123, fast_spec + leaks, 21/21.
- **Result: PASSED, both cleared.** Needle 6/10 + 13/15 = **19/25**, facts 35/40 + 55/60 = **90/100**, long
  **3/10**. The wg gate (00H) scored 19 / 90 / 5.
  - Per item vs the wg gate: idx 10 q0 flipped to wrong, idx 24 q2 flipped to right, all 25 needle texts
    identical. The 2 long flips are within the changed-arithmetic noise seen before (v8 vs wg).
  - Lossless: `match=True` on 1M niahdoc0 (185 tokens; 10.65 ms/token, tpv 4.57) and niahdoc1 (256 tokens; 8.48
    ms/token, tpv 5.59). With splitk + FAST the plain step is **23.3 ms/token** at 1M, against 28.1 with wg +
    exp31 linears.
  - wg2 EXACT check (job 11720736): `test_wg2_exact_build_matches_wg_tokens_cuda` and the wg2 read-kernel test
    pass (2/2). 1M niahdoc0 `match=True`, same 134 tokens as the earlier wg runs, plain 25.0 ms/token (wg: 28.0).
  - Files: `experiments/exp_31_fast_spec/results/gate_combo/` (the facts JSONs, logs, and lossless / exact JSONs).
  - Decode inside the gate (frozen-view self-draft g12 d4 s3): facts chat 5.8–6.0 ms/token at ~9.2 tpv; long
    answers 9.5 ms/token at ~4.9 tpv.

**Paired multi-turn check** (job 11687383; `paired_plain.json`, `paired_spec.json`, `exp31-paired-11687383.out`):
- eval_facts at 1M, 5 prompts × (needle + 4 facts) = 25 answers: fastspec-plain vs fastspec tree g12 d4 s3
  (evict 8192, no tail).
- **0 text diffs.** Accuracy is identical: needle 3/5, facts 17/20.
- Decode 26.75 vs **6.26 ms/token** (9.35 tpv; answers are ~12-token formulaic sentences, so this is the
  best case).
- `warm_extend()` ran in the spec chat. Per-turn timing isn't recorded, but the run's mean leaves no room for a
  63.9 ms/token turn.

**Tests on H100:**
- Job 11706812: the rerun of `test_exp31_ext_hook.py` (75 tests), **75 passed**. That includes the taps test after
  the inference_mode harness fix.
- Earlier job 11687378 ran all four suites: 85 passed, and the only failure was that taps harness issue.

**Cost model: an EAGLE-class drafter through the hook, on today's wg verify** (parent request, 2026-12-19).
- **Inputs.** Graph-timed round parts from the honest runs (`time_parts`, mean of 8 prompts per length; sd of the
  verify 0.04 / 0.21 / 0.35 ms).
  - Today's self-draft round at 1M is 50.36 ms: verify 28.55, plus 4 hierarchical draft forwards at 5.21 ms each
    (20.8 ms, the same at every length since the draft view is 8K), plus 0.97 ms of tree build, accept and learn.
- **Model.** An external drafter round = verify + 0.97 overhead + ~0.1 hook extras + 1.4 ms drafter, so 31.0 ms at
  1M. ms/token = round / tpv. FAST rows: 31.0 minus the verify saving.
  - The ~0.1 ms of hook extras (taps, `kv_move_seq`, `rt.advance` bookkeeping) is **unmeasured**.
  - tpv counts accepted + 1 per verify, the same as every table here.
  - It assumes the drafter's tree fits T ≤ 16, the flat region of the wg verify. A larger tree costs verify time.

| 1M, today's wg verify (28.55 ms) | tpv 3 | tpv 4 | tpv 5 | tpv 6 |
|---|---:|---:|---:|---:|
| ms/token (round 31.0 ms) | 10.34 | 7.75 | 6.20 | 5.17 |
| vs stock 40.6 | 3.93× | 5.24× | 6.55× | 7.85× |
| vs our best plain 18.84 | 1.82× | 2.43× | 3.04× | 3.64× |
| wg_read_v2 exact (default now; ≈ 0 at T = 16) | 10.34 | 7.75 | 6.20 | 5.17 |
| wg_read_v2 FAST, −2.6 ms verify (round 28.4) | 9.47 | 7.10 | 5.68 | 4.74 |
| wg_read_v2 FAST, −4.2 ms verify (round 26.8) | 8.94 | 6.71 | 5.36 | 4.47 |
| FAST −3.4 ms: vs stock / vs best plain | 4.41× / 2.05× | 5.88× / 2.73× | 7.35× / 3.41× | 8.82× / 4.09× |

> **Measured, supersedes the FAST rows above (review A3, 2026-12-19).** The FAST tree verify at 1M (T = 16, PATHS,
> splitk, in the decoder, graph-timed) is **28.35 ms** (28.24–28.48 across prompts, stackS / stackM 11832136 / 7),
> not 24.4–25.9. The fused drafter round is 30.04 ms graph-timed and 30.5–30.6 ms end to end. So the FAST rows
> predicted ~3 ms per 1M round too little; use round ≈ 30.5 ms: 10.2 / 7.6 / 6.1 / 5.1 ms/token at tpv 3 / 4 / 5 / 6.
> 23.3 ms is the plain T = 1 step, not the verify. Where the gap sits: the chain verify at T = 13 measures 26.35 ms
> (= the microbench's 680 µs/layer × 32 + ~4.6 ms of linears); the PATHS verify at T = 16 is 2.0 ms above it and
> ~2.2 ms above the T = 16 microbench (no PATHS cell). At 512K the gap is ~0.4 ms, at 128K ~0. Unexplained: FAST
> spills in 2 of 6 variants, or power capping at 1M T = 16.

- **wg_read_v2 at 1M** (the kernel agent's numbers, 32 layers; predicted, see the measured note above):
  - FAST saves 80–130 µs/layer at T = 16, so **2.6–4.2 ms per verify** (~28.5 → ~24.4–25.9 ms). With a 1.4 ms
    drafter that cuts ms/token by 8–14%. It needs the combined facts gate (jobs 11720735 / 11720736).
  - The exact build saves ~0 at T = 16 (verify) and ~2.9 ms per plain T = 1 step. That speeds the `fastspec-plain`
    baseline, not the spec round.
  - The same FAST saving cuts today's self-draft round by the same 2.6–4.2 ms: 50.4 → ~46–48 ms at 1M, so
    ~5–8% on 10.19 / 9.14 ms/token.

- **Against self-draft.** Measured at 1M: 10.19 / 9.14 ms/token (8-prompt means, 256 / 1024 tokens), and 9.27 /
  7.46 on the report half. To beat it, an EAGLE-class drafter needs tpv ≳ 3.0–3.4, or ≳ 4.2 against the report-half
  1024-token number. The ≥ 4.5 tpv integration bar gives ~6.9 ms/token (~5.9× stock, 2.7× best plain).
- **Shorter contexts.** The same drafter matters far more there, because the draft is 70% of today's 128K round:
  - 128K: round 10.3 ms → 3.45 / 2.58 / 2.07 / 1.72 ms/token at tpv 3 / 4 / 5 / 6 (today 6.3).
  - 512K: round 19.4 ms → 6.46 / 4.85 / 3.88 / 3.23 (today 6.2–7.8).
- **The lookup tables survive.** `_round_external` still runs `_learn` on the accepted path, but the drafter's
  `rt.tree` decides the tree. Merging lookup candidates into the drafter's tree is an exp 33 design choice, not
  modelled here.


### 000E. Hook for exp 33's tree drafter (ready; not integrated until exp 33 reaches ≥ 4.5 tpv offline)

These follow exp 33's README hook spec. Everything has static shapes and is graph-safe.
- `fast_spec.tree_paths(parents)`: the GPU equivalent of `wg_read.paths_from_parents`. It returns the PATHS buffer
  (identical, checked on 40 random trees), node depths, and the ancestor matrix.
- `verify_tree(toks, parents, taps=(2, 16, 29))`: the PATHS verify, which also returns the hidden states entering the
  tapped layers. `_forward_triton(..., taps=)` keeps `h` at those layers, as in exp 33's `tapped_forward`.
- `accept_tree`: the deepest correct node's root chain (ties go to the lowest index), returned as `a` plus a
  depth-ordered path.
- `_kv_compact`: moves each accepted node's K / V from slot L0 + node to L0 + depth in one launch
  (`verify_kernel.kv_move_seq`). It runs in depth order, so no move overwrites a later move's source.
- `attach_drafter(rt, tap_layers)` plus `generate(..., ext=(k, depth, total))`. Each round (`_round_external`)
  drafts the tree (`rt.tree`), verifies, accepts, compacts, commits tokens and lookup tables, then calls
  `rt.advance(taps[path], pred[path], a + 1)`. The whole round is one CUDA graph. `_state()` includes the drafter's
  buffers, so capture and warmup don't advance the drafter either. With the EAGLE drafter, index_evict, the
  harvest, `ws_blocks` and the tail are unused (the round passes `harvest=False`).
- `linears="splitk"` now gives each decoder its own `SplitKCounters` (exp 32's contract for graphs that may replay
  concurrently).
- `read_kernel="wg2"` loads `wg_read_v2.wg_causal_decode` as a drop-in. It must keep wg_read's signature and
  PATHS layout; plain and verify both use it. `eval_facts.py --read-kernel wg2` and `bench_honest` / `bench_long
  --read-kernel wg2` pass it through.
  - Neon's Z variants were 2–3× slower and are not adopted. The kernel now belongs to the wg_read_v2 agent (see
    the last section).
  - Its exact build is bit-identical to `wg_read`, so it needs no gate. Its FAST build (`WG_V2_FAST=1`) changes the
    arithmetic and needs a 1M facts gate.
- `warm_extend()`, which `FastSpecChat` calls when it is built: it runs `extend()`'s eager shapes (T = 1..16, with
  and without harvest) once, state restored. That moves first-launch costs out of the timed turn-2 append (Neon saw
  63.9 ms/token there).
- Tests: `tests/test_exp31_ext_hook.py`. The CPU tests pass: 40 `tree_paths` trees and 30 `accept_tree` trees. The
  CUDA tests (fake drafter rounds == plain in graph and eager, `kv_move_seq` ordering, taps, `warm_extend` state)
  passed on H100: job 11706812, 75/75.

The bench_long view sweep no longer runs on the 1M facts-gate prompts (`--gate-long` removed): those are a test set.
The wg verify kernel speedup now belongs to Neon (`wg_read_v2.py`). For a starting point, here are this round's
dev ablations of the current kernel at 1M, T = 16 (`WG_READ_ABL` builds, wrong results, timing only), in
µs/layer:

| Plain | L2-resident keys | no unpack | no ex2 | no wgmma | L2 + no unpack | L2 + no unpack + no ex2 |
|---:|---:|---:|---:|---:|---:|---:|
| 756 | 709 | 612 | 747 | 686 | 576 | 563 |

- **SASS of the plain variant** (`/scratch/dwjj/exp31dev/wg_plain.sass`): one 64-key step is 729 instructions,
  about 575 in steady state.
  - Unpack + load is 254.
  - The S scale is 32 FMUL + 8 LDS.
  - The max is about 40.
  - Softmax + PV is 245 (98 FMUL, 66 FADD, 32 MUFU, 16 F2FP).
  - The mask branch, about 90, runs on boundary tiles only.
  - No spills.
- **Issue efficiency** is about 0.43 with 2 warps per scheduler.



Every arm below emitted exactly the plain step's tokens (`match=True`). A, B and D change only the draft or the
key layout of an exactly-equivalent verify. The step 2 switch to the wg read kernel did change the target's
arithmetic (another reduction order from v8), so the 1M facts gate was rerun on it: section 00H, within noise of
the v8 gate. Per-length baselines: stock 11.7 / 23.8 / 40.6 ms/token at 128K / 512K / 1M.
Results and logs: `experiments/exp_31_fast_spec/results/` (`exp31_stepA_*`, `exp31_stepB_tree.json`, `exp31_parts.json`,
`exp31_stepD_evict.json`, `wg_dev/` dev-server outputs `b01`–`b11`).

### 00A. Cheaper draft step

- **Fused rotation glue** (`verify_kernel.ws_attend_fused`: one prep kernel (q @ rot -> fp16 head-major rows),
  `_ws_partial`, one merge kernel that also un-rotates and folds in the residual tail). Draft step
  5.35 -> 4.73 ms, ~0.6 ms per draft forward, at every length. Tokens per verify unchanged (A/B job `11648096`,
  128K hier g11_d3 5.02 vs 5.17, g11_d4 6.08 vs 5.96 tpv).
- **INT4 W4A16 drafter** (`w4_rows.py`, exp 26 layout, RTN g128 from the dequantized FP8 weights, kept next to the
  FP8 target). Both arms lose:

  | 1M, 2 prompts (job `11643878`) | draft ms | chain g11 tpv | hier g11_d3 tpv / ms/token | hier g11_d4 tpv / ms/token |
  |---|---:|---:|---:|---:|
  | FP8 draft, fused glue | 4.74 | 6.97 | 5.07 / 10.75 | 5.97 / 10.29 |
  | INT4 all linears | 5.55 | 6.30 | 4.56 / 12.15 | 4.72 / 13.15 |
  | INT4 MLP only (attention FP8) | 5.21 | 5.86 | 4.47 / 12.06 | 4.87 / 12.25 |

  The Triton W4 kernel reaches only 0.65–1.2 TB/s effective on H100 (FP8 cuBLASLt-class linears are faster
  despite twice the bytes), and RTN INT4 lowers top-1 agreement ~10%. Not worth pursuing without a Marlin-class
  kernel *and* AWQ-quality weights; even then the agreement loss cancels most of the gain.
- **Draft-step breakdown now** (graph-timed, 1M): `draft` 4.73 ms, `draft_hier4` (4 rows) 4.95 ms; of that FP8
  linears ~3.8 ms, attention + glue ~0.6 ms, rest RMS / RoPE / quant-write / head.

### 00B. Tree verify: chain + confidence-branched leaf siblings, bit-exact

- **Kernel:** `wg_read.py` `PATHS` mode (`bb_wg_read_v10`). Node i's K / V sits at slot L0 + i. Tiles fully below L0
  run once for all rows. Each boundary tile runs once per root-to-leaf path with that path's nodes laid out at
  L0, L0 + 1, ..., exactly as the committed chain would hold them; rows of other paths are fully masked (an exact
  no-op). Every tree row therefore does the plain T = 1 step's arithmetic on its own path, so no row-invariance
  assumption is needed. Test: `test_wg_read_paths_rows_equal_committed_chain` (3 tree shapes x 3 L0 alignments,
  output and LSE bitwise equal to the T = 1 call on the committed layout).
- **Cost:** the first version carried PATHS state through the main loop (+55 µs/layer at 1M even with one
  path). v10 runs the below-boundary tiles through the non-PATHS step and reads path data from L1 only in the boundary
  passes: graph-timed at 1M T = 16, harvested chain 846–859 µs vs PATHS 850–886 µs (±15 µs noise).
- **Decoder** (`FastSpecDecoder.generate(..., tree_sib=S)`, read_kernel "wg", hierarchical drafting):
  - The draft forward also returns top-2 tokens and the top1 − top2 logit margin.
  - The tree is the gamma-token draft chain plus S siblings (the 2nd-best token) at the S least-confident
    depths; T = 1 + gamma + S ≤ 16.
  - A sibling at depth a + 1 is accepted when the chain is accepted exactly up to depth a and the sibling equals
    the target's token there. That adds one token, plus the sibling's own bonus.
  - Commit moves the sibling's K / V from slot L0 + node to L0 + a + 1 in every layer (one `kv_move` launch). The
    working-set / residual-tail update uses the accepted row.
  - Tests: `tests/test_exp31_tree.py` (FP8 and INT4 drafts, graph and eager, 44 / 100 sibling hits; spec == plain).
- **Results** (job `11647598`, 2 prompts per length, mean ms/token, every arm `match=True`):

  > **INVALIDATED (state leak, section 000A).** Tree vs hier acceptance here is leak-inflated; the leak-free rerun is in 000D.

  | Length | best hier chain | best tree | tree gain |
  |---|---|---|---:|
  | 128K | 5.62 (g11_d4, tpv 5.96) | 5.25 (g11_d3_s4, tpv 5.96) | −6.6% |
  | 512K | 7.92 (g11_d3, tpv 4.76) | 7.52 (g11_d3_s4, tpv 4.91) | −5.1% |
  | 1M | 10.28 (g11_d4, tpv 5.97) | 10.23 (g11_d3_s4, tpv 5.04) | −0.5% |

  A tree round costs +1.0–1.2 ms over the hier round (graph-timed: 1M 50.2 vs 49.0 ms, 128K 27.6 vs 26.6 ms).
  Sibling hits are 9–23 per 256 tokens (0.2–0.4 per round). Tokens per verify reach 6–7 at 128K, ~5–5.5 at 512K /
  1M; drafting, not the verify width, is the limit. Several of these per-arm numbers moved ±10% from one run to the
  next because of a timing artifact (00C), so the gains are indicative; job `11652327` re-measures hier vs tree
  under the fixed timing.

### 00C. Measurement fix: `generate()` block size

`generate()` replayed 4 rounds (8 plain steps) per host check. When EOS or max_tokens landed early in a block, the
remaining rounds ran inside the timed region and their tokens were discarded: 0–4.7 wasted rounds per arm in job
`11647598` (up to ~13% of an arm's time, random across arms), and ~5% on plain at 128K. Default `block` is now 1.
A host check costs ~0.1 ms against 8–55 ms rounds. Numbers before this fix are slightly pessimistic, and the arm-to-arm
noise came from this.

### 00D. Where a round's time goes (job `11649640`, `time_parts(..., rounds=...)`, graph-timed)

| ms per round | 128K | 1M |
|---|---:|---:|
| hier g11_d3 round | 26.6 | 49.0 |
| 3 x `draft_hier4` | 14.8 | 14.9 |
| verify (T = 12, with harvest) | 8.6 | 30.8 |
| `update_ws` (block top-k + residual tail, 32 layers) | 1.9 | 2.0 |
| commit / lookup updates (remainder) | 1.3 | 1.4 |

The harvest itself costs ~60 µs/layer at 1M (~2 ms per verify) on top of the plain read.

### 00G. Where this leaves 1M, and what to do next

> **INVALIDATED (state leak, section 000A).** The 4.15 / 5.35 / 7.58 below are leak-inflated (the same old-best arm, leak-free,
> runs 5.0–5.9 ms/token at 128K on the NIAH prompts); see 000D.

Best lossless configuration now: evicted draft view 8K–16K, no residual tail, `read_kernel="wg"`, tree g12_d4_s3 or
hier g15_d5. It runs at ~~4.15 / 5.35 / 7.58~~ (INVALIDATED) ms/token at 128K / 512K / 1M: 2.8x / 4.4x / 5.4x over stock, against
5.93 / 8.31 / 9.79 in the previous honest report.

At 1M a tree g12_d4_s3 round is 50.5 ms:
- 4 draft forwards at ~5.2 ms each;
- a verify of 28.5 ms, of which ~24 ms is attention (32 × ~740 µs);
- commit ~1 ms.

The verify read is now the larger share.

1. **C: wg kernel, 740 → ~450 µs/layer at 1M.** That's ~9 ms per round, about −18% at 1M and −9% at 512K, and plain
   decoding speeds up too. ncu (`wg_dev/a04`, `a05`): 255 registers, 8 warps per SM, 0.53 eligible warps per
   scheduler, long-scoreboard stalls dominate, 1.34 TB/s. The dequant already uses the magic-number trick. The
   payoff is in latency hiding: deeper TMA / cp.async prefetch with a register diet, or the warp-specialized
   layout once a consumer fits in ≤ 168 registers.
2. **Make the evicted, tail-free view the default** and drop the verify harvest (−1.9 ms per verify at 1M). Then
   check a 1K–2K-token generation for whether the static view needs a refresh.
3. **Draft linears are ~3.8 ms of each 5 ms draft.** INT4 lost here (slow Triton kernel, −10% agreement). Only a
   Marlin-class W4 kernel with AWQ weights would change that.
4. **The facts gate for the wg read passed** (section 00H).

### 00H. 1M facts gate for the wg read kernel (jobs `11664199` + `11664200`)

Same 25 facts prompts + 10 long prompts and same decoder config as gate 0A (`--decoder fastspec --gamma 7
--n-dfwd 2 --hier-k 4 --k-ws 16 --fp8 --kv-bits 4`), with `--read-kernel wg` instead of the v8 CUDA read. It ran as
two ≤1 h halves (A: facts items 5–14 + long 5–14; B: facts items 15–29). The merged result is
`experiments/exp_31_fast_spec/results/facts_1m_fastspec_wg_g7_d2.json`; the halves `..._partA.json` / `..._partB.json` and logs
`exp31-factswg-{A-11664199,B-11664200}.out` are next to it.

| 1M, 4-bit TurboKV, FP8 | needle | facts | long |
|---|---:|---:|---:|
| plain turbo4u (`facts_1m_turbo4u_fir.json`) | 19/25 | 92/100 | 3/10 |
| fastspec, v8 read (gate 0A) | 19/25 | 92/100 | 4/10 |
| **fastspec, wg read** | **19/25** | **90/100** | **5/10** |

- **Per item vs v8:** the needle scores are identical. Two single facts flipped wrong: idx 21 q3 and idx 24 q2. Long idx 9 flipped
  right. The long outputs differ in text, as expected from another reduction order over 1M keys, and the facts
  outputs are the same everywhere else.
- **Per item vs plain turbo4u:** idx 9 q3 and idx 24 q2 are wrong. Long idx 9 and 11 are right.
- This is the noise band of a changed summation order (v8 vs plain also differ in long text). It isn't a systematic loss: the
  wg read is accepted.
- **Decode inside the gate** (old g7_d2 config, not the new best; speeds INVALIDATED by the capture leak, accuracy stands): facts chat 7.24 ms/token at 6.1–6.6 tpv, against
  13.75 ms with v8. Long answers run 12.9 ms/token at 3.2–3.7 tpv, against 14.5 ms with v8. Free-form long answers draft
  far worse than the facts chat, so the 2-prompt benchmark tpv is optimistic for that kind of output.

### 00F. Fused residual-tail refresh

`verify_kernel.ws_tail_refresh_fused` replaces, per layer, `ws_attend` + `compute_residual_tail` (~14 launches)
with prep, `_ws_partial`, and one merge kernel that writes `lse_tail` / `v_tail` in place, with no intermediate
BF16 rounding. `update_ws` drops from 1.85–2.0 ms to 0.52–0.65 ms per round; the ws hier g11_d3 round drops from
26.6 to 25.4 ms at 128K and from 49.0 to 47.1 ms at 1M. It is draft-only state. Test:
`test_ws_tail_refresh_fused_matches_unfused` (two block sizes; large, moderate and empty tails).

### 00E. Evicted draft view (D)

**Implementation:**
- `FastSpecDecoder(draft_view="evict", ev_keep=K)`, or `configure_view()` to switch the view in place after one
  prefill.
- At prefill, forward hooks keep the last 64 prompt queries per layer (`q_proj`, pre-RoPE). `index_evict` then
  scores every prompt key with Bigger Bird's eviction rule (exp 21 `evict_obs_max`): the exact softmax weight from
  those queries over the 4-bit cache, max over the queries and the GQA group, max-pooled to 32-token blocks.
- The top K / 32 blocks per KV head after the sink are kept, scored once and never rescanned.
- The draft attends sink + kept blocks + window through the same fused `_ws_partial` path (blk 32, more splits).
- The 1-vector residual tail is refreshed from every verify against that view.
- The verify-side block harvest and the working-set top-k are off in this mode.

**Tests:**
- `test_index_evict_matches_attention_probs_cpu`: with exact K the scores match HF attention to corr 1.0000; the
  test bounds the 4-bit gap.
- `test_fast_spec_evict_view_lossless_cuda`: chain, hier and tree, with and without the tail.

**First run (`11652327`) had two bugs, both fixed.**
- *Draft cost.* `_ws_partial` walks the view's blocks one 32-key iteration at a time, and my first split rule left
  ~64 sequential iterations per program. The draft cost 8.8 ms whatever K was. Splits now keep ~8 blocks per
  program (`_ev_split_count`).
- *Bench overflow.* The multi-view bench called `time_parts` after the previous view's arms without rewinding.
  Its unrestored round replays then wrote K / V past the cache capacity, giving `match=False` at 512K and then a
  device assert. The bench now rewinds before `time_parts`, and `time_parts` refuses to run without room.
- Its 128K numbers, which ran before the overflow, agree with the rerun.

> **INVALIDATED (state leak, section 000A).** tpv and ms/token cells below; the parts columns are valid.

**Results** (job `11655701`, 2 prompts per length, 80 arms, every arm `match=True`). Columns:
- chain g11 tpv: top-1 agreement proxy.
- Arm cells: ms/token / tpv.
- Parts: graph-timed ms; `update_ws` uses the fused tail refresh (00F).

| Length | View | chain g11 tpv | hier g11_d3 | hier g11_d4 | tree g11_d3_s4 | draft | update_ws | verify12 | index_evict s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128K | ws + tail (k_ws 16) | 7.07 | 4.89 / 5.30 | 5.52 / 5.82 | 4.51 / 5.91 | 4.75 | 0.52 | 8.56 | — |
| 128K | evict 8K + tail | 6.98 | 4.97 / 5.34 | 5.23 / 5.96 | 4.45 / 6.11 | 4.99 | 1.04 | 8.33 | 0.4 |
| 128K | evict 16K + tail | 7.08 | 4.81 / 5.52 | 5.60 / 5.76 | 4.94 / 5.62 | 5.08 | 1.09 | 8.32 | 0.4 |
| 128K | evict 64K + tail | 8.55 | 5.72 / 6.16 | 6.49 / 6.62 | 5.78 / 6.08 | 7.05 | 3.24 | 8.36 | 0.4 |
| 128K | **evict 16K, no tail** | 8.71 | **4.42** / 5.80 | 5.24 / 5.96 | 4.44 / 6.00 | 5.06 | — | 8.16 | 0.4 |
| 512K | ws + tail | 5.66 | 7.26 / 4.94 | 8.58 / 4.83 | 7.35 / 4.92 | 4.71 | 0.59 | 17.87 | — |
| 512K | evict 8K + tail | 6.11 | 6.84 / 5.09 | 7.42 / 5.37 | 6.66 / 5.28 | 4.99 | 1.04 | 17.03 | 1.5 |
| 512K | evict 16K + tail | 6.59 | 6.90 / 5.21 | 7.75 / 5.30 | 6.52 / 5.44 | 5.09 | 1.10 | 17.02 | 1.4 |
| 512K | evict 64K + tail | 8.11 | 7.38 / 5.83 | 8.37 / 6.15 | 7.09 / 6.15 | 7.10 | 3.26 | 17.02 | 1.4 |
| 512K | **evict 16K, no tail** | 8.28 | 5.59 / 6.04 | 6.03 / 6.48 | **5.38** / 6.37 | 5.06 | — | 16.84 | 1.4 |
| 1M | ws + tail | 6.88 | 9.61 / 4.97 | 9.46 / 5.65 | 10.45 / 4.69 | 4.73 | 0.65 | 30.48 | — |
| 1M | evict 8K + tail | 6.35 | 8.88 / 5.18 | 9.60 / 5.40 | 9.70 / 4.90 | 4.98 | 1.04 | 28.66 | 2.9 |
| 1M | evict 16K + tail | 6.46 | 9.01 / 5.16 | 9.43 / 5.58 | 9.84 / 4.83 | 5.09 | 1.10 | 28.67 | 2.8 |
| 1M | evict 64K + tail | 7.72 | 9.72 / 5.59 | 11.18 / 5.65 | 10.75 / 5.20 | 7.11 | 3.30 | 28.70 | 2.8 |
| 1M | **evict 16K, no tail** | 7.63 | 8.85 / 5.15 | 8.54 / 5.95 | **8.07** / 5.76 | 5.06 | — | 28.57 | 2.8 |

**Reading:**
- **Draft cost.** The evicted view costs +0.25 ms (8K), +0.35 ms (16K) or +2.4 ms (64K) per draft forward. It
  saves ~1.9 ms per verify at 1M because the verify no longer harvests blocks.
- **With the residual tail,** bigger views raise agreement only at 64K, and that draft is too slow to pay. 8K / 16K
  are roughly a wash against ws + tail (1M: 8.9 vs 9.5 ms/token).
- **Without the tail,** the 16K evicted view drafts much better (chain tpv +1.2 to +2.6) and is the best arm at
  every length: −2% at 128K, −26% at 512K and −15% at 1M against the best ws + tail arm. Most of that gain
  is dropping the tail, which is exact only at the harvested query. D2 below splits the two effects.

**D2: no tail everywhere, plus longer chains** (job `11660230`, 2 prompts per length, 96 arms, every arm
`match=True`). Cells are ms/token / tpv; parts are graph-timed ms.

> **INVALIDATED (state leak, section 000A).** ms/token and tpv cells (parts valid).

| Length | View (no tail) | hier g11_d3 | hier g15_d5 | tree g11_d3_s4 | tree g12_d4_s3 | draft | verify12 | tree12 round |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128K | ws (k_ws 16) | 4.50 / 5.45 | 4.68 / 7.56 | 4.67 / 5.51 | 4.61 / 6.66 | 4.73 | 8.44 | 30.1 |
| 128K | evict 8K | 4.49 / 5.48 | 4.97 / 7.08 | 4.45 / 5.76 | **4.15** / 7.39 | 4.97 | 8.17 | 29.8 |
| 128K | evict 16K | 4.31 / 5.89 | 4.68 / 7.70 | 4.42 / 6.00 | 4.55 / 6.85 | 5.03 | 8.17 | 30.0 |
| 128K | evict 64K | 5.36 / 5.77 | 5.59 / 8.26 | 5.57 / 5.69 | 5.92 / 6.87 | 7.09 | 8.16 | 38.2 |
| 512K | ws | 6.68 / 5.07 | 6.83 / 6.49 | 6.35 / 5.38 | 6.29 / 6.37 | 4.71 | 17.70 | 39.2 |
| 512K | evict 8K | 5.85 / 5.64 | 5.93 / 7.33 | 5.73 / 5.86 | 5.77 / 6.78 | 4.96 | 16.71 | 38.4 |
| 512K | evict 16K | 5.56 / 5.99 | 5.82 / 7.65 | **5.35** / 6.39 | 5.83 / 6.72 | 5.06 | 16.77 | 38.6 |
| 512K | evict 64K | 6.38 / 6.17 | 6.45 / 8.49 | 6.03 / 6.74 | 6.68 / 7.11 | 7.13 | 16.72 | 47.0 |
| 1M | ws | 9.04 / 5.16 | 8.31 / 7.01 | 8.64 / 5.58 | 8.52 / 6.41 | 4.73 | 30.34 | 52.2 |
| 1M | evict 8K | 8.62 / 5.23 | 7.60 / 7.43 | 7.85 / 5.84 | **7.58** / 6.85 | 4.99 | 28.51 | 50.5 |
| 1M | evict 16K | 8.94 / 5.08 | 7.69 / 7.53 | 8.08 / 5.76 | 7.71 / 6.79 | 5.06 | 28.47 | 50.7 |
| 1M | evict 64K | 9.05 / 5.71 | 8.71 / 7.98 | 8.98 / 5.93 | 8.49 / 7.19 | 7.13 | 28.52 | 59.0 |

**Two effects** (best arm per length; INVALIDATED, leak-inflated):

| Best ms/token | ws + tail (job 11655701) | ws, no tail | evicted view, no tail |
|---|---:|---:|---:|
| 128K | 4.51 | 4.50 | **4.15** (8K, tree g12_d4_s3, tpv 7.39) |
| 512K | 7.26 | 6.29 | **5.35** (16K, tree g11_d3_s4, tpv 6.39) |
| 1M | 9.46 | 8.31 | **7.58** (8K, tree g12_d4_s3, tpv 6.85) |

- **Dropping the tail** is worth 0% / −13% / −12% at 128K / 512K / 1M.
- **The evicted 8K–16K view** is worth a further −8% / −15% / −9%. 8K and 16K are within noise of each other;
  64K drafts best (tpv +0.3 to +0.8) but its +2.4 ms draft cost outweighs that.
- **Better drafts reward longer drafting:** tree g12_d4_s3 and hier g15_d5 now win at 1M, where g11_d3 used to.

**Limits:**
- 2 prompts per length; per-prompt spread is ±10%.
- Generations are 256 tokens. The view is scored once at prefill (`index_evict`: 0.4 s / 1.4 s / 2.8 s at
  128K / 512K / 1M, next to a 13 / 45 / 90 s prefill) and not refreshed. The only per-verify refresh was the tail,
  which hurt. Long generations may need a refresh, e.g. merging verify-harvested blocks into the view.
- Bigger Bird's sparse prefill already computes these route scores, so `index_evict` could fold into the prefill.

---

## 0. Update (Claude, 2026-12-18 evening): accuracy gate, wgmma verify kernel, and a benchmark correction

**Read this first. The Step 1 ms/token numbers in sections 1 and 2B below are inflated.** The prompt-lookup /
Token Recycling tables (`tr_next`, `bi_next`, `tri_next`) learn online from verified tokens, and `rewind_to` did not
reset them. The benches re-generate the same 256 tokens once per arm, so every hierarchical arm after the first
drafted from the earlier arms' text. Outputs stayed lossless (`match=True`); only tpv and ms/token were optimistic.
Chain arms do not read the tables and are unaffected. Fix: `rewind_to(..., reset_lookup=True)` restores the tables
saved at the last `index_prompt()`. `bench_step1.py` / `bench_e2e.py` now pass it. Test:
`test_rewind_reset_lookup_makes_arms_independent_cpu`. On the tiny model, a repeated arm without the reset needs 4
rounds instead of 6. Real chat (`FastSpecChat`, the facts eval) keeps learning across turns, which is legitimate.

### 0A. 1M accuracy gate: PASSED (job `11614979`, `facts_1m_fastspec_v8_g7_d2.json`)

`--decoder fastspec`, `read_kernel=cuda tile_mode=v8`, gamma 7, n_dfwd 2, 25 prompts + 10 long.

| Run | Needle | Facts | Long | ms/tok facts | ms/tok long |
|---|---:|---:|---:|---:|---:|
| **fastspec v8 g7_d2** | **19/25** | **92/100** | **4/10** | **13.75** (tpv 6.61) | **14.54** (tpv 3.29) |
| turbo4u_fir (baseline) | 19/25 | 92/100 | 3/10 | — | — |
| turbo4u_plainnew | 19/25 | 91/100 | 3/10 | 31.04 | 24.85 |
| turbo4u_selfspec_g2 | 19/25 | 91/100 | 3/10 | 24.54 | 17.34 |

Per-item vs `turbo4u_fir`:
- idx 9 loses fact 4 (4 → 3).
- idx 21 gains fact 4 (3 → 4).
- long idx 11 becomes correct.
- Everything else has the same score. Outputs differ in text on idx 29 and on most long answers, as expected from a different attention kernel.

Vs `plainnew` / `selfspec_g2`:
- the same idx 9 / 21 / long 11 changes;
- idx 24 gains fact 3 (3 → 4).

### 0B. Step 2: `wg_read.py`, a single-pass sm_90a wgmma verify kernel (`read_kernel="wg"`)

How the kernel works:
- One pass over the 4-bit cache serves all 64 query rows: T ≤ 16 tokens × G = 4.
- Codes go global → registers. They are unpacked exactly to FP16 (c − 7.5) with lop3 + hfma2, then stored to 128B-swizzled SMEM tiles.
- S = Q·Kᵀ runs as 8 × `wgmma m64n64k16` with Q from registers. O += P·V runs as 4 × `wgmma m64n128k16` with V MN-major.
- Online softmax runs in the log2 domain. Harvest, LSE and the tree (`anc`) mask match `fast_read`'s contract.
- Rows are invariant by construction: the split plan depends only on capacity and SM count.

Tests:
- `tests/test_exp31_wg_read.py` (5 tests): FP32 reference, strict row equality T = 1..16 vs every prefix, tree / harvest / LSE.
- `tests/test_exp31_fast_spec.py::test_fast_spec_bit_identical_cuda_read_kernels[cuda|wg]`: end-to-end spec == plain up to gamma 15 + hier.

Per-layer attention at 1M (µs, `bench_wg.py`; logs in `experiments/exp_31_fast_spec/results/wg_dev/`):

| Kernel | T=1 | T=4 | T=8 | T=12 | T=16 |
|---|---:|---:|---:|---:|---:|
| `fast_read` v8 (mma.sync) | 443.6 | 453.1 | 789.7 | 1154.7 | 1524.9 |
| **wg v0** (1 WG / CTA, 2 CTAs/SM; the integrated one) | **736.9** | ≈740 | ≈742 | ≈743 | **744.5** |

Variants tried (all pass the 5 tests):

| Variant | Result at 1M | 128K | Notes |
|---|---|---|---|
| v1 first build | 985 µs | 151.5 µs | |
| static register slots | 832 µs | | |
| raw-ushort norms | 742 µs | | |
| warp-specialized, 1 producer + 2 consumer WGs | 981 µs | | producer-bound: barrier 3.22 and long-scoreboard 1.29 stalls/issue |
| warp-specialized, 2 producers + 2 consumers | 920 µs | | |
| … + Q in SMEM (`WG_READ_VARIANT=2`) | 784–803 µs | 126–133 µs | ptxas: consumer capped at 128 regs, stack + serialized wgmma |

The target was ≈ 450 µs. Measured is 737–745 µs: flat in T, but latency-bound at 2 warps/scheduler. The unpack
(~16 warp-instr/key) and the 64-row softmax (~15/key) are both on the critical path.

Whole-forward verify cost vs T (ms, CUDA graph, mean of 2 prompts; jobs `11633947` v8, `11632322` wg):

| Context | v8 plain (T=1) | v8 T=8 | v8 T=12 | wg plain (T=1) | wg T=8 | wg T=12 | wg T=16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128K | 6.76 | 9.50 | 11.59 | 7.85 | 8.54 | 8.60 | 8.68 |
| 512K | 11.60 | 18.94 | 25.30 | 16.41 | 17.82 | 17.88 | 17.88 |
| 1M | 18.25 | 31.45 | 43.18 | 27.86 | 30.39 | 30.34 | 30.36 |

Draft step: 5.34–5.39 ms at every length.

### 0C. Honest end-to-end ms/token (lookup reset per arm; 2 prompts per length; every arm `match=True`)

> **INVALIDATED (state leak, section 000A).** "Honest" here only reset the lookup tables; the draft-slot and capture leaks remained.

Baselines are per length: stock StaticDecoder 11.7 / 23.8 / 40.6 ms, exp 25 9.9 / 13.5 / 17.0 ms.

| Context | v8 plain | **best v8 spec** | wg plain | **best wg spec** | wg vs stock | wg vs exp 25 |
|---|---:|---|---:|---|---:|---:|
| 128K | 7.05 | **5.79** (hier g11_d3, tpv 5.65) | 8.21 | 5.93 (hier g11_d4, tpv 6.08) | 1.97× | 1.67× |
| 512K | 12.03 | 9.43 (hier g7_d2, tpv 3.49) | 16.69 | **8.31** (hier g11_d3, tpv 4.65) | 2.86× | 1.62× |
| 1M | 18.55 | 13.18 (hier g7_d2, tpv 3.76) | 28.17 | **9.79** (hier g11_d4, tpv 5.92) | 4.15× | 1.74× |

More wg detail:
- At 1M, hier g15_d5 = 10.13 (tpv 6.56).
- Chain arms are worse everywhere (each needs gamma draft forwards).

Pick the kernel by length: wg wins from 512K up, and v8 is slightly better at 128K. Either way, plain and verify
must use the same kernel for losslessness.

### 0D. Where the draft step's 5.4 ms goes (`prof_draft.py`, 32K, eager)

| Part | µs |
|---|---:|
| FP8 linears (`_fused_lin` + `gate_up`), ~7.5 GB at ~2 TB/s | 3,793 |
| `ws_attend` glue: fp32 cutlass sgemms (q / o rotation), splitK reduce, dtype copies | ~690 |
| `_ws_partial` | 407 |
| `quant_write`, `rms`, `rope`, `combine`, `merge_lse` | ~470 |

`wg_read`'s fused prep/merge kernels do the same rotations in 234 µs.

### 0E. Next steps, in order of payoff at 1M (hier g11_d4: 4 drafts × ~5.4 ms + verify 30.4 ms per round)

1. **Cheaper draft (Step 3).**
   - INT4 AWQ drafter (exp 26: 94% top-1, about half the weight bytes): −1.9 ms per draft forward.
   - Fuse the `ws_attend` rotation glue: −0.45 ms.
   - Draft goes to ≈ 3.0 ms, projected ≈ 7.2 ms/token at 1M. Exp 26 INT4 acceptance has to be re-measured with the working-set attention.
2. **wg kernel 737 → ~450 µs.**
   - Verify16 would drop to ≈ 21 ms; with step 1 done, ≈ 5.6 ms/token.
   - Avenues: (a) Marlin-style unpack (9 instead of 11 instructions per 8 values); (b) intra-warpgroup overlap of S(j+1) with softmax(j), FA3-style; (c) the warp-specialized layout once the consumer fits ≤ 168 regs without serialization.
3. **Tree verify (Step 4).** The flat wg cost makes 16-node trees free relative to chains of 8.

---

## 1. Current State of Steps 1 / 2 / 3

| Step | Status | Summary |
|---|---|---|
| **Step 1: Combine `FastSpecDecoder` with `fast_read.py` (CUDA mma)** | **COMPLETE & MEASURED on H100** | Extended `fast_read.py` (`v11b`) with `UM=2`, `MT=2 UM=2`, `coop`, `coop2`, 64-bit tree ancestor masks (`anc`), 4-stage buffered block-max harvesting (`harvest`, `blk_max`), and log2 LSE (`return_lse`). Wired into `FastSpecDecoder(read_kernel="cuda")` plus fused Triton `combine_residual_tail` (4.8× faster, saves ~1.7 ms/draft) and chunked 16-token row-invariant `extend()`. All 42 CUDA tests pass (incl. all 20 original `tests/test_exp25_fast_read.py`). Measured at 128K / 512K / 1M (`match=True` on every arm/prompt): **4.01 ms/tok at 128K**, **5.90 ms/tok at 512K**, **10.04–10.07 ms/tok mean at 1M** (**8.56–8.71 ms/tok** on 1M prompt 1), 100% bit-identical to its own plain step. |
| **Step 2: Full 25-prompt 1M facts accuracy gate (`eval_facts.py`)** | **WIRED & UNIT-TESTED; NOT YET RUN ON FIR** | Wired `--decoder fastspec` / `--decoder fastspec-plain` + `FastSpecChat` into `experiments/exp_21_kascade/eval_facts.py` (records `decode_summary`, `decode_summary_facts`, `decode_summary_long`), verified by `test_eval_facts_fastspecchat_cpu` and CUDA 25-token chunked `extend()` bit-identity test. Sbatch `experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch` is ready to sync & submit (defaults updated to `GAMMA=7 N_DFWD=2 TILE_MODE=v8`). |
| **Step 3: INT4 / Trained Drafter + Tree Verify** | **NOT STARTED** | Deferred until Step 2 accuracy gate is reported. Note: parent confirmed lightweight single-GPU training is now allowed — a long-context-trained lightweight drafter (or INT4 AWQ W4A16 drafter from `exp_26_int4_draft`) can cut draft time from 5.36 ms → ~1.5–2.2 ms, projecting ~6–7 ms/tok at 1M lossless. |

---

## 2. Latest Measured Numbers (Fir H100 80GB HBM3, Nemotron-8B-UltraLong-1M, FP8 weights, 4-bit TurboKV)

All Fir results and logs are archived locally in `experiments/exp_31_fast_spec/results/`.

### 2A. Per-Layer Attention Microbenchmark (Job `11612112`, `exp31_step1_v8_aligned_11612112.json`)

Cache size at 1M (`N = 1,048,576`, 8 KV heads, `d = 128`): **1107.3 MB/layer** (35.4 GB across 32 layers).

| Context | `T` | `v8` (µs) | `v8 + harv + lse` (µs) | `coop` (0-spill) (µs) | `coop2` (0-spill) (µs) | `triton_rb64` (+harv+lse) (µs) | Peak GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 1 | **88.3** | **94.6** | 158.5 | 187.3 | 212.1 | 1568 |
| 128K | 4 | **91.8** | — | 157.4 | 190.0 | — | 1508 |
| 128K | 8 | **147.3** | — | 185.2 | 206.1 | — | 940 |
| 128K | 12 | 205.1 | — | **192.9** | 259.9 | — | 718 |
| 128K | 13 | 261.7 | 288.5 | **207.0** (harv 230.1) | 274.9 (harv 294.1) | 220.6 | 669 |
| 128K | 16 | 271.5 | 296.4 | **212.7** (harv 236.2) | 284.9 (harv 304.0) | 219.6 | 651 |
| **512K** | 1 | **239.0** | **259.0** | 532.1 | 599.5 | 570.6 | 2317 |
| 512K | 4 | **245.6** | — | 536.5 | 609.1 | — | 2254 |
| 512K | 8 | **423.4** | — | 622.9 | 644.1 | — | 1308 |
| 512K | 12 | **615.0** | — | 642.9 | 818.2 | — | 900 |
| 512K | 13 | 802.6 | 876.5 | 683.0 (harv 749.1) | 826.9 (harv 882.9) | **568.6** | 811 |
| 512K | 16 | 788.4 | 860.1 | 666.9 (harv 753.0) | 834.2 (harv 891.0) | **568.8** | 830 |
| **1M** | 1 | **442.1** | **467.7** | 1029.4 (harv 1215.9) | 1148.3 (harv 1247.4) | 1073.8 | **2505** |
| 1M | 4 | **449.3** | — | 1016.2 | 1127.0 | — | **2465** |
| 1M | 5 | **759.1** | — | 1161.1 | 1175.4 | — | 1459 |
| 1M | 8 | **762.6** | — | 1157.9 | 1179.7 | — | 1452 |
| 1M | 12 | **1113.9** | — | 1195.9 | 1500.4 | — | 994 |
| 1M | 13 | 1461.2 | 1597.5 | 1292.5 (harv 1449.1) | 1557.7 (harv 1665.4) | **1054.4** | 857 |
| 1M | 16 | 1471.1 | 1607.7 | 1293.6 (harv 1453.8) | 1566.8 (harv 1675.0) | **1055.7** | 856 |

- **Fused Triton `combine_residual_tail`** (Job `11612112`): `T=1`: **67.19 → 14.63 µs** (4.6×), `T=4`: **68.05 → 14.10 µs** (4.8×), saving **~1.7 ms/draft step** (draft step dropped from `5.88 ms` → **`5.36 ms`**).
- **4-stage buffered harvest in `v8`** (`hbuf[UM][4]`): cut `v8` `T=13` harvest+lse overhead at 1M from `+211 µs` (`1462 → 1673 µs` in Job `11610281`) down to `+136 µs` (`1461 → 1598 µs` in Job `11612112`).

### 2B. End-to-End 128K / 512K / 1M Results — Tile-Aligned `FastSpecDecoder(read_kernel="cuda", tile_mode="v8")` (Job `11612112`)

> **INVALIDATED** (lookup tables not reset between arms, plus the 000A leaks).

Mean over 2 exp 25 doc prompts, 256 new tokens each. **Every arm verified `match=True` (100% bit-identical to its own plain step).**

| Length | Plain (`v8`) | Best Spec Arm | Spec ms/tok (p0 / p1) | Mean `tpv` | vs Own Plain | vs Exp 25 | vs Stock (per-length: 11.7 / 23.8 / 40.6) | Match |
|---:|---:|---|---:|---:|---:|---:|---:|:---:|
| **128K** | **7.05 ms/tok** (exp 25: 9.9) | `A2_hier_g7_d2_k4` | **4.01** (4.08 / 3.94) | 5.95 | **1.76×** | **2.47×** | **2.92×** | **True** |
| **512K** | **11.98 ms/tok** (exp 25: 16.8) | `A2_hier_g7_d2_k4` | **5.90** (5.80 / 6.00) | 5.72 | **2.03×** | **2.29×** | **4.03×** | **True** |
| **1M** | **18.44 ms/tok** (exp 25: 25.8) | `A2_hier_g3_d2_k4` | **10.04** (10.15 / 9.93) | 3.47 | **1.84×** | **1.69×** | **4.04×** | **True** |
| **1M** | **18.44 ms/tok** | `A2_hier_g7_d2_k4` | **10.07** (11.44 / 8.71) | 5.11 | **1.83×** | **1.69×** | **4.03×** | **True** |
| **1M** | **18.44 ms/tok** | `A2_hier_g11_d3_k4` | **10.70** (12.83 / **8.56**) | 6.50 | **1.72×** | **1.59×** | **3.79×** | **True** |

Per-component CUDA-graph timings (`parts` in Job `11612112`):
- **128K**: `plain=6.81 ms`, `draft=5.39 ms`, `verify4=7.48 ms`, `verify8=9.50 ms`, `verify12=11.47 ms`
- **512K**: `plain=11.61 ms`, `draft=5.36 ms`, `verify4=12.62 ms`, `verify8=18.93 ms`, `verify12=25.09 ms`
- **1M**: `plain=18.24 ms`, `draft=5.36 ms`, `verify4=19.54 ms`, `verify8=31.47 ms`, `verify12=43.07 ms`

### 2C. Earlier Archived Runs (for comparison)
- **Job `11602294`** (`exp31_step1_um2_11602294.json`): `tile_mode="um2"` with unaligned `gammas=[4, 8, 12, 15]` (`T=5, 9, 13, 16` — hit the `4k+1` tile-boundary cliff on every gamma!): 128K best `5.56 ms`, 512K best `8.92 ms`, 1M best `12.87 ms` (`A2_hier_g12_d4`).
- **Job `11610281`** (`exp31_micro_coop2_11610281.log`): full microbench comparing `v8`, `coop` (`MINB=2`, 0 spills), `coop2` (`NWK=2, MT=4`, 0 spills), and `triton_rb64`; 42/42 tests passed.
- **Job `11591639`** (`exp31_e2e_1m_final.json`): Triton `multi_row_verify` (`rb=64`) baseline: 1M `A2_hier_g12_d4` = `11.01 / 11.48 ms/tok` (prior `10.64 ms/tok` in Job `11588459`), paired no-tail ablation (`4.72 → 6.71 tpv`), and 5-prompt `facts_1m` pilot (`17/20 == 17/20`, `20/20` exact text match, `10.01 tpv`, `15.77 ms/tok`).
- **Job `11583152`** (`exp31_probe.json`): Prototype B head-sparse probes — ruled out training-free head-sparse KV for 1M facts (0–4/12 vs 10/12 dense).

---

## 3. Kernel Variants, Flags, and Hardware Diagnosis

In `experiments/exp_25_self_spec/fast_read.py` (`bb_fast_read_v11b_sm90_b3_k1`):
- `fast_causal_decode(..., anc=None, harvest=False, blk_max=None, return_lse=False, tile_mode="auto")`
- Available `tile_mode` values (all row-invariant within each mode):
  1. **`"v8"` (DEFAULT for `"auto"` — BEST OVERALL)**: original 4-warp key-split (`NWK=4, MT=1, UM=1, MINB=3`, 168 regs, 0 spills, 3 CTAs/SM = 12 warps/SM) extended with `TREE` (`anc`), 4-stage buffered `HARVEST` (`blk_max`), and `return_lse`. Runs at **442 µs (2.50 TB/s)** for `T=1..4`, **763 µs** for `T=5..8`, **1114 µs** for `T=9..12`. Strictly fastest up to `T <= 12` because 3 CTAs/SM overlap `cp.async` with zero intra-stage `__syncthreads()`.
  2. **`"um2"`**: 2 m-tiles/warp (`MT=1, UM=2`, Q in SMEM, shared K/V unpack). Spills 88B/stage at 255 regs; only ~2% faster than `v8` at `T=8/16`, slower at `T=12`.
  3. **`"mt2_um2"`**: 8 warps (`MT=2, UM=2`), 1 CTA/SM, 64B spills; slower than `um2` and `v8`.
  4. **`"coop"`**: 4-warp cooperative 4-bit→FP16 SMEM unpack (`sKF16`/`sVF16` swizzled, 0 bank conflicts, `ldmatrix.x4` + `ldmatrix.x4.trans`, 0 `prmt`, 0 SMEM combine, `MINB=2`, 219–236 regs, 0 spills, 2 CTAs/SM). Flat scaling (`1029 µs` at `T=1` → `1294 µs` at `T=16`), beats `v8` at `T=13..16` (`1293 vs 1471 µs`, and beats `triton_rb64` at 128K `207 vs 221 µs`), but loses to `v8` at `T <= 12` and to `triton_rb64` (`1055 µs`) at 1M `T=13..16` because 8 intra-stage `__syncthreads()` per 128 keys stall `cp.async` overlap across 2 CTAs/SM.
  5. **`"coop2"`**: 8-warp (`NWK=2, MT=4`, 64-key unpack, 215–231 regs, 0 spills, 1 CTA/SM). Only 1 CTA/SM -> every `__syncthreads()` stalls the SM; slower than `coop`.
- **Key algorithmic insight (tile alignment)**: With GQA `G=4`, each 16-row MMA tile holds exactly **4 tokens**. `v8` costs 1 tile for `T <= 4` (`gamma <= 3`), 2 tiles for `T <= 8` (`gamma <= 7`), 3 tiles for `T <= 12` (`gamma <= 11`). Choosing **`gamma = 3` (`T=4`)** or **`gamma = 7` (`T=8`)** avoids the `4k+1` tile-boundary cliff and gives the best speed at every context length!
- **Why `triton_rb64` (`multi_row_verify` in `verify_kernel.py`) is still 1054 µs at 1M `T=13..16`**: Triton uses Hopper `wgmma` / async warp-group matmul over `BLOCK_N=128` with zero intra-stage sync stalls. If a future step wants `T=13..16` (`gamma=12..15`) at 1M faster than `v8`, either use `read_kernel="triton"` (which is already wired in `FastSpecDecoder`!) or write a true Hopper `wgmma.mma_async` (SM90) kernel for `T=16`.

### `FastSpecDecoder` & `eval_facts.py` Flags
- `FastSpecDecoder(..., read_kernel="cuda"|"triton", tile_mode="auto"|"v8"|"um2"|"mt2_um2"|"coop"|"coop2")`
- `eval_facts.py`: `--decoder {static,selfspec,plain-new,fastspec,fastspec-plain}`, `--gamma`, `--n-dfwd`, `--hier-k`, `--k-ws`, `--read-kernel`, `--tile-mode`.

---

## 4. Files Changed or Created

### Modified existing files (keep untouched edits from other agents intact!)
- `experiments/exp_25_self_spec/fast_read.py` — extended with `UM=2`, `MT=2 UM=2`, `coop`, `coop2`, `anc` tree masks, 4-stage buffered `harvest`/`blk_max`, `return_lse`. Default `tile_mode="auto"` -> `"v8"`. All 20 `tests/test_exp25_fast_read.py` pass.
- `experiments/exp_21_kascade/eval_facts.py` — added `FastSpecChat`, `--decoder fastspec` / `fastspec-plain`, CLI flags (`--n-dfwd`, `--hier-k`, `--k-ws`, `--read-kernel`, `--tile-mode`), and separate `decode_summary_facts` / `decode_summary_long`.

### New files created by Exp 31
- `experiments/exp_31_fast_spec/__init__.py`
- `experiments/exp_31_fast_spec/verify_kernel.py` — Triton `multi_row_verify`, `ws_attend`, `head_selective_attend`, `split_head_ids`, `compute_residual_tail`, fused Triton `combine_residual_tail`. (**Note:** `exp_32_trained_sparse` may import `head_selective_attend` and `ws_attend`; preserve their signatures.)
- `experiments/exp_31_fast_spec/fused_rows.py` — Row-invariant `TP=16` fused FP8 linears (`w_qkv`, `fused_gate_up_silu`, `fused_rope_split`, `fused_quant_write`).
- `experiments/exp_31_fast_spec/fast_spec.py` — `FastSpecDecoder` (supports `read_kernel="cuda"|"triton"`, chunked 16-token row-invariant `extend()`, GPU 1M prompt-lookup + Token Recycling hierarchical drafting, verify-harvested WS + 1-vector residual tail).
- `experiments/exp_31_fast_spec/bench_kernels_and_probes.py`
- `experiments/exp_31_fast_spec/bench_e2e.py`
- `experiments/exp_31_fast_spec/bench_step1.py`
- `experiments/exp_31_fast_spec/HANDOFF.md` (this file)
- `tests/test_exp31_kernels.py`
- `tests/test_exp31_fast_spec.py`
- `tests/test_exp31_fast_read.py` — covers `v8`/`um2`/`coop`/`coop2` bit-identity, harvest, LSE, residual tail, tree masks, `FastSpecDecoder(read_kernel="cuda")` bit-exactness, 25-token chunked `extend()` vs 1-token plain steps, and `FastSpecChat` CPU test.
- `experiments/exp_31_fast_spec/scripts/exp31_probe.sbatch`, `experiments/exp_31_fast_spec/scripts/exp31_e2e.sbatch`, `experiments/exp_31_fast_spec/scripts/exp31_step1.sbatch`, `experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch`
- `experiments/exp_31_fast_spec/results/*` — all archived JSONs and logs from Jobs `11583152`, `11588459`, `11591639`, `11602294`, `11610281`, `11612112`.

---

## 5. Tests and Current Status

Last full CUDA run: **Job `11612112` on Fir H100** (`experiments/exp_31_fast_spec/results/exp31_step1_v8_aligned_11612112.log`):
```
python -m pytest -v tests/test_exp25_fast_read.py tests/test_exp31_fast_read.py tests/test_exp31_kernels.py tests/test_exp31_fast_spec.py
================== 42 passed, 1 warning in 247.92s (0:04:07) ===================
```
- `tests/test_exp25_fast_read.py`: **20/20 PASSED**
- `tests/test_exp31_fast_read.py`: **13/13 PASSED** (incl. `test_eval_facts_fastspecchat_cpu` and 25-token chunked `extend()`)
- `tests/test_exp31_kernels.py`: **7/7 PASSED**
- `tests/test_exp31_fast_spec.py`: **2/2 PASSED**

---

## 6. Fir Jobs Currently Running

Checked at 2026-12-18 15:28 MST (`squeue -u dwjj`):
- **0 of our (`exp31`) jobs running.** (`11612112` completed cleanly and is archived.)
- **1 job from the other agent (`exp32`):** `11614083` (`exp32-facts`, running on `fc10515`, `TIME_LEFT 1:57:51`). **DO NOT TOUCH OR CANCEL IT.** Remember our Fir quota is at most 2 of our own jobs at a time.

---

## 7. Known Bugs / Gotchas

1. **`eval_facts.py` `--gamma` default is `2`**: When calling `--decoder fastspec`, ALWAYS pass `--gamma 7 --n-dfwd 2 --hier-k 4` (or `--gamma 3 --n-dfwd 2 --hier-k 4`). `experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch` already sets `GAMMA=7 N_DFWD=2 HIER_K=4 K_WS=16 READ_KERNEL=cuda TILE_MODE=v8`.
2. **Sync `eval_facts.py` and `exp31_facts_1m.sbatch` to Fir before submitting Step 2**: `exp31_facts_1m.sbatch` has NOT been synced to Fir yet (`fast_read.py` v11b, `eval_facts.py`, and `exp_31_fast_spec` ARE synced, except `experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch` and any new edits).
3. **`fast_read.py` build time**: First compile of `bb_fast_read_v11b` on Fir is already cached in `/home/dwjj/.cache/torch_extensions/py312_cu132/bb_fast_read_v11b_sm90_b3_k1/`. Avoid changing `fast_read.py` before Step 2 so Step 2 starts immediately with zero nvcc wait!
4. **Baselines for Step 2 per-item diff** (already in `experiments/exp_21_kascade/results/phase5/`):
   - `facts_1m_turbo4u_fir.json`: needle **19/25**, facts **92/100**, long **3/10** (old StaticDecoder)
   - `facts_1m_turbo4u_plainnew_fir.json`: needle **19/25**, facts **91/100**, long **3/10** | facts `31.04 ms/tok`, long `24.85 ms/tok`, overall `27.95 ms/tok`
   - `facts_1m_turbo4u_selfspec_g2_fir.json`: needle **19/25**, facts **91/100**, long **3/10** | facts `24.54 ms/tok`, long `17.34 ms/tok`, overall `20.95 ms/tok` (2.80 tpv)
5. **Prebuilt 1M prompts on Fir**: `/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_5_25_10.pt` already exists (no `--build-only` needed).

---

## 8. Precise Next Steps (with Commands)

### Immediate Step 2: Run the Full 25-Prompt 1M Accuracy Gate + `long_n=10`
1. Sync `experiments/exp_21_kascade/eval_facts.py` and `experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch` to Fir and submit (expect ~45–60 min on H100, well inside the 2h limit):
   ```bash
   COPYFILE_DISABLE=1 tar -czf - experiments/exp_21_kascade/eval_facts.py experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch \
     | ssh -o BatchMode=yes fir 'tar -xzf - -C /scratch/dwjj/utmist-bigger-bird && cd /scratch/dwjj/utmist-bigger-bird && sbatch --job-name=exp31-facts1m experiments/exp_31_fast_spec/scripts/exp31_facts_1m.sbatch'
   ```
   *(Optional second arm in parallel if desired: `GAMMA=3 N_DFWD=2` to compare `verify4=19.5 ms` vs `verify8=31.5 ms` on short 32-token fact answers!)*
2. When complete, archive the JSON and log from Fir into `experiments/exp_31_fast_spec/results/`:
   ```bash
   scp fir:/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/facts_1m_fastspec_v8_g7_d2.json experiments/exp_31_fast_spec/results/
   scp fir:/scratch/dwjj/logs/exp31-facts1m-<JOBID>.out experiments/exp_31_fast_spec/results/
   ```
3. Run per-item diff against `facts_1m_turbo4u_fir.json` (92/100) and `facts_1m_turbo4u_plainnew_fir.json` (91/100) and report Step 1 + Step 2 to the coordinating agent (do NOT proceed to Step 3 until the parent decides):
   - Include: 128K/512K/1M ms/tok table with `match` flags (from Job `11612112`), full 25-prompt facts/needle/long accuracy + per-item diffs + ms/tok on facts & long, Fir job IDs, real pytest output, projected vs measured breakdown, and recommendation for Step 3.

### Recommended Step 3 Proposal (after Step 2 report)
Right now at 1M (`A2_hier_g7_d2`, `10.07 ms/tok`), the round budget is `2 × 5.36 ms (draft) + 31.5 ms (verify8) = 42.2 ms / 5.11 tpv`. Two high-leverage Step 3 paths (both 100% lossless via `fast_read` verify!):
1. **INT4 AWQ Drafter (`exp_26_int4_draft`) + confidence-branched tree verify** (uses `fast_read`'s already-tested `anc` tree mask!): cuts draft from `5.36 ms → ~2.1 ms` and raises `tpv` from `5.1 → 6.5–7.5` -> projected **~5.5–6.5 ms/tok at 1M** (lossless!).
2. **Trained long-context lightweight drafter** (now allowed! e.g. small 1B/2-4 layer EAGLE/MTP or pruned Nemotron draft head trained with long-context WS+tail features): cuts draft to **~0.8–1.5 ms** -> with tree verify of 8–16 tokens (`verify8 = 31.5 ms` or Hopper `wgmma` `verify16 ≈ 22 ms`), projected **~3.5–5.0 ms/tok at 1M** (8–11× vs stock, 100% bit-identical lossless!).

---

## wg_read_v2 (Claude, 2026-12-19): software-pipelined wgmma verify read; Neon's port replaced

Owner of this section: the wg_read_v2 kernel agent (took over from Neon). Files: `wg_read_v2.py`,
`tests/test_exp31_wg_read_v2.py`, `bigger_bird/runtime/fir/wgv2_bench.sbatch`, `bigger_bird/runtime/fir/wgv2_devserver.sbatch`.
`neon_wgv2_all.sbatch` is obsolete (it calls Neon's removed `WG_V2_MODE` / `pack_v` / `v_permuted` API).
Neon's code is archived on Fir at `/scratch/dwjj/wgv2dev/archive/neon_wg_read_v2.py` (+ `neon_test_*.py`).

**Target missed.** Goal was ≤ 480 µs/layer at 1M, T = 16 (≥ 2.3 TB/s). Best is the FAST build at ~670 µs
(1.65 TB/s). The exact build is bit-identical to `wg_read` and is ~12% faster at T ≤ 4 but at parity at T = 16.

### Interface (integration)

- `wg_causal_decode(q, kc, kn, vc, vn, codebook, rot, *, scale, length, anc=None, harvest=False, blk_max=None,
  return_lse=False, tile_mode=None, paths=None)`: same signature, `PATHS_LEN`, `paths_from_parents`, `plan` and split
  merge as `wg_read`. `read_kernel="wg2"` in `fast_spec.py` loads it unchanged.
- **V write path: no change.** The kernel reads the raw TurboKV layout (`KC`/`VC` uint8 `[hk, cap, 64]`, `KN`/`VN`
  fp16 `[hk, cap]`), exactly what the existing writers produce. Neon's `v_permuted` kwarg, `pack_v` and
  `write_v_perm_tokens` are gone; no V permutation exists any more.
- Build is chosen by env **at first call** (each flag set is its own extension):
  - `WG_V2_FAST=0` (default, exact): per-row arithmetic identical to `wg_read`. Outputs and LSE are
    **bit-identical to `wg_read`** (asserted in tests for plain, tree+harvest+LSE, PATHS+harvest+LSE, and
    1M T = 1..16 by `check`). So `read_kernel="wg2"` with the default build needs **no new facts gate**: the
    section 00H gate on `wg_read` covers it.
  - `WG_V2_FAST=1`: FA4-style softmax (stale running max, per-row overflow check with exact-max recompute of the
    tile, `p = ex2(fma(s, k, -m))`, V norm folded into the V tile). Still row invariant for T = 1..16 and within
    the reference tolerance (tests), but |d| ≈ 2e-6 vs `wg_read`, so it **needs a 1M facts gate** before use.
  - Dev only: `WG_V2_LAZY`, `WG_V2_ROWSKIP` (default 1, exact), `WG_V2_ONLY_PLAIN`, `WG_V2_WAVES`, `WG_V2_VERBOSE`.
- CLI: `python -m experiments.exp_31_fast_spec.wg_read_v2 bench --arms old v8 new fast` (interleaved timing;
  `new` = exact build, `fast` = FAST build) and `... check` (bit-equality vs `wg_read`).

### Design

- One warpgroup per (split, KV head); 64 rows (T × G padded) × 64 keys per step, 255 regs, 2 CTAs/SM.
- FA3-style overlap: rescale O → issue S_{j+1} → issue O += P_j V_j → unpack K_{j+2} / V_{j+1} into SMEM under
  both GEMMs → wait S → softmax_{j+1} under O_j → wait O → pack → one barrier.
- 2 K + 2 V FP16 tiles in SMEM (67.6 KB per CTA). Codes are register-prefetched; norm loads are predicated PTX.
- No wgmma serialisation warnings (C7513 / C7515 / C7519); no spills in the exact build.
- Padding warps (16 rows all ≥ T·G) skip the softmax.

### Results (synthetic 4-bit KV, hk = 8, H100, µs/layer, TB/s = hk·N·132 B / t)

Dev-server job `11713505`, two full interleaved reps (5 runs × 20 iters per arm each). Both reps agree within
±1% except 1M T ≥ 12, where power capping (672 W, throttle reason 0x4) adds ±20–50 µs noise to every arm. Rep 1 shown.
JSONs: `fir:/scratch/dwjj/logs/wgv2_bench_dev11713505_r{1,2}.json`.
Independent job `11715168` (`bigger_bird/runtime/fir/wgv2_bench.sbatch`, 3 more reps, JSONs `wgv2_bench_11715168_r{1,2,3}.json`)
reproduces every cell within ±2% except 1M T = 12 (power-cap noise):

| 1M (job `11715168`, reps 1 / 2 / 3) | old wg | v8 | v2 exact | v2 FAST |
|---|---|---|---|---|
| T = 1 | 747 / 748 / 746 | 446 / 447 / 446 | 657 / 659 / 657 | 611 / 613 / 611 |
| T = 8 | 758 / 761 / 752 | 812 / 811 / 808 | 724 / 726 / 720 | 640 / 642 / 637 |
| T = 16 | 801 / 800 / 799 | 1640 / 1646 / 1645 | 776 / 782 / 776 | 668 / 665 / 671 |


| N | T | old wg | v8 | v2 exact | v2 FAST |
|---|---:|---:|---:|---:|---:|
| 128K | 1 | 115 (1.20) | **89 (1.56)** | 107 (1.30) | 100 (1.38) |
| 128K | 4 | 116 (1.20) | **94 (1.48)** | 107 (1.29) | 100 (1.38) |
| 128K | 8 | 116 (1.19) | 151 (0.92) | 114 (1.21) | **103 (1.34)** |
| 128K | 12 | 118 (1.17) | 210 (0.66) | 118 (1.18) | **105 (1.31)** |
| 128K | 16 | 122 (1.13) | 275 (0.50) | 124 (1.11) | **111 (1.24)** |
| 512K | 1 | 388 (1.43) | **242 (2.29)** | 343 (1.61) | 320 (1.73) |
| 512K | 4 | 389 (1.42) | **249 (2.22)** | 345 (1.61) | 320 (1.73) |
| 512K | 8 | 390 (1.42) | 428 (1.29) | 372 (1.49) | **333 (1.66)** |
| 512K | 12 | 398 (1.39) | 637 (0.87) | 390 (1.42) | **342 (1.62)** |
| 512K | 16 | 409 (1.35) | 861 (0.64) | 419 (1.32) | **359 (1.54)** |
| 1M | 1 | 748 (1.48) | **449 (2.46)** | 658 (1.68) | 612 (1.81) |
| 1M | 4 | 751 (1.48) | **458 (2.42)** | 665 (1.67) | 615 (1.80) |
| 1M | 8 | 762 (1.45) | 816 (1.36) | 732 (1.51) | **645 (1.72)** |
| 1M | 12 | 822 (1.35) | 1293 (0.86) | 788 (1.41) | **684 (1.62)** |
| 1M | 16 | 801 (1.38) | 1642 (0.67) | 783 (1.42) | **668 (1.66)** |

Earlier 1M back-to-back (non-interleaved) runs, jobs `11705251` / `11708062` / `11710617` / `11713505`:
old 737–758 at T = 16, exact 765–784, FAST 674–694; T = 1: old 732–743, exact 647–654, FAST 603–611.

- **Tests** (jobs `11713505` and `11715168`, same result in both): exact build `pytest tests/test_exp31_wg_read_v2.py` 21 passed. FAST build 20 passed,
  1 skipped (the bit-equal-to-`wg_read` test, exact only).
- **ncu, 1M, T = 16, locked clocks:**

  | kernel | time | instructions | issue active | DRAM peak |
  |---|---:|---:|---:|---:|
  | old wg | 720 µs | 304M | 44% | 46% |
  | v2 exact | 733 µs | 316M | 47% | 45% |
  | v2 FAST | 638 µs | 274M | 47% | 52% |

  - All three: 255 regs, grid 528, occupancy limit 2 blocks/SM from both registers and SMEM, 12.5% theoretical
    (8 warps/SM).
  - Exact build: no spills in any of the 6 template variants. FAST: 8 B / 48 B stack in 2 of the 6.
- **Hybrid v8 (T ≤ 4) + v2 (T > 4) is not lossless.** v8 (mma.sync, per-tile max, different reduction order)
  and wgmma kernels give different bits for the same row. Plain T = 1 steps and T = k verifies would then
  disagree, breaking the row invariance that makes verify identical to greedy. Only a kernel pair with identical
  per-row arithmetic could switch, and none exists.
- **Predicted verify saving at 1M (32 layers):**
  - FAST at T = 16: 80–130 µs/layer → **2.6–4.2 ms per verify** (~28 → ~24–25.5 ms), after a facts gate.
  - FAST at T = 8: ~117 µs → ~3.7 ms.
  - Exact at T = 16: ~0 (−20 to +30 µs/layer).
  - Exact at T = 8: ~30 µs → ~1 ms.
  - Exact at T = 1 (plain steps, `wg2` everywhere): ~90 µs → ~2.9 ms per plain token. v8 is still 200 µs faster
    there, but it would break row invariance against a wg verify.

### Why Neon's port was 2–3× slower

- **Operand swap.** Keys sit on M (K / V^T as register A operands, Q^T / P^T from SMEM). With 64 query rows,
  every step then needs:
  - a cross-warp row max through SMEM plus 2–3 `__syncthreads`,
  - P^T stores with a shuffle per element,
  - l / C state in SMEM.
- **No overlap.** `wg_wait<0>` came right after each QK commit.
- **Instruction count.** ncu at 1M, T = 16: Z2 590M and Z4 853M instructions vs 304M for old wg, 126–168 regs,
  DRAM 18–22%.
- **Repacking V on every call.** As a `fast_spec` drop-in, its default mode re-packed V (`pack_v`, 612 µs/layer)
  on every call, because `fast_spec` does not pass `v_permuted`.

### Why v2 stops at ~670 µs (the negative result for 480 µs)

- **Issue-bound.** 2 warps per scheduler (255 regs × 128 threads × 2 CTAs) caps issue efficiency at ~47%.
  - FAST executes ~531 instructions per warp per 64-key step.
  - Of those, the exact 4-bit unpack is ~176 (11 ops per 8 values, for K and V), the softmax is ~150, and
    wgmma / barrier / address / prefetch overhead is ~200.
- **Budget.** 480 µs needs ≤ ~390 instructions per warp-step at this occupancy, or 4 warps per scheduler.
  4 warps per scheduler means ≤ 128 regs, which the 64-row S + 64×128 O accumulators (96 regs) plus prefetch
  registers cannot meet.
- **Tried, kept:**
  - FA3 2-stage pipeline (−8% vs the first port; removed all serialisation)
  - predicated / unpredicated loads (removed a 1.4 / issue long-scoreboard stall: −120 µs)
  - FAST softmax (−90 µs at T = 16)
  - padding-warp skip
- **Tried, dropped:**

  | change | effect |
  |---|---|
  | 3-buffer double-S (v1) | serialised |
  | plan `WAVES` = 1/2/3/4 | ±10 µs |
  | lazy rescale (`WG_V2_LAZY`) | −20 to −45 µs, changes arithmetic, superseded by FAST |
  | Q in SMEM (SS-form S) | +15–30 µs |

- **Untested ideas:**
  - (a) c − 8 unpack with a ones-column correction (−32 instr/warp-step, changes arithmetic)
  - (b) the l row-sum on the tensor core (−30)
  - (c) BN = 32 with 3–4 warpgroups per CTA to raise warps per scheduler
  - (d) a 2-CTA cluster sharing decoded K / V via DSMEM

  (a) + (b) together project to ~600 µs; only (c) / (d) could approach 480.

### wg_read_v2 round 2 (2026-12-19): warp-specialized CTA (`WG_V2_WS`), negative so far

Goal: 668 → ~500 µs at 1M T = 16 by raising warps per scheduler. The default builds (`WG_V2_WS` unset / 0) are kept
as the fallback.

**Design notes on the two approved ideas:**
- **BN = 32 tiles.** These cannot be bit-identical: wg_read's softmax max is per 64-key block. They also double the
  per-step overhead per key.
- **2-CTA cluster sharing decoded K / V via DSMEM.** At T = 16 there is no second consumer of a K / V tile (one
  64-row wgmma covers all rows of a KV head). Sharing therefore only works by splitting S work from O work across
  the two CTAs. That is the warp specialization below, with DSMEM latency added, so it is dominated by the
  intra-CTA version and was not built.

**What was built: `WG_V2_WS`, a warp-specialized CTA.**
- 2 warpgroups, 256 threads, 2 CTAs/SM, so 16 warps/SM.
  - WG0: S wgmma + softmax; P (p · vnorm, FP16) goes to SMEM via `stmatrix`, alpha goes to SMEM.
  - WG1: O += P V (SS-form wgmma) plus all K / V loads and unpack.
- SMEM: 3 K tiles + 2 V tiles + 2 P tiles. One named barrier per step; `setmaxnreg` splits registers between the
  warpgroups.
- The exact build stays **bit-identical to `wg_read`**: `check` at 1M, T = 1/7/16 is bit-equal for out and LSE.

**Results** (1M, synthetic, `ONLY_PLAIN` builds, dev-server job `11721597`, interleaved against `old` and `fast`,
which ran 730–779 and 596–679 µs in the same runs):

| iter | change | T = 1 (exact / FAST) | T = 16 (exact / FAST) | ptxas |
|---|---|---:|---:|---|
| 1 | shared step body for both roles | 3365 / 2467 µs | 4559 / 2784 µs | 128 regs, 744 B stack / 2.4 KB spills, C7511 serialisation |
| 2 | separate role loops, regs 136 / 120 | 985 / 1122 µs | 1063 / 1210 µs | 32–72 B stack, C7514 serialisation |
| 2 | regs 144 / 112 | 1247 / 1341 µs | 1311 / 1384 µs | 64–80 B stack |
| 2 | regs 152 / 104 | 1481 / 1637 µs | 1528 / 1676 µs | 120–136 B stack |

- **Iteration 1.** ptxas allocates the whole kernel at the launch limit (128 regs) when the two roles share one loop
  body. `setmaxnreg` only takes effect per role when the role paths never re-join; this is why CUTLASS splits them.
- **Iteration 2.** Fewer registers for WG1 make it slower, so WG1 (O 64 + code prefetch 32 + addressing) is over
  budget. The C7514 serialisation is most likely those spills: accumulator registers stored to local memory inside
  an open wgmma stage.
- **ncu.** Iteration 1 (job `11721597`): long_scoreboard 11 per issue (spill loads), barrier 11 per issue,
  issue 14%, 593M instructions. An ncu of iteration 2 (`14b_wsprof`) is queued but has not run.
- **Iteration 3 (`WG_V2_WS=2`, written, not yet measured).**
  - Changes: one S accumulator in WG0 (S_{j+1} issued after softmax_j and allowed to run across the barrier), and
    the exact P pack fused into the `stmatrix` store. Together these free about 44 registers for WG1.
  - Queued as `15_ws3` for splits 104/152, 112/144 and 120/136.
- **Stop rule.** Nothing shows a path below ~580 µs by iteration 2, so the stop rule has triggered. Iteration 3's
  output is the last data point.
- **Iteration 3 measured, WS closed** (bundled job `11824977`, 1M, interleaved; plain builds):

  | build | T = 1 | T = 8 | T = 16 | ptxas |
  |---|---:|---:|---:|---|
  | `WG_V2_WS=2:104:152` exact | 675 µs | 704 µs | 810 µs | 128 regs, no spills, bit-equal to `wg_read` (T = 1, 16) |
  | default exact build, same runs | 645 µs | 698 µs | 819 µs | |
  | `WG_V2_WS=2:112:144` exact | not measured: its extension build was still running when the job hit its 30-min limit | | | |

  Iteration 2's ncu (136/120): 996 µs, 348M instructions (exact: 316M), issue 37%, barrier 3.6 and long_scoreboard
  2.8 stalls per issue (4.5M local loads from spills). Iteration 3 removes the spills but only reaches the exact
  build's speed. WS round 2 is closed; the 1-warpgroup builds stay as they are.

### wg_read_v2 `kt`: keys-on-M read, not row-invariant (`WG_V2_KT=1`), 2026-12-19: negative at T = 16

Request: a faster verify read that need not be bit-identical across T (same math, exact softmax over every key).
Bar: ≥ 15% over wg2 FAST in the microbench after the first serious attempt.

**What was built** (`_KT_SRC` in `wg_read_v2.py`; flag `WG_V2_KT=1`, default off; plain causal calls only, so tree /
harvest / PATHS calls run the default build unchanged; defaults and exp31 untouched):
- Operand swap, S^T = K Q^T (wgmma m64nNk16, N = T·G rounded up to 8 / 16 / 32 / 64). Each thread loads its 2 keys'
  16 code bytes with one 128-bit load per key and unpacks them straight into the wgmma A registers (no K tile).
  Q^T is the B operand, permuted by `kt_perm()` to match the register fragments.
- O^T = V^T P^T: V tile as before (A operand, MN-major); P^T written with `stmatrix.trans`.
- Softmax per column with a CTA-wide stale running max. The CTA takes the exact tile max (shuffles + SMEM) only when
  a 2-key partial sum × max V norm exceeds 2^14 or is inf / NaN. p · vnorm is rounded once to FP16, as in the exact
  build. One barrier per step (`bar.red.or` also carries the overflow vote).
- ptxas: kt<8> / kt<16> 168 regs (3 CTAs / SM), kt<32> 242, kt<64> 255; no spills, no wgmma serialisation.

**Tests** (job `11824977`): `tests/test_exp31_wg_read_v2.py` 36 passed (default build + kt accuracy vs reference at
T = 1..16, G = 1 / 2 / 4, peaked queries, fallback for tree / harvest / PATHS). The default build is still
bit-identical to `wg_read` at 1M (T = 1, 16).

**Numerics** (`numerics`, FP64 reference, fp32 queries; max / mean |error|, 1M):

| cell | exact (new) | FAST | kt | v8 |
|---|---|---|---|---|
| T = 1, qs 1 | 1.43e-7 / 3.02e-8 | 1.96e-7 / 4.22e-8 | 1.43e-7 / 3.01e-8 | 1.95e-6 / 5.37e-7 |
| T = 16, qs 1 | 1.70e-7 / 2.99e-8 | 2.38e-7 / 4.30e-8 | 1.72e-7 / 3.07e-8 | 1.93e-6 / 5.37e-7 |
| T = 4, qs 16 | 2.26e-4 / 1.49e-5 | 2.48e-4 / 1.66e-5 | 2.49e-4 / 1.55e-5 | 2.30e-4 / 1.51e-5 |
| T = 16, qs 16 | 3.10e-4 / 1.63e-5 | 3.08e-4 / 1.83e-5 | 3.08e-4 / 1.67e-5 | 3.17e-4 / 1.63e-5 |

kt is at the exact build's level: mean error within +0–4%, max error within ±10% (noise), LSE equal. FAST's mean
error is 10–40% above exact. v8's is ~18× worse at qs 1 at 1M (KFOLD). Full table:
`/scratch/dwjj/logs/wgv2_kt_11824977_numerics.json`.

**Speed** (1M, µs/layer, interleaved, 2 reps, `/scratch/dwjj/logs/wgv2_kt_11824977_bench_r{1,2}.json`):

| T | old (`wg_read`) | v8 | new (exact v2) | FAST v2 | kt | kt vs FAST |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 748–750 | 447 | 646–647 | 611–612 | **424** (2.61 TB/s) | −31% |
| 2 | 747–751 | 450–451 | 651–652 | 613–615 | **424** | −31% |
| 4 | 776–780 | 471–475 | 695–703 | 651–657 | **475–482** | −27% |
| 8 | 804–807 | 843–848 | 743–751 | 660–670 | **609–611** | −8% |
| 16 | 799–808 | 1627–1646 | 766–771 | 677–679 | **804–814** (1.37 TB/s) | **+19% (slower)** |

128K / 512K follow the same pattern (512K T = 1: kt 219 vs FAST 320; T = 16: kt 420 vs FAST 363–369).

**Why T = 16 loses** (ncu, 1M):
- kt<64>: 741 µs, 264M instructions (FAST: 276M), **issue 38.6%** (FAST 47%). Stalls per issue: wait 0.96,
  long_scoreboard 0.84, short_scoreboard 0.57, dispatch 0.52. DRAM 45%, tensor pipe 39%. 255 regs → 8 warps / SM.
- The static hot loop is 531 SASS instructions per 64-key step, the same as FAST: dropping the K tile (8 STS + K
  addressing) and the V-tile HMUL2 is paid back by the per-element vnorm FMUL, the 16-FMNMX overflow check, and ~40
  uniform descriptor ops per step. So kt<64> has FAST's instruction count with worse latency hiding: S_j must finish
  before softmax_j, and only 2 warpgroups per SM cover that.
- kt<8> (T ≤ 2): 405 µs, 186M instructions, issue 50%, DRAM 82%, 3 CTAs / SM. At small N the softmax shrinks with
  N and the kernel is near memory-bound. That is where the gain is.

**Verdict.** Under the stop rule this fails at T = 16, the verify shape: 804–814 µs against FAST's 677–679. It wins
27–31% at T ≤ 4 (plain decode). Cost model at 1M: round 31.0 ms on today's `wg_read` verify, 32 layers, deltas against
`old` in the same runs. kt at T = 16 is +5 µs/layer, so +0.2 ms per verify: 7.80 ms/token at tpv 4, against 7.75
today. FAST is −125 µs/layer, so −4.0 ms: 6.75 ms/token.
Not continued (no PATHS / harvest; text-agreement and facts gates not run).

**If someone continues** (not done):
- T ≤ 4 plain steps: kt<8>/<16> is the fastest read we have (424 µs vs v8 447, FAST 612 at 1M T = 1) at exact-build
  error. It is not row-invariant against the verify path, so it only fits where plain and verify need not agree
  bitwise.
- T = 16 needs more warps per SM, not fewer instructions. kt<64>'s registers are O^T 64 + S^T 32 + K A-fragments 32 +
  code prefetch 32 + per-column m / l / partial 48. The published fix (a TMA producer warp + 2 consumer warpgroups) splits
  batch rows that have their own KV. Here all 64 rows share one KV head, so splitting rows across warpgroups
  duplicates the K unpack, and splitting keys keeps 64 O registers per thread.

**Small-verify-budget check (offline, CPU job `11832551`, 4.5 min): kt closed.** The question was whether kt's cheap
small-T reads pay for the smaller tree.
- **Method.** Re-collected exp 33 dyn_tree traces, with the code unchanged, for the 12 trajectories at 512K / 1M, at
  node budgets 3 / 5 / 7 / 15 (4 / 6 / 8 / 16 verify rows).
  - Draft: fused FP8 round cost (`bench_fused.json`).
  - Verify: exp 33's wg verify bench (`bench_zs.json`) with the `wg_read` read swapped for each kernel's
    same-run µs from `11824977` (T = 6 interpolated).
  - Arm (beam / best-first × fixed / bnb / cost-aware) picked on even_dev, reported on Neon's held-out half
    (arxiv / wiki / pg19).
  - The pipeline reproduces Neon's fused `fixed_k8_D6_T15` exactly (4.658 tpv / 3.961 ms at 512K, 4.486 / 6.852 at
    1M).
- Driver: `/scratch/dwjj/wgv2dev/kt_smallT.py`; output: `/scratch/dwjj/wgv2dev/ktsim/summary.json`.

| held-out, ms/token (tpv) | 512K | 1M |
|---|---:|---:|
| T15 + FAST (16 rows) | **2.896** (6.00) | **5.378** (5.02) |
| T15 + `wg_read` (today) | 3.154 (5.98) | 6.138 (5.06) |
| T7 + kt (8 rows) | 3.324 (4.54) | 5.971 (3.96) |
| T5 + kt (6 rows) | 3.519 (3.92) | 6.061 (3.53) |
| T3 + kt (4 rows) | 4.050 (3.06) | 6.799 (2.81) |
| T7 + FAST | 3.576 (4.50) | 6.407 (3.97) |

> **Corrected with the measured verify (review A3).** This sim used a 25.3 ms T15 + FAST verify at 1M; measured in
> the decoder it is 28.35 ms (+3.05 ms per round), and ~0.4 ms more than the microbench at 512K. Corrected T15 +
> FAST: **~5.99 ms/token at 1M** (a tie with T7 + kt's 5.97, not an 11% win) and ~2.96 at 512K (still 11% ahead of
> T7 + kt). kt stays closed for another reason: it has no PATHS layout, so it cannot verify the drafter's tree.
> The T7 + kt row also comes from microbench µs and may be optimistic in the same way.

The best small-budget kt arm is 11% (1M) to 15% (512K) slower than T15 + FAST (before the correction above). Shrinking the tree costs more
tokens per verify than kt's faster read saves (verify 22.3 ms at T7 + kt against 25.3 ms at T15 + FAST at 1M). **kt
is closed**; the code stays behind `WG_V2_KT` (off) for reference. FAST at T = 16 remains the fast-verify candidate.

### wg_read_v2 `wg3`: 3 CTAs / SM, bulk-copy K / V rings (`WG_V2_WG3=1`), 2026-12-19: negative (stop rule)

Request: a T = 16 (PATHS) 4-bit verify read near bandwidth at 1M, with a write-time KV layout change allowed behind a
flag. Gate 2 stop rule: stop if T = 16 is < 15% faster than FAST after the first serious attempt. **It is ~30%
slower.** Gates 3 (text) and 4 (facts) were not run.

**No layout change.** The existing layout is already bulk-copy friendly: per head, a 64-key block is 4 KB of
contiguous codes (K and V each) and 128 B of contiguous norms. ncu showed FAST is issue-bound (531 SASS per warp per
64-key step, 47% issue, 255 registers, 8 warps / SM), not load-bound, so the lever was occupancy, not placement. No
writer (prefill, decode append, `_kv_compact`, prefill cache) was touched.

**Design** (`_W3_SRC` in wg_read_v2.py; separate extension `bb_wg_read_v2_wg3_1`): the wg2 rows-on-M schedule cut
to <= 168 registers so 3 CTAs (12 warps) fit per SM.
- Q and P are SMEM operands (SS-form wgmma for both GEMMs).
- Raw K codes + both norms and V codes come through 2-stage rings filled by `cp.async.bulk` + mbarrier (one thread
  issues). Blocks holding a key >= L0 (1-2 per head; one virtual iteration per path with PATHS) are filled by
  per-thread loads with remapped slots instead, and masked.
- Single FP16 K / V tiles (SMEM 75.3 KB / CTA, the 3-CTA limit).
- Softmax: stale running max as FAST, but P = FP16(p * vnorm) formed in FP32 as the exact build. A row recomputes
  its block with the exact max when its partial sum times the block's max V norm exceeds 2^15 (or is inf / NaN).
- Plain causal and PATHS; tree-mask (`anc`) and harvest calls fall back to the default build. Needs 16-byte aligned
  norm rows (`cap % 8 == 0`), else it warns and falls back. fast_spec's capacity (`n + max_new + slack`) is
  usually not, so it would rarely engage there; a 144-byte aligned-window variant that removes this is at
  `/scratch/dwjj/wgv2dev/archive/wg_read_v2_normwin_untested.py`, never run on a GPU.
- Correctness detail: each warp's `wgmma.wait_group` covers only its own 16 rows, while every warp's slice reads all
  of the K / V tiles. Overwriting them after a per-warp wait races slower warps, so each step needs a CTA barrier
  after both GEMMs retire, before the unpacks (two barriers per step).

**Job 11841226** (12 min). ptxas: 168 registers, 36 B (plain) / 72 B (PATHS) spills, only in the per-thread
boundary-fill branch; no C75xx. Smoke vs the default build: 1M T = 16 max |d out| 3.8e-6; PATHS call 1.5e-5.
pytest: 25 passed, 1 failed, the large-V-norm overflow test against my guessed 2e-3 relative bound. Job 11842936:
the exact build's error on that input is the same, 5.86e-3 both, so the bound was wrong; the test now compares
against the exact build and passes. Default build still bit-identical to
`wg_read` at 1M T = 1 / 16.

Gate 1, numerics vs FP64 at 1M (max / mean |error|, fp32 queries):

| cell | exact | FAST | wg3 |
|---|---|---|---|
| T=1, qs 1 | 1.43e-7 / 3.02e-8 | 1.96e-7 / 4.22e-8 | 1.43e-7 / 3.01e-8 |
| T=1, qs 16 | 1.42e-4 / 1.39e-5 | 1.38e-4 / 1.51e-5 | 1.42e-4 / 1.40e-5 |
| T=4, qs 16 | 2.26e-4 / 1.49e-5 | 2.48e-4 / 1.66e-5 | 2.23e-4 / 1.52e-5 |
| T=16, qs 1 | 1.70e-7 / 2.99e-8 | 2.38e-7 / 4.30e-8 | 1.67e-7 / 3.07e-8 |
| T=16, qs 16 | 3.10e-4 / 1.63e-5 | 3.08e-4 / 1.83e-5 | 3.10e-4 / 1.65e-5 |

At 1M the wg3 mean error is the exact build's +0..3%. At 128K one cell is above it: T = 1, qs 16, max 3.24e-4 vs
2.78e-4 and mean +6%. Output: `/scratch/dwjj/logs/wgv2_wg3_11841226_numerics.json`.

Gate 2, interleaved bench (µs, mean of 2 reps of 5 runs, same harness and job; arm = build):

| N, T | old (`wg_read`) | exact v2 | FAST v2 | wg3 | wg3 vs FAST |
|---|---:|---:|---:|---:|---:|
| 512K, 1 | 387.2 | 337.9 | 320.1 | 396.8 | +24% |
| 512K, 8 | 390.9 | 369.0 | 334.9 | 415.4 | +24% |
| 512K, 16 | 414.2 | 413.0 | 365.1 | 465.6 | +28% |
| 1M, 1 | 747.7 | 648.0 | 612.7 | 766.8 | +25% |
| 1M, 8 | 761.4 | 715.7 | 646.8 | 813.2 | +26% |
| 1M, 16 | 813.9 | 805.5 | 721.1 | 942.9 | +31% |

(FAST at 1M T = 16 was 678 µs in job 11824977; spread here is ±30-40 µs.)

ncu, 1M T = 16: 811 µs; 338.5M instructions = **646 per warp per step** (FAST 531); issue 44.9% (FAST 47%) with 12
warps / SM; DRAM 41.6%; tensor 35.7%. Stalls per issue: short_scoreboard 2.02, wait 1.15, not_selected 0.53, barrier
0.52, long_scoreboard 0.44. At T = 1: 747 µs, 504 instructions per warp-step, barrier 1.95 (three warps idle at the
barrier while the one real-row warp runs its softmax).

Why the estimate (445-530 µs) was wrong:
1. More instructions, not fewer (+22% vs FAST). The register cuts moved work rather than removing it: the ring adds
   SMEM loads before every unpack, norm staging adds redux and max-V-norm work, P goes through `stmatrix`, there are
   mbarrier waits, and there is a per-element FP32 `p * vnorm`.
2. Three warps per scheduler did not raise issue. The unpack now starts from SMEM loads of the ring (load, then
   lop3, then hfma2, then store: short_scoreboard 2.0) in the same phase for all warps. FAST's register prefetch
   from global hid that latency a step ahead.
3. The mid-step barrier (required, see above) removes the planned overlap of the K unpack with O_{j-1}. Each CTA
   serializes GEMMs, then softmax, then unpack. Double FP16 tiles would remove it, but they need about 32 KB more
   SMEM, which means 2 CTAs / SM, which is FAST's occupancy again.

Verdict: the read is issue-bound at about 530-650 instructions per 64-key step in every 1-warpgroup or
warp-specialized form tried (exact, FAST, WS, kt, wg3). No layout change alters that count, since the unpack and
softmax work per key is fixed. **wg3 is closed; the code stays behind `WG_V2_WG3` (off).** FAST at T = 16 remains the
fast-verify candidate. Gate-3 driver (exact vs wg3 text on the exp 33 held-out docs, with teacher-forced margins),
never run: `/scratch/dwjj/wgv2dev/archive/wg3_text.py`.

### wg_read_v2 FAST: PATHS verify gap and zero-P tiles (measurement only), 2026-12-19

Job 11866433 (`bigger_bird/runtime/fir/wgv2_paths.sbatch`, shared checkout read-only, WG_V2_FAST=1; scripts outside the repo:
`/scratch/dwjj/wgv2dev/wg_real.py`, `wg_paths_bench.py`; results `/scratch/dwjj/logs/wgv2_paths_11866433_*`). Real
1M decoder: pg19 prompt 0, n = 1048096, prefill-cache hit, capacity 1049250, DEFAULT_EXT tree T = 16, npath 6.

**PATHS gap.** Graph-timed, two runs each:

| part | ms |
|---|---:|
| verify, PATHS + taps (production) | 28.32 / 28.83 |
| verify, PATHS, no taps | 29.07 / 28.75 |
| verify, chain T = 16 | 27.89 / 27.64 |
| verify, chain T = 13 | 26.72 / 27.12 |
| 32 reads, PATHS (real q) | 25.67 / 25.10 |
| 32 reads, chain 16 | 23.81 / 23.92 |
| 32 reads, chain 13 | 23.49 / 23.49 |

- Per layer, the PATHS read is about 749 µs and the chain read about 692 µs, so PATHS costs +57 µs per layer, about 1.8 ms per round.
- The rest of the forward is about 3.1 ms: linears, norms, RoPE, KV write. Taps cost nothing measurable.
- Synthetic cell (1M, eager, median µs): chain16 725, chain13 727, PATHS 786–796. The PATHS time is the same for npath 1 (chain tree) as for npath 6 (production) and npath 15 (bushy), at L0 % 64 of 0, 32 and 56, and at cap L0 + 32 or the production cap.
- So the cost is not the boundary virtual iterations, alignment or capacity.
- ncu, kernel only (wg2<0,0,0> vs wg2<0,0,1>, same DRAM bytes, no local memory):

  | | chain16 | PATHS |
  |---|---:|---:|
  | time | 649.6 µs | 692.7 µs |
  | instructions | 275.9M | 292.3M (+6%) |
  | SM active cycles, avg | 1.104M | 1.206M (+9%) |

- Max/avg SM active cycles is 1.009 for both, so there is no tail imbalance. Production `<PATHS=1, HARVEST=0>` does not spill.
- Conclusion: the PATHS template costs about 30 extra instructions per warp per main tile, plus some latency, on every tile.
- Likely source: the main-loop steps (MAIN = true) still call the generic `slot_of` → `vmap` (runtime `v < itb`, divide by npath, PI check) for the K / V prefetch of vi + 1 / vi + 2.

**Zero-P tiles.** Real tree queries, all 32 layers × 8 KV heads. These are 64-key tiles below L0 whose FP16 P is 0 for all 64 rows, under FAST's simulated per-split stale max.
- Fraction: 0.09%. It is also 0.09% under an exact running max, and 0.03% if a 2-bit margin is required.
- The worst head is 2.3% (layer 12, head 6).
- Saving: under 1 µs per read even if the V DRAM read could be skipped. Not worth building.

### wg_read_v2 PATHS main-tile addressing (default on), 2026-12-19: positive, bit-identical

- **Cause.** The SASS diff (CPU nvcc, `/scratch/dwjj/wgv2dev/sass_br.py`) shows the PATHS main-tile loop of the FAST `wg2<0,0,1>` had 2018 static instructions against the chain kernel's 1796.
  - 202 of the 222 extra come from the K / V prefetch addressing: `vmap` (the `v < itb` test, the divide by npath, `__ldg(PI)`) and the remap branch of `slot_of`.
  - Main steps call these for the `vi + 4` / `vi + 3` prefetch even when those tiles are main tiles.
- **Fix.**
  - `slot_of` / `loadk_a` / `loadv_a` take a compile-time `am`. When it is set, the slot is the key itself, with the same predicate as the generic path for tiles below `itb`.
  - `step` takes `am_c`. The PATHS main loop is split: `vi + 5 < itb` runs with `am`, the remaining main steps and the virtual iterations run as before. Softmax flags and step order are unchanged.
  - The chain kernels pass `am` = false; their SASS is byte-identical to before.
  - The new PATHS main loop is 1775 instructions (chain: 1796).
  - `WG_V2_MAINADDR=0` (dev only) builds the old addressing for the identity test.
  - ptxas: production `<0,0,1>` FAST uses 255 regs with no spills. FAST `<0,1,1>` (PATHS + harvest, not on the production verify path) spills a bit more: 60 / 180 B, was 52 / 124. The exact build has no spills.
- **Tests** (job 11873105).
  - FAST: 24 passed, 1 skipped (the exact-only wg_read test). Exact: 25 passed.
  - New: `test_paths_main_addressing_bit_identical` and its `_1m` variant. They check that output and LSE (also with harvest) are bit-identical to the `WG_V2_MAINADDR=0` build for chain16, the production-like tree and bushy16; `itb` = 0..7 and L0 % 64 = 0 / 32 / 56; two capacities; and the 1M production shape.
  - PATHS rows still equal the committed chain bit for bit, and the exact build is still bit-equal to wg_read.
- **Real decoder** (job 11890016, `bigger_bird/runtime/fir/wgv2_mainaddr.sbatch`, shared stack with the dev wg_read_v2 swapped in, FAST, graph-timed, 3 interleaved rounds).
  - The 32 real PATHS reads are bit-identical new vs old at both lengths.

| ms | 1M (npath 6) | 512K (npath 4) |
|---|---:|---:|
| tree verify, production, OLD | 28.89 / 29.06 / 28.89 | 16.68 / 16.83 / 16.81 |
| tree verify, production, NEW | 27.44 / 27.59 / 27.66 | 16.15 / 16.34 / 16.34 |
| chain T = 16 verify | 27.97 / 27.85 / 27.67 | 16.37 / 16.18 / 16.28 |
| 32 PATHS reads, OLD | 25.10 / 25.09 / 25.02 | 13.13 / 13.28 / 13.18 |
| 32 PATHS reads, NEW | 23.92 / 24.08 / 24.18 | 12.87 / 12.99 / 12.88 |
| 32 chain-16 reads | 24.17 / 24.15 / 24.17 | 12.47 / 12.50 / 12.56 |

- **Result.**
  - At 1M the tree verify drops by 1.39 ms per round (−4.8%) and the 32 reads by 1.01 ms. The PATHS reads now match the chain reads.
  - At 512K the verify drops by 0.49 ms and the reads by 0.28 ms; the reads remain about 0.4 ms above chain.
