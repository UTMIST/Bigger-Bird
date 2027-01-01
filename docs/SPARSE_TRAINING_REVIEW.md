# Experiment 36 proposal review · Bigger Bird-B

**Recommendation for π and Mima** — start the reference implementation and a fixed-budget pilot. Treat the planned 50–100M tokens per arm as a later decision. Experiment 36 was free on both inspected branches on December 30. The proposed directory has yet to be created.

## What this experiment answers

Does a LoRA adapter trained under the sparse mask beat a dense-trained adapter **when both use that same sparse mask at inference**? Keep the untrained checkpoint as a third control. Run each under dense inference too, to measure any cost of specialization.

Bigger Bird-B changes the routing unit, query source, window and exact-tail behavior. It belongs in the paper as a causal, block-routed variant. The current [v3 router](../bigger_bird/attention/attention.py) selects columns using queries at the end of a prompt. A causal mask on the selected keys alone cannot prevent earlier training predictions from learning which columns later queries selected. Keep v3 as a prompt-level inference control. For teacher-forced perplexity, require a prefix-causal route at every position.

The [Exp 32 autograd function](../experiments/exp_32_trained_sparse/train_gates.py) differentiates a live suffix against a frozen prefix. Here every selected earlier K/V needs its gradient from later queries, including across GQA groups. Compare those gradients to a small independent PyTorch implementation.

## First deliverables

1. **π, suggested split.** Build the pure PyTorch reference, independent route tests, and the base-model quality runner. Use one document per example at first. Verify indexing, padding, exact dense fallback and prefix invariance before any quality runs.
2. **Mima, suggested split.** Build the fixed-16 FlexAttention mask and attention benchmark against that reference. Keep the schema identical for dense, full-budget and sparse calls. Compare dQ, dK and dV on the same saved routes. Then profile router, mask creation, forward, backward and checkpoint recomputation together.
3. **Together.** Run the no-training comparison and a short dense versus fixed-16 LoRA trial. Freeze settings before opening held-out test data. Use the same initial adapters, trainable norms, tokens, order and update schedule. Call this LoRA plus trainable norms. Verify frozen weights, nonzero gradients after initialization, loss masking and checkpoint resume.

Hardware and model choice can follow the proposal. The [registry](../bigger_bird/runtime/model_config.py) pins the UltraLong 1M checkpoint under `BB_MODEL=nemotron`. Record the GPU, PyTorch build, actual attention backend and tokenizer revision with each result.

## Fix these points before coding the sweep

* **Sink overlap.** With zero-based blocks and a 16-block window, include block zero once. Use the union of the sink, the clipped local range, and eligible routed blocks. For block zero the sink is also the diagonal. Apply the causal mask there. Keep all padded and cross-document keys invisible.
* **Causality.** The route for block j must be fixed before its first token. The output at token t may depend on tokens through t, including earlier tokens in the same block. Changing a later token within the block must leave the earlier output unchanged. Include truncations inside a block and across boundaries. Define whether scores use pre- or post-RoPE features. Check that moving the question by one block does not destroy recall. A previous-block router cannot use a question that has only just arrived.
* **Budget mechanics.** The eligible count is `e = max(0, j − W_b)`. Return zero directly when e is zero. Otherwise use `min(e, clamp(k, k_min, k_max))`. Avoid softmax on an empty row. With 128-token blocks and fixed 16, blocks 0–32 are dense, so the first sparse block starts at token 4,224. At B = 16 or 32 the tiny reference tests must extend past that boundary in block units.
* **Length schedule.** At 32,768 tokens the final block is 255 and e is 239. Integer division by seven gives 34. A schedule targeting 48 near the end could use `ceil(48 × e / 239)` before clamping. Exclude rows forced by eligibility from the saturation diagnostic and report them separately. A mass threshold may collapse if the pooled scores are flat. Record the realized k distribution during training and evaluation.
* **Matched work.** Compare A3 at the same mean number of visible causal pairs as fixed-16. Also compare actual executed tiles and time. Evaluate the fixed-trained adapter under the dynamic mask and the dynamic-trained adapter under fixed-16. This separates changes in training from changes in inference.
* **Implementation.** Mark only genuinely full blocks as full. Apply the partial mask to diagonal and boundary tiles. Explicitly test the query-head to KV-head mapping with different routes per group. Check the installed [PyTorch FlexAttention API](https://docs.pytorch.org/docs/main/nn.attention.flex_attention.html) and test the backward path, including partial tiles. [FlashMoBA](https://github.com/mit-han-lab/flash-moba) is a fallback only if the emitted routes, coverage and gradients match. Otherwise score it separately.

## How much speed to expect

For a full block with B tokens, each query sees an average of (B + 1)/2 keys in the diagonal block. With W window blocks and k fixed routes it can also see min(j, W + k) earlier blocks. Averaging over all blocks includes the initially dense prefix.

| Length | Mean visible keys, B = 128, W = k = 16 | Dense / sparse causal pairs | Ideal step ratio using Appendix A’s FLOP model |
|---|---:|---:|---:|
| 16K | 3,632.5 | 2.26× | 1.20× |
| 32K | 3,896.5 | 4.20× | 1.54× |
| 64K | 4,028.5 | 8.13× | 2.24× |

These are estimates, with 45 GFLOP/token for linear layers and 4.5 times causal attention forward cost for attention, including recomputation. A uniform 8× attention reduction overstates the opportunity at 16K and 32K. Time an optimizer step against forced dense Flash SDPA and dense FlexAttention, with the same padding, loss implementation and checkpoint policy.

**Scaling caveat.** The selected attention has a bounded budget. Exhaustive scoring of all prior blocks still costs O((n/B)²) per KV head at fixed B. Tiling saves memory without changing that exponent. This is a reasonable 32K–64K pilot. For an end-to-end subquadratic claim, replace exhaustive scoring with bounded candidates or a hierarchical index, and measure its recall and cost separately.

## Spend decision

* Run correctness before timing. Check dense equivalence, reference parity, causal prefix invariance, and an actual sparse case in both FP32 and BF16 where supported.
* Use development seeds for the no-training gap, budget choice and threshold tuning. Keep official RULER test samples untouched. Score fractional reference matches with paired resampling by task. Reserve McNemar for binary outcomes. Report held-out document loss and accuracy separately.
* Start with a few optimizer steps and measure steady-state throughput. At microbatch one, 200 full 32K microbatches already cost 6.55M tokens per arm. Multiply by gradient accumulation if “step” means an optimizer update. Count this toward the pilot. Forecast GPU hours as tokens divided by measured tokens/second and 3,600.
* Advance to training only if the sparse quality loss is reproducible and the pilot fits the available compute. A near-tie at the target budget is already useful. Keep that result even if a smaller budget is explored. Add dynamic mass only after fixed-16 works. Keep the length schedule optional.
