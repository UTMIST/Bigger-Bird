"""Where does one long-context prefill spend its time? (v8 kernel, default memory config, ~127K tokens.)

Same model setup as bigger_bird.eval.eval_niah (same flags), one RULER NIAH prompt, prefill only (one forward with a fresh
cache and logits for the last position, as HF generate's first step). After an untimed warm-up forward:
  1. clean:   `--reps` forwards with no instrumentation; CUDA-event time of the whole forward (the reference number);
  2. regions: `--reps` forwards with CUDA events around every part of a layer: input norm, q/k/v projections, RoPE,
              routing (`routes`), exact tail, sparse kernel, eviction (incl. its scores), o_proj, post norm, MLP
              gate/up/act/down, plus embedding, final norm, lm_head. "*_other" rows are a parent minus its children
              (cache update, reshapes, the MLP's elementwise product and chunk copies, residual adds, rotary table);
  3. profile: one forward under torch.profiler: GPU kernel time by kernel name, total GPU-busy time vs wall time
              (the gap is launch / host overhead), and a Chrome trace.
GEMM rows also report achieved TFLOP/s (2 * n * in * out per layer), so they can be compared with the H100's
dense BF16 peak (~990 TFLOP/s SXM).

  python -m experiments.prefill.prefill_profile --arm vs --attn '{...}' --mlp-chunk 8192 --cpu-embed --inplace-residual --tag p
  Trillium: sbatch experiments/prefill/prefill_profile_trillium.sbatch

Results: $BB_RESULTS/profile/<tag>.json, <tag>_kernels.txt, <tag>_trace.json.gz.
"""
import argparse
import functools
import gc
import gzip
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from bigger_bird.attention import attention as rd
from bigger_bird.runtime.cpu_embed import install_cpu_embedding
from bigger_bird.eval.eval_niah import build, parse_layers
from bigger_bird.runtime.fused import apply_speed_options
from bigger_bird.runtime.inplace_residual import install_inplace_residual
from bigger_bird.attention.lean_prefill import _cache
from bigger_bird.runtime.mlp_chunk import install_chunked_mlp
from bigger_bird.runtime.model_config import model_metadata, tokenize_prompt
from bigger_bird.eval.niah import load_tokenizer, prepare_task

RESULTS = Path(os.environ.get("BB_RESULTS", "/vol/results")) / "profile"
LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Regions:
    """CUDA-event timers, summed per region name. Off unless `on` (so the warm-up and clean passes pay nothing)."""

    def __init__(self):
        self.on, self.pairs, self.stacks = False, defaultdict(list), defaultdict(list)

    def start(self, key):
        if self.on:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.stacks[key].append(e)

    def stop(self, key, name):
        if self.on:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.pairs[name].append((self.stacks[key].pop(), e))

    def hook(self, module, name):
        key = id(module)
        module.register_forward_pre_hook(lambda m, a: self.start(key))
        module.register_forward_hook(lambda m, a, o: self.stop(key, name))

    def wrap(self, owner, attr, name_of):
        """Replace owner.attr (function or method) by a timed version; name_of(*args, **kw) picks the region name."""
        fn = getattr(owner, attr)

        @functools.wraps(fn)
        def timed(*args, **kw):
            key = ("fn", attr)
            self.start(key)
            try:
                return fn(*args, **kw)
            finally:
                self.stop(key, name_of(*args, **kw))

        setattr(owner, attr, timed)

    def collect(self):
        torch.cuda.synchronize()
        out = {k: sum(a.elapsed_time(b) for a, b in v) / 1000 for k, v in self.pairs.items()}
        calls = {k: len(v) for k, v in self.pairs.items()}
        self.pairs.clear()
        return out, calls


def instrument(model):
    reg = Regions()
    reg.hook(model, "total")
    reg.hook(model.model.embed_tokens, "embed")
    reg.hook(model.model.rotary_emb, "rotary_table")
    reg.hook(model.model.norm, "final_norm")
    reg.hook(model.lm_head, "lm_head")
    for layer in model.model.layers:
        reg.hook(layer, "layer")
        reg.hook(layer.input_layernorm, "input_norm")
        reg.hook(layer.post_attention_layernorm, "post_norm")
        reg.hook(layer.self_attn, "attn")
        reg.hook(layer.mlp, "mlp")
        for name in LINEARS:
            mod = getattr(layer.self_attn, name, None) or getattr(layer.mlp, name)
            reg.hook(mod, name)
        if isinstance(layer.mlp.act_fn, torch.nn.Module):
            reg.hook(layer.mlp.act_fn, "act_fn")
    # Module-level functions RDAttention looks up at call time, and its methods.
    reg.wrap(rd, "rope_inplace", lambda *a, **k: "rope")

    def kernel_name(q, k, *a, **kw):
        # The exact tail is the call with window = n and no sink (front=0); the main sparse call has front=sink.
        return "attn_tail" if kw.get("front") == 0 and kw.get("window") == k.shape[-2] else "attn_kernel"

    reg.wrap(rd, "bigger_bird_flash", kernel_name)
    reg.wrap(rd.RDAttention, "routes", lambda *a, **k: "routes")
    reg.wrap(rd.RDAttention, "evict", lambda *a, **k: "evict")
    reg.wrap(rd.RDAttention, "evict_scores", lambda *a, **k: "evict_scores")
    reg.wrap(rd.RDAttention, "exact_attention", lambda *a, **k: "attn_exact")      # dense_rd arm
    return reg


def breakdown(t):
    """Region seconds -> rows (name, seconds, parent). Leaves sum to the total; *_other = parent - children."""
    g = lambda k: t.get(k, 0.0)
    attn_children = ["q_proj", "k_proj", "v_proj", "rope", "routes", "evict_scores", "attn_tail", "attn_kernel",
                     "attn_exact", "evict", "o_proj"]
    mlp_children = ["gate_proj", "up_proj", "act_fn", "down_proj"]
    # evict_scores runs inside sparse_prefill (when evict_obs) or inside evict: count it once, under evict if nested.
    rows = [("embed", g("embed"), "model"), ("rotary_table", g("rotary_table"), "model"),
            ("input_norm", g("input_norm"), "layer")]
    rows += [(c, g(c), "attn") for c in attn_children if c != "evict_scores" and c in t]
    rows.append(("attn_other", g("attn") - sum(g(c) for c in attn_children if c != "evict_scores"), "attn"))
    rows.append(("post_norm", g("post_norm"), "layer"))
    rows += [(c, g(c), "mlp") for c in mlp_children if c in t]
    rows.append(("mlp_other", g("mlp") - sum(g(c) for c in mlp_children), "mlp"))
    rows.append(("layer_other (residual adds)",
                 g("layer") - g("input_norm") - g("attn") - g("post_norm") - g("mlp"), "layer"))
    rows += [("final_norm", g("final_norm"), "model"), ("lm_head", g("lm_head"), "model")]
    rows.append(("model_other", g("total") - g("embed") - g("rotary_table") - g("layer") - g("final_norm")
                 - g("lm_head"), "model"))
    return rows


def forward(model, ids):
    cache = _cache(model)
    with torch.inference_mode(), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                                              SDPBackend.MATH]):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        end.record()
    torch.cuda.synchronize()
    token = int(out.logits[0, -1].argmax())
    del out, cache
    # A reference cycle keeps ~9 GB (about one full-length K per layer) alive after the forward at ~127K until
    # Python's collector happens to run, which inflated the next pass's peak (33 GB instead of 24 GB): free it now.
    gc.collect()
    return start.elapsed_time(end) / 1000, token


def device_time(evt):
    for a in ("self_device_time_total", "self_cuda_time_total"):
        v = getattr(evt, a, None)
        if v is not None:
            return v
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="vs", choices=["dense", "dense_rd", "vs"])
    p.add_argument("--attn", default="{}")
    p.add_argument("--dense-layers", default="")
    p.add_argument("--cpu-embed", action="store_true")
    p.add_argument("--inplace-residual", action="store_true")
    p.add_argument("--fused", action="store_true", help="fused Triton RMSNorm / RoPE / SiLU*up (bigger_bird/runtime/fused.py)")
    p.add_argument("--fp8", default="none", choices=["none", "weight", "w8a8", "w8a8_fast"],
                   help="FP8 linears (bigger_bird/runtime/fp8.py): weight-only, or W8A8 prefill GEMMs")
    p.add_argument("--mlp-chunk", type=int, default=0)
    p.add_argument("--task", default="niah")
    p.add_argument("--bytes", type=int, default=512000)
    p.add_argument("--depth", type=float, default=0.5)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--mem-trace", action="store_true", help="print where the clean passes' memory peak rises")
    p.add_argument("--tag", required=True)
    a = p.parse_args()

    attn = json.loads(a.attn)
    tokenizer = load_tokenizer()
    model = build(a.arm, attn, parse_layers(a.dense_layers))
    apply_speed_options(model, a.fused, a.fp8)
    if a.mlp_chunk:
        install_chunked_mlp(model, a.mlp_chunk)
    if a.cpu_embed:
        install_cpu_embedding(model)
    if a.inplace_residual:
        install_inplace_residual(model)
    rows, _ = prepare_task(tokenizer, a.task, a.bytes, 1, depth=a.depth)
    ids = tokenize_prompt(tokenizer, rows[0]["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
    n = ids.shape[1]
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {**model_metadata(), "arm": a.arm, "attn": attn, "mlp_chunk": a.mlp_chunk, "fused": a.fused, "fp8": a.fp8, "cpu_embed": a.cpu_embed,
              "inplace_residual": a.inplace_residual, "tokens": n, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__}
    print(f"tokens={n} gpu={report['gpu']}", flush=True)

    t0 = time.perf_counter()
    warm, token = forward(model, ids)
    print(f"warm-up forward {warm:.3f}s (wall incl. compile {time.perf_counter() - t0:.1f}s) next_token={token}", flush=True)

    handles = []
    if a.mem_trace:     # print the module call at which the running peak rises (first 3 layers + model ends)
        last = [0.0]

        def post(name):
            def f(m, args, out):
                pk = torch.cuda.max_memory_allocated() / 1e9
                if pk > last[0] + 0.05:
                    print(f"  peak {pk:6.2f} GB after {name} (allocated {torch.cuda.memory_allocated() / 1e9:.2f})")
                    last[0] = pk
            return f

        mods = [("embed", model.model.embed_tokens), ("final_norm", model.model.norm), ("lm_head", model.lm_head),
                ("model", model)]
        for i, layer in enumerate(model.model.layers[:3]):
            mods += [(f"L{i}.{k}", getattr(layer, k)) for k in ("input_layernorm", "self_attn",
                                                                 "post_attention_layernorm", "mlp")]
            mods += [(f"L{i}.layer", layer)]
        handles = [m.register_forward_hook(post(name)) for name, m in mods]
        print(f"before clean passes: allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
        found = gc.collect()
        torch.cuda.synchronize()
        print(f"after gc.collect() ({found} objects): allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    torch.cuda.reset_peak_memory_stats()
    clean = [forward(model, ids)[0] for _ in range(a.reps)]
    for h in handles:
        h.remove()
    report["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    report["clean_s"] = clean
    print(f"clean prefill: {' '.join(f'{x:.3f}' for x in clean)} s, peak {report['peak_gb']:.2f} GB", flush=True)

    reg = instrument(model)
    reg.on = True
    runs = []
    for _ in range(a.reps):
        forward(model, ids)
        runs.append(reg.collect())
    reg.on = False
    t = {k: sum(r[0].get(k, 0.0) for r in runs) / len(runs) for k in runs[0][0]}
    calls = runs[0][1]
    rows_out = breakdown(t)
    total = t["total"]
    lay0 = model.model.layers[0]
    nl = len(model.model.layers)
    table = []
    print(f"\nregion breakdown (mean of {a.reps}; instrumented total {total:.3f}s vs clean {min(clean):.3f}s)")
    print(f"{'region':30s} {'seconds':>9s} {'% total':>8s} {'calls':>6s} {'TFLOP/s':>8s}")
    for name, sec, parent in rows_out:
        tf = None
        if name in LINEARS:
            lin = getattr(lay0.self_attn, name, None) or getattr(lay0.mlp, name)
            tf = 2 * n * lin.in_features * lin.out_features * nl / max(sec, 1e-9) / 1e12
        table.append({"region": name, "parent": parent, "s": sec, "pct": 100 * sec / total,
                      "calls": calls.get(name.split(" ")[0]), "tflops": tf})
        print(f"{name:30s} {sec:9.3f} {100 * sec / total:7.1f}% {str(calls.get(name.split(' ')[0], '')):>6s} "
              f"{'' if tf is None else f'{tf:8.0f}'}")
    groups = {
        "attention kernels (kernel + tail + exact)": ["attn_kernel", "attn_tail", "attn_exact"],
        "routing + eviction": ["routes", "evict"],
        "GEMMs (q/k/v/o + MLP)": list(LINEARS),
        "norms + RoPE + act + other elementwise": ["input_norm", "post_norm", "rope", "act_fn", "mlp_other",
                                                    "layer_other (residual adds)", "final_norm", "rotary_table"],
        "attn_other (cache update, reshapes)": ["attn_other"],
        "embed + lm_head + model_other": ["embed", "lm_head", "model_other"],
    }
    sec_of = {r["region"]: r["s"] for r in table}
    report["groups"] = {g: sum(sec_of.get(k, 0.0) for k in ks) for g, ks in groups.items()}
    print("\ngrouped:")
    for g, s in report["groups"].items():
        print(f"  {g:45s} {s:7.3f}s {100 * s / total:5.1f}%")
    report["regions"] = table
    report["instrumented_total_s"] = total

    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        wall, _ = forward(model, ids)
    avgs = prof.key_averages()
    # Only device-side events (kernels, memcpy/memset): aten ops also carry their kernels' time, which would count twice.
    from torch.autograd import DeviceType
    kernels = sorted(((e.key, e.count, device_time(e) / 1e6) for e in avgs
                      if getattr(e, "device_type", None) == DeviceType.CUDA and device_time(e) > 0),
                     key=lambda x: -x[2])
    busy = sum(k[2] for k in kernels)
    report["profiled_forward_s"] = wall
    report["gpu_busy_s"] = busy
    report["gpu_idle_s"] = wall - busy
    report["top_kernels"] = [{"name": k, "count": c, "s": s, "pct_busy": 100 * s / busy} for k, c, s in kernels[:60]]
    print(f"\nprofiled forward {wall:.3f}s, GPU busy {busy:.3f}s, idle {wall - busy:.3f}s "
          f"({100 * (wall - busy) / wall:.1f}%; host/launch gaps)")
    print("top kernels by GPU time:")
    for k, c, s in kernels[:25]:
        print(f"  {s:7.3f}s {100 * s / busy:5.1f}%  x{c:<6d} {k[:110]}")
    out = RESULTS / f"{a.tag}.json"
    try:
        text = avgs.table(sort_by="self_device_time_total", row_limit=80, max_name_column_width=120)
    except (AttributeError, KeyError, ValueError):        # older torch names it after CUDA
        text = avgs.table(sort_by="self_cuda_time_total", row_limit=80, max_name_column_width=120)
    (RESULTS / f"{a.tag}_kernels.txt").write_text(text)
    if not a.no_trace:
        raw = RESULTS / f"{a.tag}_trace.json"
        prof.export_chrome_trace(str(raw))
        with open(raw, "rb") as f, gzip.open(f"{raw}.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        raw.unlink()
    out.write_text(json.dumps(report, indent=2))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
