"""End-to-end 32K eval on the 1B stand-in: dense 2-bit (hi plane) vs 4-bit decode, and the 2-bit view as a DRAFT
cache for lossless self-speculative decoding against the 4-bit target.

Same model, prompts and questions as experiments/exp_24_landmark_sparse/eval_e2e.py (Llama-3.2-1B-Instruct, 10
prompts of ~32K tokens: the needle question, then 3 distractor facts as follow-up turns fed token by token), plus a
fifth turn that asks for all four numbers (up to 48 tokens; exact-match needs all four), which gives the draft a
longer generation. Prefill is exact (FP32 on MPS by default; exp 24 used FP16); every later token attends through `PlaneAttention` on the CPU in
FP32 over the arm's view of the cache, where each cached K / V vector (prompt and generated) is quantized:
  exact            FP16 cache, no quantization
  4-bit            TurboKV 4-bit, evenly spaced (the 1M compressed-cache arm)
  3-bit nested     code >> 1;  2-bit nested: hi plane only (code >> 2), recon "affine" / K "unbiased" (bitplane.py)
  2-bit standalone bigger_bird.attention.turbo_kv's own 2-bit quantizer (not nested; the cost of nesting)
  +W               the last W positions before each query exact (KIVI-style BF16 window)
Speculative arms ("spec"): greedy, the same model drafts `gamma` tokens attending through the draft view (2-bit hi
plane of the SAME codes), then one target forward over [last token, drafts] attends through the 4-bit view (causal
within the block) and keeps the longest agreeing prefix + the target's own next token. The cache keeps only target
K / V (crop, then the verify pass rewrites the block). The output is the 4-bit target's greedy output, up to
floating-point ties between a block forward and one-token forwards; `matches_target` counts turns whose output is
identical to the sequential 4-bit arm. Acceptance length = tokens committed per target forward (accepted + 1).

  python -m experiments.exp_28_kv_bitplane.eval_e2e [--prompts 32768:0.15:1 ...] [--arms ...]
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AttentionInterface, AutoTokenizer, DynamicCache, LlamaForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from experiments.exp_24_landmark_sparse.capture import MODEL, build_prompt, model_path
from experiments.exp_24_landmark_sparse.quant import quantizer
from experiments.exp_28_kv_bitplane.bitplane import BitplaneQuantizer

D = 64
LIST_Q = ("List the special magic number and the three other numbers (access code, serial number, ticket number) "
          "from the document, one per line, numbers only.")

VIEWS = {   # name -> (bits, K recon, V recon) of the bit-plane quantizer, or "standalone2" / "exact"
    "4bit": (4, "affine", "affine"),
    "3bit": (3, "affine", "affine"),
    "2bit": (2, "affine", "affine"),
    "2bit-ku": (2, "unbiased", "affine"),
    "2bit-alone": "standalone2",
    "exact": "exact",
}
ARMS = {
    "fp16 exact": dict(view="exact"),
    "4-bit": dict(view="4bit"),
    "3-bit nested": dict(view="3bit"),
    "2-bit nested (affine)": dict(view="2bit"),
    "2-bit nested (K unbiased)": dict(view="2bit-ku"),
    "2-bit nested (K unbiased) +W128": dict(view="2bit-ku", window=128),
    "2-bit standalone": dict(view="2bit-alone"),
    "spec g4: draft 2-bit (K unbiased) +W128 / target 4-bit": dict(spec=dict(view="2bit-ku", window=128), view="4bit",
                                                                   gamma=4),
    "spec g4: draft 2-bit (affine) / target 4-bit": dict(spec=dict(view="2bit"), view="4bit", gamma=4),
    "spec g8: draft 2-bit (K unbiased) +W128 / target 4-bit": dict(spec=dict(view="2bit-ku", window=128), view="4bit",
                                                                   gamma=8),
}


class PlaneAttention:
    """Attention function: exact SDPA for prefill; for later tokens (T >= 1 queries) attention over a quantized
    view of the whole cache (rotated space, FP32, on `device`), causal within the block, optional exact recent window.

    Stores only codes + FP16 norms per layer (one bit-plane code set serves the 4 / 3 / 2-bit views; the standalone
    2-bit arm has its own) and dequantizes the active view per call, so memory stays ~0.1 GB per 32K tokens."""

    def __init__(self, device="cpu"):
        self.device = device
        self.bq = BitplaneQuantizer(D, device=device)
        self.alone2 = quantizer(D, 2, device=device)
        self.rot = self.bq.rot
        self.cfg = None                                    # dict(view=..., window=...) or None (prefill)
        self.layers = {}                                   # layer -> {store name: [kc, kn, vc, vn]}
        self.cap = 0

    def _encode(self, store, x):
        return self.bq.encode(x) if store == "bp" else self.alone2.encode(x)

    def _write(self, st, store, k, v, a, b):
        """Encode raw k / v [hk, b - a, d] into store `store` ("bp" or "alone") at positions [a, b)."""
        (ck, kn), (cv, vn) = self._encode(store, k), self._encode(store, v)
        if store not in st:
            st[store] = [torch.zeros(k.shape[0], self.cap, ck.shape[-1], dtype=torch.uint8, device=self.device),
                         torch.zeros(k.shape[0], self.cap, dtype=torch.float16, device=self.device), None, None]
            st[store][2], st[store][3] = st[store][0].clone(), st[store][1].clone()
        buf = st[store]
        buf[0][:, a:b], buf[1][:, a:b], buf[2][:, a:b], buf[3][:, a:b] = ck, kn, cv, vn

    def _view(self, st, name, k, v, n):
        """Rotated dequantized K / V [hk, n, d] of view `name`."""
        spec = VIEWS[name]
        if spec == "exact":
            return k @ self.rot, v @ self.rot
        if spec == "standalone2":
            ck, kn, cv, vn = (x[:, :n] for x in st["alone"])
            return (self.alone2.decode(ck, kn, torch.float32) @ self.rot,
                    self.alone2.decode(cv, vn, torch.float32) @ self.rot)
        bits, kr, vr = spec
        ck, kn, cv, vn = (x[:, :n] for x in st["bp"])
        return self.bq.rotated(ck, kn, bits, kr), self.bq.rotated(cv, vn, bits, vr)

    def use(self, names):
        """Keep the standalone codes only while an arm needs them."""
        if "2bit-alone" not in names:
            for st in self.layers.values():
                st.pop("alone", None)

    def __call__(self, module, query, key, value, attention_mask, **kw):
        if self.cfg is None:
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
        st = self.layers.setdefault(module.layer_idx, {})
        n, t = key.shape[2], query.shape[2]
        k, v = key[0].float().to(self.device), value[0].float().to(self.device)
        stores = {"bp"} | ({"alone"} if self.cfg["view"] == "2bit-alone" else set()) | ({"alone"} & set(st))
        for store in stores:                               # whole prefix the first time, else the block's tokens
            if store not in st:
                self._write(st, store, k, v, 0, n)
            else:                                          # (re)written every call: crop + rewrite safe
                self._write(st, store, k[:, n - t:], v[:, n - t:], n - t, n)
        hk, h = k.shape[0], query.shape[1]
        g = h // hk
        scale = kw.get("scaling") or D ** -0.5
        q = (query[0].float().to(self.device) @ self.rot).view(hk, g, t, D)
        yk, yv = self._view(st, self.cfg["view"], k, v, n)
        logits = torch.einsum("hgtd,hnd->hgtn", q, yk) * scale
        pos = torch.arange(n, device=self.device)
        qpos = torch.arange(n - t, n, device=self.device)
        w = self.cfg.get("window", 0)
        if w:                                              # last w positions before each query: exact K / V
            lo = max(0, n - t - w + 1)
            ek, ev = k[:, lo:] @ self.rot, v[:, lo:] @ self.rot
            near = (pos[None, lo:] > qpos[:, None] - w) & (pos[None, lo:] <= qpos[:, None])      # [t, n - lo]
            le = torch.einsum("hgtd,hnd->hgtn", q, ek) * scale
            logits[..., lo:] = torch.where(near, le, logits[..., lo:])
        logits = logits.masked_fill(pos[None, :] > qpos[:, None], -float("inf"))
        p = torch.softmax(logits, -1)
        out = torch.einsum("hgtn,hnd->hgtd", p, yv)
        if w:                                              # swap the window's quantized values for exact ones
            pe = torch.where(near, p[..., lo:], torch.zeros((), device=self.device))
            out = out + torch.einsum("hgtn,hnd->hgtd", pe, ev - yv[:, lo:])
        out = (out @ self.rot.T).reshape(h, t, D).permute(1, 0, 2)                              # [t, h, d]
        return out[None].to(query.device, query.dtype), None


def sequential_turn(fwd, cache, nxt, limit, eos):
    """Plain greedy decode until EOS or `limit` tokens (exp 24's loop)."""
    gen = []
    for _ in range(limit):
        if nxt in eos:
            break
        gen.append(nxt)
        nxt = fwd(cache, [nxt])[0]
    return gen, nxt, {}


def spec_turn(fwd, attn, cache, nxt, limit, cfg, eos):
    """Greedy draft-verify until EOS or `limit` tokens; leaves the cache holding exactly the emitted tokens (as the
    sequential loop does) and returns the target's next token."""
    base = cache.get_seq_length()
    emitted = [nxt]                                     # emitted[0] is the pending token (not in the cache yet)
    valid = base                                        # cache positions [0, valid) hold target K / V of emitted
    stats = {"verify": 0, "accepted": [], "drafted": 0}
    while not (set(emitted) & eos) and len(emitted) < limit + 1:
        n = base + len(emitted) - 1                     # committed tokens: all emitted but the pending one
        cache.crop(n)
        attn.cfg = cfg["spec"]
        drafts, t = [], emitted[-1]
        for _ in range(cfg["gamma"]):
            t = fwd(cache, [t])[0]
            drafts.append(t)
            if t in eos:
                break
        stats["drafted"] += len(drafts)
        cache.crop(n)
        attn.cfg = {"view": cfg["view"]}
        pred = fwd(cache, [emitted[-1]] + drafts)       # target's next token after each input
        stats["verify"] += 1
        k = 0
        while k < len(drafts) and drafts[k] == pred[k]:
            k += 1
        stats["accepted"].append(k)
        emitted += drafts[:k] + [pred[k]]
        valid = n + 1 + k                               # pending token + accepted drafts (rejected ones follow)
    stop = next((i for i, x in enumerate(emitted) if x in eos), len(emitted))
    stop = min(stop, limit)
    gen = emitted[:stop]
    keep = min(stop, valid - base)
    cache.crop(base + keep)
    nxt = emitted[stop] if stop < len(emitted) else None
    if keep < stop:                                     # feed emitted tokens not yet in the cache (target view)
        nxt = fwd(cache, gen[keep:])[-1]
    return gen, nxt, stats


def hit(text, answer):
    return answer in re.sub(r"[\s,]", "", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", default=[f"32768:{dd}:{i + 1}" for i, dd in
                                                     enumerate((0.15, 0.5, 0.85, 0.3, 0.65, 0.1, 0.4, 0.6, 0.75, 0.9))])
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--max-list", type=int, default=48)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", help="model weights / activations (attention is always FP32 on the "
                    "CPU); FP32 keeps a block forward and one-token forwards within ~1e-6, so greedy ties are rare")
    ap.add_argument("--out", default="experiments/exp_28_kv_bitplane/results/e2e.json")
    a = ap.parse_args()
    arms = {k: v for k, v in ARMS.items() if not a.arms or k in a.arms}
    path = model_path()
    tok = AutoTokenizer.from_pretrained(path)
    attn = PlaneAttention("cpu" if a.device in ("cpu", "mps") else a.device)
    AttentionInterface.register("exp28_planes", attn)
    AttentionMaskInterface.register("exp28_planes", sdpa_mask)
    model = LlamaForCausalLM.from_pretrained(path, dtype=getattr(torch, a.dtype),
                                             attn_implementation="exp28_planes").to(a.device).eval()
    eos = {tok.eos_token_id, *tok.convert_tokens_to_ids(["<|eot_id|>", "<|eom_id|>"])}
    results = []

    def fwd(cache, toks):
        out = model(input_ids=torch.tensor([toks], device=a.device), past_key_values=cache, use_cache=True)
        if a.device == "mps":
            torch.mps.empty_cache()
        elif a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return out.logits[0].argmax(-1).tolist()

    for spec in a.prompts:
        tokens, depth, seed = spec.split(":")
        ids, span, answer, question, follow = build_prompt(tok, int(tokens), float(depth), int(seed))
        n0 = len(ids)
        cache = DynamicCache()
        attn.cfg, attn.layers, attn.cap = None, {}, n0 + 1024
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, n0, 1024):
                out = model(input_ids=ids[None, s:s + 1024].to(a.device), past_key_values=cache, use_cache=True,
                            logits_to_keep=1)
            first = int(out.logits[0, -1].argmax())
        print(f"prompt {spec}: {n0} tokens, prefill {time.time() - t0:.0f}s", flush=True)
        qa = [(question, answer)] + follow + [(LIST_Q, [answer] + [c for _, c in follow])]
        for arm, cfg in arms.items():
            t1 = time.time()
            cache.crop(n0)
            attn.use({cfg["view"]} | ({cfg["spec"]["view"]} if "spec" in cfg else set()))
            attn.cfg = {"view": cfg["view"], "window": cfg.get("window", 0)}
            turns, nxt = [], first
            agg = {"verify": 0, "accepted": [], "drafted": 0}
            with torch.inference_mode():
                for j, (qq, ans) in enumerate(qa):
                    if j:
                        attn.cfg = {"view": cfg["view"], "window": cfg.get("window", 0)}
                        suffix = (f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{qq}<|eot_id|>"
                                  "<|start_header_id|>assistant<|end_header_id|>\n\n")
                        for t in tok(suffix, add_special_tokens=False)["input_ids"]:
                            nxt = fwd(cache, [t])[0]
                    limit = a.max_list if j == len(qa) - 1 else a.max_new
                    if "spec" in cfg:
                        gen, nxt, st = spec_turn(fwd, attn, cache, nxt, limit, cfg, eos)
                        for kk in agg:
                            agg[kk] += st[kk]
                    else:
                        gen, nxt, _ = sequential_turn(fwd, cache, nxt, limit, eos)
                    text = tok.decode(gen, skip_special_tokens=True)
                    ok = all(hit(text, x) for x in ans) if isinstance(ans, list) else hit(text, ans)
                    turns.append({"question": qq[:60], "answer": ans, "output": text, "tokens": gen, "correct": ok})
            row = {"prompt": spec, "tokens": n0, "arm": arm, "cfg": cfg, "turns": turns,
                   "correct": sum(t["correct"] for t in turns[:4]), "list_correct": turns[4]["correct"],
                   "seconds": time.time() - t1}
            if "spec" in cfg:
                row["spec"] = {"verify": agg["verify"], "drafted": agg["drafted"],
                               "accepted": agg["accepted"],
                               "accept_len": (sum(agg["accepted"]) + agg["verify"]) / max(agg["verify"], 1)}
            results.append(row)
            extra = f" accept_len {row['spec']['accept_len']:.2f}" if "spec" in cfg else ""
            print(f"  {arm:58s} {row['correct']}/4 list {int(row['list_correct'])} {row['seconds']:5.0f}s{extra}  "
                  + " | ".join(t["output"][:12].replace("\n", " ") for t in turns), flush=True)
        save(a.out, arms, results)


def save(out, arms, results):
    summary = {}
    ref = {(r["prompt"]): r for r in results if r["arm"] == "4-bit"}
    for r in results:
        s = summary.setdefault(r["arm"], {"correct": 0, "total": 0, "needle": 0, "list": 0, "prompts": 0})
        s["correct"] += r["correct"]
        s["total"] += 4
        s["needle"] += r["turns"][0]["correct"]
        s["list"] += int(r["list_correct"])
        s["prompts"] += 1
        base = ref.get(r["prompt"])
        if base is not None:
            same = sum(x["tokens"] == y["tokens"] for x, y in zip(r["turns"], base["turns"]))
            s["turns_identical_to_4bit"] = s.get("turns_identical_to_4bit", 0) + same
            s["turns"] = s.get("turns", 0) + len(r["turns"])
        if "spec" in r:
            s.setdefault("accepted", []).extend(r["spec"]["accepted"])
            s["drafted"] = s.get("drafted", 0) + r["spec"]["drafted"]
    for s in summary.values():
        if "accepted" in s:
            acc = s.pop("accepted")
            s["verify_passes"] = len(acc)
            s["accept_len"] = (sum(acc) + len(acc)) / max(len(acc), 1)
            s["draft_acceptance_rate"] = sum(acc) / max(s["drafted"], 1)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"model": MODEL, "arms": arms, "summary": summary, "results": results}, fh, indent=1)
    print(json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                      for k, v in summary.items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
