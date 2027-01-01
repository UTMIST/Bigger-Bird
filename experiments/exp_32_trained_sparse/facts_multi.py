"""1M follow-up-facts eval (exp 21 test set) for several DuoAttention dense fractions, one prefill per prompt.

Same 25 facts prompts + 10 long prompts as bigger_bird/runtime/fir/facts_1m.sbatch (bytes 4848732, start 5, n 25, long-n 10;
the cached prompts_mk1_4848732_5_25_10.pt). Each prompt is prefilled once into the 4-bit TurboKV cache; every arm
then restarts from the prefilled length and runs the whole conversation on Exp32Decoder (CUDA graph, FP8 weights):

  dense             dense_direct: all KV heads read the full cache (control; the stored dense baseline is 92/100)
  duo:<frac>        duo_direct: the top round(frac * 256) KV heads by trained gate alpha read the full cache, the
                    rest read sink + window only (LOSSY)
  <mode>:<frac>     any Exp32Decoder DuoAttention mode at that mask, e.g. duo_tree16:0.25, duo_chain5:0.25 (LOSSY;
                    token-identical to duo:<frac> on the same kernels), lossless_hier:0.25 (LOSSLESS)
  lossless_tree16, lossless_chain<g>   trained drafter + full-cache verify (LOSSLESS)

--sorted sorts each layer's KV heads by alpha and decodes with attn="prefix" (prefix_attend.py); speculative and
lossless arms need --drafter. Arms are fixed up front; nothing here is tuned on these prompts.

  python -m experiments.exp_32_trained_sparse.facts_multi --gates gates_nemotron.pt \
      --arms dense duo:0.375 duo:0.25 duo:0.1875 duo:0.125 --tag facts_1m_exp32_multi
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok
from experiments.exp_21_kascade.eval_decode import final_number
from experiments.exp_21_kascade.eval_facts import DEPTHS, hit, load_prompts
from experiments.exp_32_trained_sparse.bench_and_eval import ATTN, Exp32Chat, _decode_summary, _parse_arm
from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
from experiments.exp_32_trained_sparse.doc_data import last_number
from experiments.exp_32_trained_sparse.prefix_attend import floor_mask, prefix_mask
from experiments.exp_32_trained_sparse.synth_data import build_synthetic_prompt
from experiments.exp_32_trained_sparse.train_gates import make_head_dense_mask


def arm_options(name):
    """'duo:0.25/w2048/f1/ans' -> ('duo:0.25', window or None, floor, ans). Options:
    /w<N>  streaming window N tokens for this arm (default: --window)
    /f<k>  at least k dense KV heads in every layer, inside the same total budget (prefix_attend.floor_mask)
    /ans   once the GENERATED text contains 'answer is', rewind there and finish the answer with all heads
           dense (dense_direct, or lossless_chain<g> for duo_chain<g>); prompt text never triggers it.
           Format-specific: 'answer is' is the output format LONG_ASK asks for (a diagnostic, not a method)
    /c<p>, /k<K>  trigger-free confidence switch, see switch_options (parsed there, ignored here)"""
    base, *mods = name.split("/")
    window, floor, ans = None, 0, False
    for m in mods:
        if m == "ans":
            ans = True
        elif m[:1] in ("c", "k") and _num(m[1:]):
            continue
        elif m[:1] == "w" and m[1:].isdigit():
            window = int(m[1:])
        elif m[:1] == "f" and m[1:].isdigit():
            floor = int(m[1:])
        else:
            raise ValueError(f"unknown arm option {m!r} in {name!r}")
    return base, window, floor, ans


def _num(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def switch_options(name):
    """'duo:0.25/c0.5/k4' -> (tau 0.5, K 4); (None, 1) without /c. Trigger-free confidence switch: every token
    the DuoAttention arm emits with top-1 probability < tau is discarded and that position, plus the next K - 1
    tokens, is decoded with every head dense; then the arm continues sparse."""
    tau, k = None, 1
    for m in name.split("/")[1:]:
        if m[:1] == "c" and _num(m[1:]):
            tau = float(m[1:])
        elif m[:1] == "k" and _num(m[1:]):
            k = int(m[1:])
    if k < 1 or (tau is not None and not 0.0 < tau < 1.0):
        raise ValueError(f"bad switch options in {name!r}")
    return tau, k


def parse_arm(name, alpha, sorted_heads=False):
    """Arm name -> (decoder mode, full_dense, head mask or None)."""
    base, _, floor, _ = arm_options(name)
    if base == "dense":
        return "dense_direct", True, None
    arm, _, frac = base.partition(":")
    arm = "duo_direct" if arm == "duo" else arm
    mode, full_dense, _ = _parse_arm(arm)
    if not frac:
        if not full_dense:
            raise ValueError(f"arm {name!r} needs a dense fraction")
        return mode, True, None
    if floor:
        mask = floor_mask(alpha, float(frac), floor)
    else:
        mask = (prefix_mask if sorted_heads else make_head_dense_mask)(alpha, float(frac))
    return mode, full_dense, mask


def dense_mode_of(mode):
    """The all-heads-dense counterpart of a DuoAttention mode (for /ans)."""
    if isinstance(mode, tuple) and mode[0] == "duo_chain":
        return ("lossless_chain", mode[1])
    return "dense_direct"


TRIGGER = "answer is"


class AnsChat(Exp32Chat):
    """Exp32Chat that decodes with the DuoAttention mask until the generated text contains TRIGGER, then rewinds to
    the token that completed it and finishes the turn with every head dense."""

    def answer(self, first, max_new, chunk=16):
        dec, tok = self.dec, self.tok
        dec.feed(first)
        if first in self.eos:
            return [first]
        out, mode, switched = [first], self.mode, False
        while len(out) < max_new:
            n = min(chunk, max_new - len(out))
            toks, info = dec.generate(n, self.eos, mode=mode, graph=True)
            self.stats.append({"gen_tokens": len(toks), "decode_s": info["seconds"],
                               "ms_per_token": 1000.0 * info["seconds"] / max(len(toks), 1),
                               "rounds": info["rounds"], "emitted": info["emitted"],
                               "tokens_per_verify": info["tokens_per_verify"], "append_tokens": 0,
                               "append_ms_per_token": None, "dense": switched})
            if not switched:
                for j in range(len(toks)):
                    if TRIGGER in tok.decode(out[1:] + toks[:j + 1], skip_special_tokens=True).lower():
                        keep = toks[:j + 1]
                        if len(keep) < len(toks):
                            dec.rewind_to(int(dec.step_i) - (len(toks) - len(keep)), keep[-1])
                        toks, switched, mode = keep, True, dense_mode_of(self.mode)
                        self.switch_at = len(out) + len(keep)
                        break
            out += toks
            if self.eos.intersection(toks) or (not toks):
                break
        return out


class ConfChat(Exp32Chat):
    """Trigger-free dense switch: decode with the DuoAttention mode in chunks; the first emitted token whose top-1
    probability (decoder.conf_out) is below tau is thrown away, and from that position K tokens are decoded with
    every head dense (dense_direct, or lossless_chain<g> for duo_chain<g>); then sparse decoding resumes. No text
    pattern is involved. ms/token counts every forward, including the discarded sparse tokens."""

    def __init__(self, *args, tau, k=1, **kw):
        super().__init__(*args, **kw)
        self.tau, self.k = tau, k
        self.events = 0
        self.dense_tokens = 0

    def _gen(self, n, mode, dense):
        dec = self.dec
        s0 = int(dec.step_i)
        toks, info = dec.generate(n, self.eos, mode=mode, graph=True)
        conf = dec.conf_out[s0:s0 + len(toks)].tolist()
        self.stats.append({"gen_tokens": len(toks), "decode_s": info["seconds"],
                           "ms_per_token": 1000.0 * info["seconds"] / max(len(toks), 1),
                           "rounds": info["rounds"], "emitted": info["emitted"],
                           "tokens_per_verify": info["tokens_per_verify"], "append_tokens": 0,
                           "append_ms_per_token": None, "dense": dense})
        return s0, toks, conf

    def answer(self, first, max_new, chunk=16):
        dec = self.dec
        dec.feed(first)
        if first in self.eos:
            return [first]
        out, dmode = [first], dense_mode_of(self.mode)
        while len(out) < max_new:
            s0, toks, conf = self._gen(min(chunk, max_new - len(out)), self.mode, False)
            j = next((i for i, c in enumerate(conf) if c < self.tau), None)
            if j is not None:
                keep = toks[:j]
                dec.rewind_to(s0 + j, keep[-1] if keep else out[-1])
                self.stats[-1]["gen_tokens"] = len(keep)          # the discarded tokens still count in decode_s
                out += keep
                self.events += 1
                _, toks, _ = self._gen(min(self.k, max_new - len(out)), dmode, True)
                self.dense_tokens += len(toks)
            out += toks
            if self.eos.intersection(toks) or not toks:
                break
        return out


@torch.inference_mode()
def save_state(dec):
    return dec._save(), [t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next)]


@torch.inference_mode()
def restore_state(dec, st):
    dec._restore(st[0])
    for t, s in zip((dec.tr_next, dec.bi_next, dec.tri_next), st[1]):
        t.copy_(s)


@torch.inference_mode()
def run_arm(dec, tok, eos, arm, alpha, base, row, test, long_max, sorted_heads=False):
    """Reset `dec` to the saved prefilled state `base` and run one conversation for `arm`."""
    mode, full_dense, mask = parse_arm(arm, alpha, sorted_heads)
    _, window, _, ans = arm_options(arm)
    dec.window = window or dec.default_window
    dec.set_head_dense(mask)
    restore_state(dec, base)
    t1 = time.perf_counter()
    dec.capture("duo_tree16" if mode == "lossless_hier" else mode)
    restore_state(dec, base)
    capture_s = time.perf_counter() - t1
    tau, k = switch_options(arm)
    if tau is not None:
        chat = ConfChat(dec, tok, eos, mode=mode, full_dense=full_dense, tau=tau, k=k)
    else:
        chat = (AnsChat if ans else Exp32Chat)(dec, tok, eos, mode=mode, full_dense=full_dense)
    first = int(dec.token)
    if test == "facts":
        q1 = chat.answer(first, 32)
        res = {"needle": hit(tok.decode(q1, skip_special_tokens=True), row["answer"]),
               "needle_output": tok.decode(q1, skip_special_tokens=True), "facts": []}
        last = q1[-1]
        for depth, question, answer in row["facts"]:
            ids = chat.ask(last, question, 32)
            text = tok.decode(ids, skip_special_tokens=True)
            res["facts"].append({"depth": depth, "question": question, "answer": answer,
                                 "output": text, "correct": hit(text, answer)})
            last = ids[-1]
    else:
        out = chat.answer(first, long_max)
        text = tok.decode(out, skip_special_tokens=True)
        num = (last_number if row.get("score") == "last_number" else final_number)(text)
        res = {"output": text[-200:], "gen_tokens": len(out), "final_number": num,
               "correct": num == row["answer"], "switch_at": getattr(chat, "switch_at", None)}
    if tau is not None:
        res.update(dense_events=chat.events, dense_tokens=chat.dense_tokens)
    res.update(capture_s=round(capture_s, 2), decode=chat.stats, **_decode_summary(chat.stats),
               dense_heads=int(dec.full_dense.sum() if mask is None else mask.sum()), window=dec.window)
    dec.window = dec.default_window
    return res


def eos_ids(tok, model):
    eos = {tok.eos_token_id}
    g = model.generation_config.eos_token_id
    eos.update([g] if isinstance(g, int) else (g or []))
    return eos


@torch.inference_mode()
def preflight(model, tok, eos, arms, alpha, dec_kw, sorted_heads=False):
    """Run every arm for a few tokens on a short disjoint synthetic prompt so a crash shows up in seconds."""
    item = build_synthetic_prompt(tok, 16384, seed=99901, n_facts=2, split="val")
    ids = torch.tensor(item["prompt_ids"], dtype=torch.long, device="cuda")[None]
    dec, _ = Exp32Decoder.from_prefill(model, ids, 256, bits=4, **dec_kw)
    base = save_state(dec)
    for arm in arms:
        mode, _, mask = parse_arm(arm, alpha, sorted_heads)
        dec.window = arm_options(arm)[1] or dec.default_window
        dec.set_head_dense(mask)
        restore_state(dec, base)
        toks, info = dec.generate(16, eos, mode=mode, graph=True)
        dec.window = dec.default_window
        print(f"[preflight] {arm}: {len(toks)} toks {1000 * info['seconds'] / max(len(toks), 1):.2f} ms/tok "
              f"{tok.decode(toks)!r}", flush=True)
    del dec
    gc.collect()
    torch.cuda.empty_cache()


def summarize(report, arms):
    out = {}
    for arm in arms:
        f, lg = report["facts"][arm], report["long"][arm]
        out[arm] = {
            "needle": f"{sum(r['needle'] for r in f)}/{len(f)}",
            "facts": f"{sum(x['correct'] for r in f for x in r['facts'])}/{4 * len(f)}",
            "long": f"{sum(r['correct'] for r in lg)}/{len(lg)}",
            "long_same_number_as_dense": (f"{sum(r.get('final_number') == d.get('final_number') for r, d in zip(lg, report['long']['dense']))}/{len(lg)}"
                                          if "dense" in report["long"] else None),
            "dense_heads": f[0]["dense_heads"] if f else None,
            "decode_all": _decode_summary([d for r in f + lg for d in r["decode"]]),
            "decode_facts": _decode_summary([d for r in f for d in r["decode"]]),
            "decode_long": _decode_summary([d for r in lg for d in r["decode"]]),
        }
        rows = f + lg
        if rows and "dense_events" in rows[0]:
            gen = sum(d["gen_tokens"] for r in rows for d in r["decode"])
            out[arm]["dense_token_frac"] = round(sum(r["dense_tokens"] for r in rows) / max(gen, 1), 3)
            out[arm]["dense_token_frac_long"] = round(sum(r["dense_tokens"] for r in lg) / max(
                sum(d["gen_tokens"] for r in lg for d in r["decode"]), 1), 3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", required=True)
    ap.add_argument("--arms", nargs="+", default=["dense", "duo:0.375", "duo:0.25", "duo:0.1875", "duo:0.125"])
    ap.add_argument("--sorted", action="store_true", help="sort KV heads by alpha and use attn='prefix'")
    ap.add_argument("--drafter", default=None, help="trained drafter checkpoint (speculative / lossless arms)")
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--bytes", type=int, default=4848732)
    ap.add_argument("--start", type=int, default=5)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--long-n", type=int, default=10)
    ap.add_argument("--long-max", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N facts and N long prompts")
    ap.add_argument("--prompt-set", choices=["test", "val", "doc"], default="test",
                    help="test = exp 21 set (seed 42, start 5); val = long_data RULER set with --val-seed; doc = "
                         "doc_data.py disjoint-corpus set (no RULER / essay text; tuning for the confidence switch)")
    ap.add_argument("--doc-target", type=int, default=1040000)
    ap.add_argument("--doc-n", type=int, default=8)
    ap.add_argument("--doc-seed", type=int, default=5150)
    ap.add_argument("--val-seed", type=int, default=2002)
    ap.add_argument("--val-n", type=int, default=10)
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_32")
    ap.add_argument("--tag", default="facts_1m_exp32_multi")
    a = ap.parse_args(argv)

    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8
    from bigger_bird.runtime.model_config import model_metadata

    alpha = torch.load(a.gates, map_location="cpu")["alpha"]
    tok = load_tok(MODEL)
    if a.prompt_set == "doc":
        from experiments.exp_32_trained_sparse import doc_data
        prompts, prompt_path = doc_data.load_or_build(tok, a.out_dir, target=a.doc_target, n=a.doc_n,
                                                      seed=a.doc_seed)
    elif a.prompt_set == "val":
        from experiments.exp_32_trained_sparse.long_data import load_or_build
        prompts, prompt_path = load_or_build(tok, a.out_dir, split="val", nbytes=a.bytes, n=a.val_n, seed=a.val_seed)
    else:
        prompts, prompt_path = load_prompts(tok, argparse.Namespace(bytes=a.bytes, start=a.start, n=a.n,
                                                                    long_n=a.long_n))
    model = load_model()
    if a.sorted:
        from experiments.exp_32_trained_sparse.prefix_attend import sort_kv_heads
        alpha, _ = sort_kv_heads(model, alpha)
    install_fp8(model)
    rd.install(model, "vs", **ATTN)
    eos = eos_ids(tok, model)
    dec_kw = {"sink": a.sink, "window": a.window, "attn": "prefix" if a.sorted else "indexed"}
    if a.drafter:
        from experiments.exp_32_trained_sparse.drafter import load_drafter_from_packed
        ck = torch.load(a.drafter, map_location="cpu")
        dec_kw.update(drafter=load_drafter_from_packed(ck, device="cuda", dtype=torch.bfloat16),
                      shortlist_ids=ck.get("shortlist_32k"))
    preflight(model, tok, eos, a.arms, alpha, dec_kw, a.sorted)

    out_path = Path(a.out_dir) / f"{a.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"prompts": str(prompt_path), "gates": a.gates, "arms": a.arms, "sink": a.sink, "window": a.window,
              "sorted_heads": a.sorted, "attn": dec_kw["attn"], "drafter": a.drafter,
              "kv_bits": 4, "fp8": True, "gpu": torch.cuda.get_device_name(0), "model": model_metadata(),
              "depths": DEPTHS, "facts": {x: [] for x in a.arms}, "long": {x: [] for x in a.arms}}
    facts_rows = prompts[:a.limit] if a.limit else prompts
    long_rows = [r for r in prompts if "long_ids" in r]
    long_rows = long_rows[:a.limit] if a.limit else long_rows
    jobs = [("facts", r) for r in facts_rows] + [("long", r) for r in long_rows]
    t_all = time.perf_counter()
    for test, row in jobs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ids = row["facts_ids" if test == "facts" else "long_ids"].long()[None].cuda()
        n = ids.shape[1]
        max_new = 4 * 32 + 32 + 512 if test == "facts" else a.long_max + 16
        dec, prefill_s = Exp32Decoder.from_prefill(model, ids, max_new, bits=4, **dec_kw)
        base = save_state(dec)
        line = []
        for arm in a.arms:
            res = run_arm(dec, tok, eos, arm, alpha, base, row, test, a.long_max, a.sorted)
            res.update(idx=row["idx"], tokens=n, prefill_s=round(prefill_s, 2),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            report[test][arm].append(res)
            score = (f"n={int(res['needle'])} f={sum(x['correct'] for x in res['facts'])}/4" if test == "facts"
                     else f"ok={int(res['correct'])}")
            if "dense_events" in res:
                score += f" sw={res['dense_events']}"
            line.append(f"{arm}[{score} {res['ms_per_token']:.1f}ms tpv={res['tokens_per_verify']:.2f}]")
        print(f"{test} idx={row['idx']} n={n} prefill={prefill_s:.0f}s " + " ".join(line), flush=True)
        del dec
        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        report["summary"] = summarize(report, a.arms)
        out_path.write_text(json.dumps(report, indent=1))
    for arm, s in report["summary"].items():
        print(f"== {arm} ({s['dense_heads']} dense heads): needle {s['needle']} facts {s['facts']} long {s['long']} "
              f"(same final number as dense {s['long_same_number_as_dense']}) "
              f"decode {s['decode_all']['ms_per_token']:.2f} ms/tok tpv {s['decode_all']['tokens_per_verify']:.2f}"
              + (f" dense tokens {s['dense_token_frac']:.1%} (long {s['dense_token_frac_long']:.1%})"
                 if "dense_token_frac" in s else ""),
              flush=True)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
