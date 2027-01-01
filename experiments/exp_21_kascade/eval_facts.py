"""Follow-up fact retention at long context: KV eviction budgets vs a compressed full cache.

Test A (facts): each ~1M-token multikey_1 prompt gets 4 planted facts with different templates (no look-alikes) at
15 / 35 / 55 / 80% of the haystack. One prefill, then a chat: the prompt's own needle question, then each fact in
turn (order shuffled per prompt). Every answer is scored by exact 6-digit / 7-digit match.
Test B (long): the question asks for a ~300-word summary before the answer; scored on the final number.

Arms
  evict   v3 + KV eviction keeping --keep routed keys per KV head (MEMORY_DEFAULTS pooling); one budget per run.
  turbo   v3 with no eviction over the TurboQuant-style compressed full cache (bigger_bird/attention/turbo_kv.py, --kv-bits).
          --landmark '<json>' decodes it with exp 24's landmark sparse attention instead of dense (config keys:
          bigger_bird.attention.turbo_kv.LANDMARK; decoder: experiments/exp_24_landmark_sparse/graph.py).
Decode is the CUDA-graph decoder (bigger_bird/attention/graph_decode.py) in both arms.
--decoder selfspec / plain-new (turbo, dense decode only) run the same conversation on exp 25's TurboSelfSpec
(experiments/exp_25_self_spec/turbo_self_spec.py) over the same prefilled 4-bit cache: "selfspec" = landmark-draft
self-speculation with --gamma drafts per verify, "plain-new" = its one-token plain step (causal_kernel + row-invariant
linears; selfspec is token-identical to it). Question turns are appended with TurboSelfSpec.extend (one plain step per
token, as Chat.ask does on the StaticDecoder). Each answer also records decode ms/token and tokens per verify.

  BB_MODEL=nemotron python -m experiments.exp_21_kascade.eval_facts --arm evict --keep 65536 \\
      --bytes 4848732 --start 5 --n 25 --long-n 10 --fp8 --tag facts_1m_evict
"""
import argparse
import gc
import hashlib
import json
import random
import re
import time

import torch

from experiments.exp_21_kascade.common import MODEL, OUT as EXP_OUT, QUANT, load_model, load_tok
from experiments.exp_21_kascade.eval_decode import LONG_ASK, final_number, turn_suffix
from bigger_bird.attention import attention as rd
from bigger_bird.attention import graph_decode
from bigger_bird.runtime.model_config import model_metadata
from bigger_bird.eval.niah import prepare_task

OUT = EXP_OUT / "phase5"
ATTN = {"sink": 64, "window": 16384, "vertical": 512, "exact_tail": 256}
EVICT = {"kv_evict": True, "evict_pool": 8}
COLORS = ["blue", "green", "red", "yellow", "orange", "purple", "silver", "black", "white", "brown"]
ANIMALS = ["otter", "falcon", "badger", "heron", "lynx", "walrus", "gecko", "bison", "marmot", "ibis"]
RIVERS = ["Danube", "Mekong", "Yukon", "Volga", "Orinoco", "Zambezi", "Rhine", "Murray", "Indus", "Loire"]
PLANETS = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto", "Ceres", "Eris"]
TEMPLATES = [
    (COLORS, "The access code for the {} locker is {}.", "What is the access code for the {} locker?"),
    (ANIMALS, "The serial number of the {} printer is {}.", "What is the serial number of the {} printer?"),
    (RIVERS, "The ticket number for the {} ferry is {}.", "What is the ticket number for the {} ferry?"),
    (PLANETS, "The PIN for the {} account is {}.", "What is the PIN for the {} account?"),
]
DEPTHS = (0.15, 0.35, 0.55, 0.80)


def plant_facts(text, idx):
    """Insert one fact per template at DEPTHS of the user turn. Returns (text, [(depth, question, answer)])."""
    rng = random.Random(7000 + idx)
    lo = text.index("<|start_header_id|>user<|end_header_id|>")
    hi = text.rindex("<|eot_id|><|start_header_id|>assistant")
    facts, inserts = [], []
    for depth, (names, fact, question) in zip(DEPTHS, rng.sample(TEMPLATES, len(TEMPLATES))):
        name, code = rng.choice(names), str(rng.randrange(100000, 1000000))
        at = text.index(". ", lo + int((hi - lo) * depth)) + 2
        inserts.append((at, fact.format(name, code) + " "))
        facts.append((depth, question.format(name) + " The answer is:", code))
    for at, s in sorted(inserts, reverse=True):            # back to front so earlier offsets stay valid
        text = text[:at] + s + text[at:]
    rng.shuffle(facts)
    return text, facts


def hit(out, answer):
    return answer in re.sub(r"[\s,]", "", out)


class Chat:
    """A greedy conversation on a StaticDecoder loaded with a prefilled cache."""

    def __init__(self, dec, tok, eos):
        self.dec, self.tok, self.eos = dec, tok, eos

    def answer(self, first, max_new):
        self.dec.feed(first)
        toks, _ = self.dec.generate(max_new - 1, self.eos)
        return [first] + toks

    def turn_ids(self, last, question):
        """Token ids of the next user turn. The pending last answer token is replaced by them (never written):
        after an EOS the turn starts at the next header, otherwise with the end-of-turn text."""
        end_turn, suffix = turn_suffix(self.tok, question)
        ids = ([] if last in self.eos else self.tok(end_turn, add_special_tokens=False)["input_ids"])
        return ids + self.tok(suffix, add_special_tokens=False)["input_ids"]

    def append(self, ids):
        for i in ids:
            self.dec.feed(i)
            self.dec.run(1)

    def ask(self, last, question, max_new):
        self.append(self.turn_ids(last, question))
        return self.answer(int(self.dec.token), max_new)


class SpecChat(Chat):
    """The same conversation on exp 25's TurboSelfSpec: gamma 0 = its plain one-token step (PLAIN_TREE), else
    self-speculative rounds of `gamma` landmark drafts + one verify. `stats` gets one record per answer."""

    def __init__(self, dec, tok, eos, gamma):
        super().__init__(dec, tok, eos)
        self.gamma, self.stats, self._append_ms = gamma, [], None

    def answer(self, first, max_new):
        from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE
        self.dec.feed(first)
        toks, info = self.dec.generate(max_new - 1, self.eos, gamma=self.gamma or PLAIN_TREE)
        n = max(len(toks), 1)
        acc = info["accepted"]
        self.stats.append({"gen_tokens": len(toks), "decode_s": info["seconds"], "ms_per_token": 1000 * info["seconds"] / n,
                           "rounds": info["rounds"], "emitted": info["emitted"],
                           "tokens_per_verify": sum(a + 1 for a in acc) / len(acc) if acc else None,
                           "append_tokens": self._append_ms[0] if self._append_ms else 0,
                           "append_ms_per_token": self._append_ms[1] if self._append_ms else None})
        self._append_ms = None
        return [first] + toks

    def append(self, ids):
        sync = torch.cuda.synchronize if self.dec.dev.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        self.dec.extend(ids)
        sync()
        self._append_ms = (len(ids), 1000 * (time.perf_counter() - t0) / max(len(ids), 1))


class FastSpecChat(Chat):
    """The same conversation on exp 31's FastSpecDecoder: gamma 0 = its plain one-token step, else
    single-pass verify-harvested working-set + 1-vector residual-tail self-speculation (chain or hierarchical)."""

    def __init__(self, dec, tok, eos, gamma, n_dfwd=None, hier_k=1, tree_sib=0, ext=None, lsfx=None):
        super().__init__(dec, tok, eos)
        self.ext = tuple(ext) if ext else None                # exp 33 drafter rounds (dec.attach_drafter)
        self.lsfx = tuple(lsfx) if lsfx else None             # exp 31 hit-gated suffix round (needs ext=(k, D, 15, 0))
        self.gamma = int(gamma)
        self.n_dfwd = n_dfwd if (self.gamma > 0 and n_dfwd and n_dfwd > 0 and hier_k > 1) else None
        self.hier_k = int(hier_k) if self.n_dfwd is not None else 1
        self.tree_sib = int(tree_sib) if self.n_dfwd is not None else 0
        self.stats, self._append_ms = [], None
        if hasattr(dec, "warm_extend"):
            dec.warm_extend()                    # first-turn extend() shapes off the timed append (untimed here)

    def answer(self, first, max_new):
        self.dec.feed(first)
        if self.ext:
            toks, info = self.dec.generate(max_new - 1, self.eos, graph=True, ext=self.ext, lsfx=self.lsfx)
        else:
            toks, info = self.dec.generate(max_new - 1, self.eos, gamma=self.gamma,
                                           n_dfwd=self.n_dfwd, hier_k=self.hier_k, graph=True, tree_sib=self.tree_sib)
        n = max(len(toks), 1)
        acc = info["accepted"]
        self.stats.append({"gen_tokens": len(toks), "decode_s": info["seconds"], "ms_per_token": 1000 * info["seconds"] / n,
                           "rounds": info["rounds"], "emitted": info["emitted"],
                           "tokens_per_verify": sum(a + 1 for a in acc) / len(acc) if acc else None,
                           "append_tokens": self._append_ms[0] if self._append_ms else 0,
                           "append_ms_per_token": self._append_ms[1] if self._append_ms else None})
        self._append_ms = None
        return [first] + toks

    def append(self, ids):
        sync = torch.cuda.synchronize if self.dec.dev.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        self.dec.extend(ids, graph=True)
        sync()
        self._append_ms = (len(ids), 1000 * (time.perf_counter() - t0) / max(len(ids), 1))


def decode_summary(stats):
    """Totals over SpecChat answer records: ms per kept token (all answers' decode time / kept tokens, so tokens a
    round emits past EOS or the answer limit count as overhead) and tokens per verify (tokens emitted by verify
    rounds / rounds; None for the plain step)."""
    toks, secs = sum(s["gen_tokens"] for s in stats), sum(s["decode_s"] for s in stats)
    spec = [s for s in stats if s["tokens_per_verify"] is not None]
    rounds = sum(s["rounds"] for s in spec)
    return {"gen_tokens_total": toks, "ms_per_token": 1000 * secs / max(toks, 1),
            "tokens_per_verify": sum(s["emitted"] for s in spec) / rounds if rounds else None}


def conversation(chat, row, facts, first):
    out = {"q1": chat.answer(first, 32)}
    res = {"needle": hit(chat.tok.decode(out["q1"], skip_special_tokens=True), row["answer"]), "facts": []}
    last = out["q1"][-1]
    for depth, question, answer in facts:
        ids = chat.ask(last, question, 32)
        text = chat.tok.decode(ids, skip_special_tokens=True)
        res["facts"].append({"depth": depth, "question": question, "answer": answer, "output": text,
                             "correct": hit(text, answer)})
        last = ids[-1]
    res["needle_output"] = chat.tok.decode(out["q1"], skip_special_tokens=True)
    return res


def drafter_arm(ext, lsfx=""):
    """(ext, lsfx) for the exp 33 drafter rounds from --ext "k,D,T,n_lookup" and --lsfx "g_long,n_long,g_short,n_short".
    On (the default since 2026-12-20, --lsfx 6,5,2,3): the hit-gated suffix round of exp 31 HANDOFF 0000L, as
    bench_honest's ext_k{k}_D{D}_T15_lsfx arm: ext=(k, D, 15, 0), where the suffix copy rows replace the n_lookup
    branch and the tree fills the rest of the 16 rows. Off ("", --no-lsfx): ext as given, lsfx None (the drafter-only
    arm the facts gate certified before, jobs 11893587 / 11893606). Lossless either way."""
    e = tuple(int(x) for x in str(ext).split(","))
    if not lsfx:
        return e, None
    lz = tuple(int(x) for x in str(lsfx).split(","))
    if len(e) < 2 or len(lz) != 4:
        raise ValueError(f"--lsfx needs --ext k,D[,...] and g_long,n_long,g_short,n_short, got {ext!r} / {lsfx!r}")
    return (e[0], e[1], 15, 0), lz


def load_prompts(tok, a):
    """Planted-fact and long-answer prompts as token ids, built once and cached on the volume (building ~1M-token
    prompts takes ~10-60 s each on CPU; run with --build-only in a CPU-only job first)."""
    path = OUT / f"prompts_mk1_{a.bytes}_{a.start}_{a.n}_{a.long_n}.pt"
    if path.exists():
        return torch.load(path), path
    import experiments.prefill.hard_1m_pilot  # noqa: F401  (fast byte decoder: ~5x faster prompt building)
    rows = prepare_task(tok, "niah_multikey_1", a.bytes, a.n, start=a.start)[0]
    prompts = []
    for i, row in enumerate(rows):
        text, facts = plant_facts(row["text"], row["idx"])
        item = {"idx": row["idx"], "answer": row["answer"], "facts": facts,
                "facts_ids": torch.tensor(tok(text, add_special_tokens=False)["input_ids"], dtype=torch.int32)}
        if i < a.long_n:
            long_text = row["text"].replace("? The answer is:", "?" + LONG_ASK, 1)
            item["long_ids"] = torch.tensor(tok(long_text, add_special_tokens=False)["input_ids"], dtype=torch.int32)
        item["sha256"] = hashlib.sha256(item["facts_ids"].numpy().tobytes()).hexdigest()
        prompts.append(item)
        print(f"built prompt idx={row['idx']} tokens={len(item['facts_ids'])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(prompts, path)
    return prompts, path


def main(argv=None, loaded=None):
    try:                                 # exp 31: Triton autotune choices identical across processes (every decoder)
        from experiments.exp_31_fast_spec.autotune_pin import enable as _pin_autotune
        _pin_autotune()
    except Exception as e:               # noqa: BLE001  (never block an eval on it)
        print(f"[eval_facts] autotune_pin not enabled: {e}", flush=True)
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["evict", "turbo"])
    p.add_argument("--keep", type=int, default=65536)   # 1M default: 85 vs 62 of 100 facts for 16384
    p.add_argument("--kv-bits", type=int, default=4)
    p.add_argument("--lloyd", action="store_true", help="turbo: Lloyd-Max codebook instead of the evenly spaced default")
    p.add_argument("--landmark", default=None,
                   help="turbo: landmark sparse decode config as JSON (keys of bigger_bird.attention.turbo_kv.LANDMARK)")
    p.add_argument("--bytes", type=int, default=4848732)
    p.add_argument("--start", type=int, default=5)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--long-n", type=int, default=10)
    p.add_argument("--long-max", type=int, default=384)
    p.add_argument("--attn", default=json.dumps(ATTN))
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--decoder", choices=["static", "selfspec", "plain-new", "fastspec", "fastspec-plain"],
                   default="static",
                   help="turbo: StaticDecoder (default), exp 25 TurboSelfSpec, or exp 31 FastSpecDecoder")
    p.add_argument("--gamma", type=int, default=2, help="--decoder selfspec/fastspec: drafts per verify")
    p.add_argument("--n-dfwd", type=int, default=4, help="--decoder fastspec: hierarchical draft forwards (0=chain)")
    p.add_argument("--hier-k", type=int, default=4, help="--decoder fastspec: lookahead tokens per draft forward")
    p.add_argument("--k-ws", type=int, default=16, help="--decoder fastspec: working-set blocks per KV head")
    p.add_argument("--read-kernel", choices=["cuda", "triton", "wg", "wg2"], default="cuda",
                   help="--decoder fastspec: verify/plain KV read kernel")
    p.add_argument("--tile-mode", default="auto", help="--decoder fastspec: fast_read tile_mode")
    p.add_argument("--tree-sib", type=int, default=0, help="--decoder fastspec: tree verify siblings (read-kernel wg)")
    p.add_argument("--draft-view", default="ws", choices=["ws", "evict"], help="--decoder fastspec: draft view")
    p.add_argument("--ev-keep", type=int, default=8192, help="--draft-view evict: prompt tokens kept")
    p.add_argument("--no-tail", action="store_true", help="--decoder fastspec: no 1-vector residual tail")
    p.add_argument("--linears", default="exp31", choices=["exp31", "splitk"], help="--decoder fastspec: FP8 linears")
    p.add_argument("--drafter", default=None, help="--decoder fastspec*: exp 33 EAGLE-3 checkpoint dir; the prompt's "
                   "last --prime-tail tokens are appended tapped to prime it (also for fastspec-plain, same state)")
    p.add_argument("--ext", default="4,8,12,3", help="--drafter: k,D,T,n_lookup drafter tree arm (with lsfx on, "
                   "only k,D are used: the round is ext=(k, D, 15, 0))")
    p.add_argument("--lsfx", default=None, help="--drafter: g_long,n_long,g_short,n_short of the hit-gated suffix "
                   "round (exp 31 HANDOFF 0000L). Default with --drafter: 6,5,2,3 (drafter_glue.DEFAULT_LSFX)")
    p.add_argument("--no-lsfx", dest="lsfx", action="store_const", const="", default=None,
                   help="--drafter: no suffix round, the drafter arm is --ext as given")
    p.add_argument("--prime-tail", type=int, default=1024)
    p.add_argument("--prefill-cache", default="off", choices=["on", "read", "off"],
                   help="--decoder fastspec*: reload / save the prompt prefill (exp 31 prefill_cache.PrefillCache, "
                        "set 'facts'); on = reload or compute + save, read = never save")
    p.add_argument("--draft", default=None,
                   help="--decoder selfspec: draft landmark view as JSON (default: exp 25 bench's DRAFT)")
    p.add_argument("--build-only", action="store_true", help="build and cache the prompts (CPU only), then exit")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    attn = json.loads(a.attn)
    landmark = None
    if a.landmark is not None:
        if a.arm != "turbo":
            p.error("--landmark needs --arm turbo")
        from bigger_bird.attention.turbo_kv import landmark_config
        landmark = landmark_config(json.loads(a.landmark))
    spec = None
    if a.decoder != "static":
        if a.arm != "turbo" or landmark is not None or a.lloyd:
            p.error("--decoder selfspec / plain-new / fastspec need --arm turbo, no --landmark, no --lloyd")
        if a.decoder in ("selfspec", "plain-new"):
            from experiments.exp_25_self_spec.bench_turbo_self_spec import DRAFT
            from bigger_bird.attention.turbo_kv import landmark_config
            spec = {"decoder": a.decoder, "gamma": a.gamma if a.decoder == "selfspec" else 0,
                    "draft": landmark_config(json.loads(a.draft) if a.draft else DRAFT)}
        else:
            is_fs_spec = a.decoder == "fastspec"
            spec = {"decoder": a.decoder, "gamma": a.gamma if is_fs_spec else 0,
                    "n_dfwd": a.n_dfwd if (is_fs_spec and a.n_dfwd > 0 and a.hier_k > 1) else None,
                    "hier_k": a.hier_k if (is_fs_spec and a.n_dfwd > 0 and a.hier_k > 1) else 1,
                    "k_ws": a.k_ws, "read_kernel": a.read_kernel, "tile_mode": a.tile_mode,
                    "tree_sib": a.tree_sib if is_fs_spec else 0, "draft_view": a.draft_view,
                    "ev_keep": a.ev_keep if a.draft_view == "evict" else 0, "residual_tail": not a.no_tail,
                    "linears": a.linears, "drafter": a.drafter, "prime_tail": a.prime_tail if a.drafter else 0,
                    "ext": None, "lsfx": None}
            if a.drafter and is_fs_spec:
                if a.lsfx is None:
                    from experiments.exp_31_fast_spec.drafter_glue import DEFAULT_LSFX
                    a.lsfx = ",".join(map(str, DEFAULT_LSFX))
                ext, lsfx = drafter_arm(a.ext, a.lsfx)
                spec["ext"], spec["lsfx"] = list(ext), (list(lsfx) if lsfx else None)
            elif a.lsfx:
                p.error("--lsfx needs --decoder fastspec and --drafter")
    tok = loaded[0] if loaded else load_tok(MODEL)
    prompts, prompt_path = load_prompts(tok, a)
    if a.build_only:
        print(f"PROMPTS {prompt_path} ({len(prompts)} prompts)", flush=True)
        return
    model = loaded[1] if loaded else load_model()
    if a.fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    drafter_rt = None
    if spec is not None and spec.get("drafter"):
        from experiments.exp_31_fast_spec.drafter_glue import load_drafter
        drafter_rt = load_drafter(model, spec["drafter"])
    eos = {tok.eos_token_id, *([model.generation_config.eos_token_id] if isinstance(model.generation_config.eos_token_id, int)
                                else model.generation_config.eos_token_id or [])}
    if a.arm == "evict":
        rd.install(model, "vs", **{**attn, **EVICT, "evict_keep": a.keep})
        arms = [f"evict{a.keep}"]
    else:
        rd.install(model, "vs", **attn)
        if spec is None:
            spec_tag = ""
        elif spec["decoder"] in ("fastspec", "fastspec-plain"):
            if spec.get("ext"):
                spec_tag = "_fastspec_ext_k{}_D{}_T{}_l{}".format(*spec["ext"])
                if spec.get("lsfx"):
                    spec_tag += "_lsfx" + "_".join(map(str, spec["lsfx"]))
            elif spec["gamma"]:
                spec_tag = (f"_fastspec_g{spec['gamma']}" + (f"_d{spec['n_dfwd']}" if spec["n_dfwd"] else "")
                            + (f"_s{spec['tree_sib']}" if spec["tree_sib"] else ""))
            else:
                spec_tag = "_fastspec_plain"
        else:
            spec_tag = f"_selfspec_g{spec['gamma']}" if spec["gamma"] else "_plainnew"
        arms = [f"turbo{a.kv_bits}" + ("" if a.lloyd else "u")
                + ("" if landmark is None else f"_lm{landmark['C']}x{landmark['budget']}")
                + spec_tag]
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"prompts": str(prompt_path), "arm": a.arm, "arms": arms, "keep": a.keep, "kv_bits": a.kv_bits, "attn": attn,
              "landmark": landmark, "spec": spec, "fp8": a.fp8, "quant": QUANT,
              "gpu": torch.cuda.get_device_name(0), "model": model_metadata(), "depths": DEPTHS,
              "facts": {x: [] for x in arms}, "long": {x: [] for x in arms}}
    path = OUT / f"{a.tag}.json"
    jobs = [("facts", r) for r in prompts] + [("long", r) for r in prompts if "long_ids" in r]
    pcache = None                    # exp 31 prefill cache (fastspec decoders), one object: its background writer
    if a.prefill_cache != "off" and spec is not None and spec["decoder"] in ("fastspec", "fastspec-plain"):
        from experiments.exp_31_fast_spec.prefill_cache import PrefillCache
        pcache = PrefillCache("facts", attn_tag={"rd": "vs", "attn": attn, "arm": a.arm, "keep": a.keep,
                                                 "evict": EVICT if a.arm == "evict" else None},
                              tokenizer=getattr(tok, "name_or_path", None), save=a.prefill_cache == "on",
                              async_save=True)                    # the disk write overlaps the decode
    dec = out = chat = None
    for test, row in jobs:
        # free the previous prompt's decoder (also held by `chat`) and logits before reading the next ~1M prompt
        dec = out = chat = None
        graph_decode._DECODERS.clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        facts = row["facts"] if test == "facts" else None
        ids = row["facts_ids" if test == "facts" else "long_ids"].long()[None].cuda()
        n = ids.shape[1]
        max_new = 4 * 32 + 32 + 512 if test == "facts" else a.long_max + 16
        t0 = time.perf_counter()
        with torch.inference_mode():
            if spec is not None and spec["decoder"] in ("fastspec", "fastspec-plain"):
                from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
                fkw = dict(gammas=[spec["gamma"]] if spec["gamma"] else [],
                           bits=a.kv_bits, k_ws=spec["k_ws"], sink=128, window=256, ema_decay=0.85,
                           rb=64, fp8_draft_head=True, residual_tail=spec["residual_tail"],
                           read_kernel=spec["read_kernel"], tile_mode=spec["tile_mode"], draft_view=spec["draft_view"],
                           ev_keep=spec["ev_keep"], linears=spec["linears"])
                if pcache is not None:
                    fkw["prefill_cache"] = pcache
                if spec.get("lsfx"):
                    fkw["suffix_lookup"] = True      # online suffix index over prompt + output (exp 31 0000L)
                if spec.get("drafter"):
                    from experiments.exp_31_fast_spec.drafter_glue import prefill_with_drafter
                    dec, prefill_s, prime_s, first = prefill_with_drafter(model, ids, drafter_rt, max_new,
                                                                          tail=spec["prime_tail"], **fkw)
                else:
                    dec, prefill_s = FastSpecDecoder.from_prefill(model, ids, max_new, **fkw)
                    first = int(dec.token)
                t1 = time.perf_counter()
                dec.capture(0)
                if spec.get("ext"):
                    dec.capture(("ext",) + tuple(spec["ext"])
                                + ((("lsfx",) + tuple(spec["lsfx"])) if spec.get("lsfx") else ()))
                elif spec["gamma"]:
                    key = (spec["gamma"], spec["n_dfwd"], spec["hier_k"]) if spec["n_dfwd"] else spec["gamma"]
                    if spec["tree_sib"]:
                        key = ("tree", spec["gamma"], spec["n_dfwd"], spec["hier_k"], spec["tree_sib"])
                    dec.capture(key)
                    dec.prime_working_set()
                capture_s = time.perf_counter() - t1
            elif spec is not None:
                from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE, TurboSelfSpec
                dec, prefill_s = TurboSelfSpec.from_prefill(model, ids, max_new, landmark=spec["draft"],
                                                            gamma=[spec["gamma"]] if spec["gamma"] else [],
                                                            bits=a.kv_bits)
                first = int(dec.token)
                t1 = time.perf_counter()
                for g in [PLAIN_TREE] + ([spec["gamma"]] if spec["gamma"] else []):
                    dec.capture(g)                     # outside the timed answers
                capture_s = time.perf_counter() - t1
            elif landmark is not None:
                from experiments.exp_24_landmark_sparse.graph import landmark_prefill
                dec, out, prefill_s = landmark_prefill(model, ids, max_new, landmark, bits=a.kv_bits,
                                                       uniform=not a.lloyd)
            else:
                dec, out, prefill_s = graph_decode.graph_prefill(model, ids, max_new,
                                                                 turbo_bits=a.kv_bits if a.arm == "turbo" else 0,
                                                                 turbo_uniform=not a.lloyd)
            if spec is None:
                first = out.logits[0, -1].argmax().item()
            for name in arms:
                if spec is not None and spec["decoder"] in ("fastspec", "fastspec-plain"):
                    chat = FastSpecChat(dec, tok, eos, spec["gamma"], spec["n_dfwd"], spec["hier_k"], spec["tree_sib"],
                                        ext=spec.get("ext"), lsfx=spec.get("lsfx"))
                elif spec is not None:
                    chat = SpecChat(dec, tok, eos, spec["gamma"])
                else:
                    if dec.graph is None:
                        dec.capture()
                    chat = Chat(dec, tok, eos)
                if test == "facts":
                    res = conversation(chat, row, facts, first)
                else:
                    ids_out = chat.answer(first, a.long_max)
                    textout = tok.decode(ids_out, skip_special_tokens=True)
                    res = {"output": textout[-200:], "gen_tokens": len(ids_out),
                           "correct": final_number(textout) == row["answer"],
                           # output keeps the last 200 characters; the hash pins the whole answer for exact diffs
                           "ids_sha256": hashlib.sha256(str(list(map(int, ids_out))).encode()).hexdigest()[:16]}
                res.update(idx=row["idx"], tokens=n, prefill_s=prefill_s, peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                           kept=dec.length.item() if a.arm == "evict" else None)
                if pcache is not None:
                    res.update(prefill_cache=dict(pcache.last))
                if spec is not None:
                    res.update(decode=chat.stats, capture_s=capture_s, **decode_summary(chat.stats))
                report[test][name].append(res)
                if test == "facts":
                    print(f"{test} {name} idx={row['idx']} needle={res['needle']} facts="
                          f"{sum(f['correct'] for f in res['facts'])}/4 prefill={prefill_s:.0f}s "
                          f"peak={res['peak_gb']:.1f}GB", flush=True)
                else:
                    print(f"{test} {name} idx={row['idx']} correct={res['correct']} gen={res['gen_tokens']}", flush=True)
                if spec is not None:
                    print(f"   decode {res['ms_per_token']:.2f} ms/tok over {res['gen_tokens_total']} tokens"
                          + ("" if res["tokens_per_verify"] is None else f", {res['tokens_per_verify']:.2f} tok/verify"),
                          flush=True)
        report["elapsed_s"] = report.get("elapsed_s", 0) + time.perf_counter() - t0
        path.write_text(json.dumps(report, indent=1))
    if pcache is not None:
        pcache.flush()                                                  # the last background cache write
    for name in arms:
        f = report["facts"][name]
        if spec is not None:
            s = decode_summary([d for r in f + report["long"][name] for d in r["decode"]])
            sf = decode_summary([d for r in f for d in r["decode"]])
            sl = decode_summary([d for r in report["long"][name] for d in r["decode"]])
            report.setdefault("decode_summary", {})[name] = s
            report.setdefault("decode_summary_facts", {})[name] = sf
            report.setdefault("decode_summary_long", {})[name] = sl
            path.write_text(json.dumps(report, indent=1))
            print(f"== {name}: decode {s['ms_per_token']:.2f} ms/tok over {s['gen_tokens_total']} tokens"
                  + ("" if s["tokens_per_verify"] is None else f", {s['tokens_per_verify']:.2f} tok/verify")
                  + f" [facts: {sf['ms_per_token']:.2f} ms/tok, long: {sl['ms_per_token']:.2f} ms/tok]", flush=True)
        print(f"== {name}: needle {sum(r['needle'] for r in f)}/{len(f)}  facts "
              f"{sum(x['correct'] for r in f for x in r['facts'])}/{4 * len(f)}  long "
              f"{sum(r['correct'] for r in report['long'][name])}/{len(report['long'][name])}", flush=True)


if __name__ == "__main__":
    main()
