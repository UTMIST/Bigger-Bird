"""Exp 33: lossless chain speculation with the trained drafter on exp 31's FastSpecDecoder state (one CUDA graph per
round): drafter chain of gamma tokens (DraftRuntime) -> tapped target verify of gamma + 1 rows (taps.tapped_forward:
the plain step's kernels, row-invariant, so every emitted token is the plain step's argmax) -> accept the longest
matching prefix -> the accepted rows' taps advance the drafter's ring KV.

Tree rounds (`--trees k,D,T;...`) use exp 31's external-drafter hook (FastSpecDecoder.attach_drafter + generate(ext=)):
DraftRuntime.tree -> wg PATHS tree verify with taps -> deepest correct path -> K/V compaction -> drafter advance, one
CUDA graph per round (README hook spec). Every arm reports the online tpv, the simulator's tpv on the recorded
trajectory (tpv_sim) and on this run's own plain trajectory (tpv_sim_self), ms/token and match vs the plain decode.

  python -m experiments.exp_33_long_drafter.spec_decode --drafter R/ckpt/final --eval R/eval --lengths 131072 1048576 \
      --gammas 3 5 7 --out R/e2e.json
"""
import argparse
import gc
import glob
import json
import time
from pathlib import Path

import torch

from experiments.exp_33_long_drafter.taps import TPAD, tapped_forward


@torch.inference_mode()
def prime_runtime(rt, taps, fed, pending):
    """Drafter context from tapped rows (e.g. TapSession rows of the prompt tail): taps [n, 3, H], fed [n]."""
    rt.reset()
    nxt = torch.cat([fed[1:].long(), torch.tensor([pending])]).to(rt.dev)
    taps = taps[:, :3].to(rt.dev)
    for s in range(0, fed.numel(), TPAD):
        c = min(TPAD, fed.numel() - s)
        rt.advance(taps[s:s + c], nxt[s:s + c], torch.tensor([c], device=rt.dev))


class ChainSpec:
    def __init__(self, dec, rt, gamma):
        if gamma + 1 > TPAD:
            raise ValueError("gamma + 1 must be <= 16")
        self.dec, self.rt, self.g = dec, rt, gamma
        self.acc_log = torch.zeros(dec.capacity + 2, dtype=torch.long, device=dec.dev)
        self.rounds = torch.zeros(1, dtype=torch.long, device=dec.dev)
        self.graph = None

    def prime(self, taps, fed, pending):
        prime_runtime(self.rt, taps, fed, pending)

    def _round(self):
        d, rt, g = self.dec, self.rt, self.g
        root = d.token.view(1)
        drafts = rt.chain(g)
        toks = torch.cat([root, drafts])
        pred, taps = tapped_forward(d, toks)
        a = (drafts == pred[:g]).long().cumprod(0).sum().view(1)
        d.out.index_copy_(0, d.step_i + d.ar[:g + 1], pred)
        seq = torch.cat([d.recent, pred], dim=0)
        d.recent.copy_(seq.index_select(0, a + d.ar3))
        d.token.copy_(pred.index_select(0, a).view(1, 1))
        d.length.add_(a + 1)
        d.position.add_(a + 1)
        d.step_i.add_(a + 1)
        rt.advance(taps, pred, a + 1)
        self.acc_log.index_copy_(0, self.rounds, a)
        self.rounds.add_(1)

    def _capture(self):
        d, rt = self.dec, self.rt
        saved = d._save()
        rsaved = (rt.Kc.clone(), rt.Vc.clone(), rt.slot_pos.clone(), rt.n.clone(), rt.last.clone(), self.rounds.clone())

        def restore():
            d._restore(saved)
            for x, y in zip((rt.Kc, rt.Vc, rt.slot_pos, rt.n, rt.last, self.rounds), rsaved):
                x.copy_(y)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._round()
                restore()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._round()
        restore()
        self.graph = g

    @torch.inference_mode()
    def generate(self, max_tokens, eos=(), block=1, graph=True):
        """Rounds until EOS or max_tokens. block = rounds replayed between host checks (1: no round runs past the
        stop). Tokens emitted past the stop are rewound from the decoder and the drafter's ring (`n`), so the state
        is exactly that of having emitted toks[:cut]; the drafter's `last` must then be re-primed before reuse."""
        d, rt = self.dec, self.rt
        if graph and self.graph is None:
            self._capture()
        start, r0 = int(d.step_i), int(self.rounds)
        n0 = int(rt.n)
        eos = set(eos)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        toks = []
        while len(toks) < max_tokens:
            if int(d.length) + (self.g + 1) * block + 16 > d.capacity:
                break
            for _ in range(block):
                self.graph.replay() if graph else self._round()
            toks = d.out[start:int(d.step_i)].tolist()
            if eos.intersection(toks):
                break
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        cut = next((j + 1 for j, x in enumerate(toks) if x in eos), min(len(toks), max_tokens))
        if len(toks) > cut:
            extra = len(toks) - cut
            hist = d.out[max(start - 2, 0):start + cut].tolist()
            prev = ([0, 0] + hist)[-3:-1]
            d.rewind_to(start + cut, toks[cut - 1], prev2=prev[0], prev1=prev[1])
            rt.n.sub_(extra)
        acc = self.acc_log[r0:int(self.rounds)].tolist()
        return toks[:cut], {"rounds": len(acc), "emitted": len(toks), "seconds": secs, "accepted": acc,
                            "drafter_rows": int(rt.n) - n0}


@torch.inference_mode()
def run_e2e(model, tok, trajs, drafter, a):
    """For each eval trajectory (single turn): prefill its prompt minus the tapped tail, TapSession over the tail,
    plain tapped decode = reference, then chain speculation for each gamma from the same state."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.gen_data import EOS
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    from experiments.exp_33_long_drafter.taps import TapSession
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from bigger_bird.attention import attention as rd
    rows, rd_on = [], False
    for t in trajs:
        pid = t["prompt_ids"].tolist()
        i0, i_last = t["segs"][0]
        n_tail = i0                                       # rows before the first generated token = the tapped tail
        pre, tail = pid[:len(pid) - n_tail], pid[len(pid) - n_tail:]
        if len(pre) > 140000 and not rd_on:
            rd.install(model, "vs", **PREFILL_ATTN)
            rd_on = True
        max_new = i_last - i0 + 1
        kw = {}
        pc_mode = getattr(a, "prefill_cache", "off")
        if pc_mode != "off":                         # exp 31's on-disk prefill cache: read = reuse a hit, never save
            from experiments.exp_31_fast_spec.prefill_cache import PrefillCache
            from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN as _PA
            kw["prefill_cache"] = PrefillCache("bench", attn_tag={"rd": "vs", **_PA} if rd_on else None,
                                               tokenizer=getattr(tok, "name_or_path", None), save=pc_mode == "on")
        dec, prefill_s = FastSpecDecoder.from_prefill(
            model, torch.tensor(pre, device="cuda")[None], n_tail + 2 * max_new + 64, gammas=(15,), k_ws=16,
            read_kernel=a.read_kernel, tile_mode="v8" if a.read_kernel == "cuda" else "auto", **kw)
        sess = TapSession(dec, n_tail + max_new + 32)
        pending = sess.extend(tail)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref = sess.decode(max_new, EOS)
        torch.cuda.synchronize()
        plain_ms = 1000 * (time.perf_counter() - t0) / max(len(ref), 1)
        same_as_recorded = ref == t["pred"][i0:i_last + 1].tolist()
        fed, pred_rows, taps = sess.rows()
        seg_self = sess.segs[-1]
        own = {"fed": fed, "pred": pred_rows, "taps": taps}            # this run's plain trajectory
        row = {"source": t["meta"]["source"], "L": t["meta"]["L"], "prompt_tokens": len(pid), "gen": len(ref),
               "prefill_s": round(prefill_s, 1), "plain_ms": round(plain_ms, 3), "ref_equals_recorded": same_as_recorded,
               "prefill_cache": dict(kw["prefill_cache"].last) if kw else None, "arms": {}}
        # offline simulator on the RECORDED trajectory, same drafter / window / chain: the sim-vs-online check
        from experiments.exp_33_long_drafter.sim import drafter_accept, lookup_accept, rounds_tpv

        def sim(tr, seg, k, D, T, nl=0, pid=None, stop=None):
            """Simulator tpv; nl > 0: max with sim.lookup_accept's n-token chain (exp 31's online lookup branch
            differs in detail: trigram / bigram / recycling tables), stop: adaptive depth."""
            A, _ = drafter_accept(drafter, tr, seg, window=a.window, top_k=k, depth=D, total=T, stop=stop)
            if stop is not None:
                A = [x for x, _ in A]
            if nl:
                lk = lookup_accept(pid, tr["fed"], tr["pred"], seg, nl)
                A = [max(x, y) for x, y in zip(A, lk)]
            gen_, rd_ = rounds_tpv(A, *seg)
            return round(gen_ / rd_, 3)
        sim_tpv = {g: sim(t, (i0, i_last), 1, g, g) for g in a.gammas}
        sim_self = {g: sim(own, seg_self, 1, g, g) for g in a.gammas}
        for fp8, fu in [(x, y) for x in a.fp8 for y in getattr(a, "fused", [0])]:
            if fu:
                from experiments.exp_33_long_drafter.fused_round import FusedDraftRuntime
                rt = FusedDraftRuntime(drafter, a.window, fp8=fp8)
            else:
                rt = DraftRuntime(drafter, a.window, fp8=fp8)
            sfx = ("_fp8" if fp8 else "") + ("_fused" if fu else "")
            for g in a.gammas:
                dec.rewind_to(n_tail, pending, prev2=tail[-2], prev1=tail[-1])
                cs = ChainSpec(dec, rt, g)
                cs.prime(taps[:n_tail], fed[:n_tail], pending)
                toks, info = cs.generate(max_new, EOS)
                acc = info["accepted"]
                row["arms"][f"chain_g{g}{sfx}"] = {
                    "tpv": round(info["emitted"] / max(info["rounds"], 1), 3),
                    "tpv_sim": sim_tpv.get(g), "tpv_sim_self": sim_self.get(g), "accepted": acc,
                    "ms_per_token": round(1000 * info["seconds"] / max(len(toks), 1), 3),
                    "match": toks == ref, "speedup_vs_plain": round(plain_ms / (1000 * info["seconds"] / max(len(toks), 1)), 2)}
                del cs
            for spec in getattr(a, "tree_list", ()):
                k, D, T = spec[:3]
                nl = spec[3] if len(spec) > 3 else 0
                dec.rewind_to(n_tail, pending, prev2=tail[-2], prev1=tail[-1], reset_lookup=True)
                dec.attach_drafter(rt, tuple(sess.tap_layers[:3]))
                prime_runtime(rt, taps[:n_tail], fed[:n_tail], pending)
                toks, info = dec.generate(max_new, EOS, ext=(k, D, T, nl))
                ms = 1000 * info["seconds"] / max(len(toks), 1)
                row["arms"][f"tree_k{k}_D{D}_T{T}" + (f"+lookup_n{nl}" if nl else "") + sfx] = {
                    "tpv": round(info["emitted"] / max(info["rounds"], 1), 3),
                    "tpv_sim": sim(t, (i0, i_last), k, D, T, nl=nl, pid=pid),
                    "tpv_sim_self": sim(own, seg_self, k, D, T, nl=nl, pid=pid),
                    "accepted": info["accepted"], "ms_per_token": round(ms, 3), "match": toks == ref,
                    "speedup_vs_plain": round(plain_ms / ms, 2)}
            for k, D, T, tau, dmin, nl in (getattr(a, "adaptive_list", ()) if fu else ()):
                from experiments.exp_33_long_drafter.fused_round import AdaptiveExt, AdaptiveTree, generate_adaptive
                dec.rewind_to(n_tail, pending, prev2=tail[-2], prev1=tail[-1], reset_lookup=True)
                ad = AdaptiveTree(rt, k, D, T, tau, d_min=dmin)
                dec.attach_drafter(AdaptiveExt(ad), tuple(sess.tap_layers[:3]))
                prime_runtime(rt, taps[:n_tail], fed[:n_tail], pending)
                toks, info = generate_adaptive(dec, ad, max_new, EOS, n_lookup=nl)
                ms = 1000 * info["seconds"] / max(len(toks), 1)
                dp = info["depths"][:info["rounds"]]
                row["arms"][f"adapt_k{k}_tau{tau:.2f}_D{D}_T{T}_dmin{dmin}" + (f"+lookup_n{nl}" if nl else "") +
                            sfx] = {
                    "tpv": round(info["emitted"] / max(info["rounds"], 1), 3),
                    "tpv_sim": sim(t, (i0, i_last), k, D, T, nl=nl, pid=pid, stop=(tau, dmin)),
                    "tpv_sim_self": sim(own, seg_self, k, D, T, nl=nl, pid=pid, stop=(tau, dmin)),
                    "mean_depth": round(sum(dp) / max(len(dp), 1), 2),
                    "depth_hist": {d: dp.count(d) for d in sorted(set(dp))},
                    "accepted": info["accepted"], "ms_per_token": round(ms, 3), "match": toks == ref,
                    "speedup_vs_plain": round(plain_ms / ms, 2)}
                del ad
            dec._rt, dec._rt_taps = None, ()                           # detach (exp 31 has no public detach)
            dec.graphs.clear()
            del rt
        print(row, flush=True)
        rows.append(row)
        del sess
        dec.graphs.clear()
        del dec
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def pick_docs(trajs, lengths, slots, per_length):
    """Per length L, the trajectories in load order. slots: "" = the first per_length non-NIAH documents; "1,3,5" =
    those load-order slots at every length; "131072:0,1;524288:0,2" = slots per length (lengths not listed: none)."""
    by_len = {}
    if slots and ":" in slots:
        for part in slots.split(";"):
            if part:
                L, idx = part.split(":")
                by_len[int(L)] = [int(i) for i in idx.split(",")]
    picked = []
    for L in lengths:
        docs = [t for t in trajs if t["meta"]["L"] == L]
        if by_len:
            picked += [docs[i] for i in by_len.get(L, []) if i < len(docs)]
        elif slots:
            picked += [docs[int(i)] for i in slots.split(",") if int(i) < len(docs)]
        else:
            picked += [t for t in docs if t["meta"]["source"] != "niah_doc"][:per_length]
    return picked


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--lengths", type=int, nargs="*", default=[131072, 524288, 1048576])
    ap.add_argument("--per-length", type=int, default=2)
    ap.add_argument("--gammas", type=int, nargs="*", default=[3, 5, 7])
    ap.add_argument("--trees", default="", help="k,D,T[,n_lookup];... tree arms through exp 31's attach_drafter hook "
                                                "(wg only)")
    ap.add_argument("--adaptive", default="", help="k,Dmax,T,tau,dmin[,n_lookup];... adaptive-depth tree arms "
                                                   "(fused_round.AdaptiveTree; --fused 1 only)")
    ap.add_argument("--slots", default="", help="per length, the documents at these load-order slots (e.g. 1,3,5 = "
                                                "dyn_tree.py's held-out half; or 131072:0,1,2;524288:0,2 per length) "
                                                "instead of the first --per-length")
    ap.add_argument("--prefill-cache", default="off", choices=["off", "read", "on"],
                    help="exp 31 prefill_cache.PrefillCache('bench'): read = reuse hits only, on = also save")
    ap.add_argument("--fp8", type=int, nargs="*", default=[1])
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--fused", type=int, nargs="*", default=[0], help="1 = fused_round.FusedDraftRuntime")
    ap.add_argument("--read-kernel", default="cuda")
    ap.add_argument("--target", default="/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.fp8 = [bool(x) for x in a.fp8]
    a.tree_list = [tuple(int(x) for x in c.split(",")) for c in a.trees.split(";") if c]
    a.adaptive_list = []
    for c in a.adaptive.split(";"):
        if c:
            x = c.split(",")
            a.adaptive_list.append((int(x[0]), int(x[1]), int(x[2]), float(x[3]), int(x[4]),
                                    int(x[5]) if len(x) > 5 else 0))
    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_33_long_drafter.drafter import LongDrafter
    from bigger_bird.runtime.fp8 import install_fp8
    trajs = []
    for f in sorted(glob.glob(str(Path(a.eval) / "*.pt"))):
        trajs += [t for t in torch.load(f, weights_only=False) if t["meta"]["L"] in a.lengths]
    picked = pick_docs(trajs, a.lengths, a.slots, a.per_length)
    del trajs
    tok = load_tok()
    model = load_model()
    install_fp8(model)
    drafter = LongDrafter.from_eagle(a.drafter, embed=model.model.embed_tokens, device="cuda", dtype=torch.bfloat16)
    rows = run_e2e(model, tok, picked, drafter, a)
    Path(a.out).write_text(json.dumps({"args": {k: v for k, v in vars(a).items() if k not in ("tree_list", "adaptive_list")},
                                       "rows": rows},
                                      indent=1))


if __name__ == "__main__":
    main()
