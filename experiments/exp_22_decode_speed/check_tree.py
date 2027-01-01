"""TreeDecoder checks on a real-weight layer slice: lossless output and cost of a T-node verify step.

  parity  FusedDecoder (one token per step) and TreeDecoder start from the same cache and token; their greedy token
          streams must agree (up to a numerical near-tie flip, reported with the logit margin there).
  speed   CUDA-graph time of one verify step for several tree sizes vs the one-token fused step, per layer count, so
          the 32-layer cost of verifying T tokens can be extrapolated like bench_step.py does.

  python -m experiments.exp_22_decode_speed.check_tree --layers 2 --n 4096 --tokens 96 --sizes 7,15,31
  python -m experiments.exp_22_decode_speed.check_tree --speed --layers 1,2 --n 32832 --sizes 7,15,31,63
"""
import argparse
import json

import torch

from experiments.exp_22_decode_speed.bench_step import make_decoder, time_replay
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
from experiments.exp_22_decode_speed.model_slice import load_slice
from experiments.exp_22_decode_speed.tree_decode import TreeDecoder, default_template


def ref_logits(model, dec):
    """Logits of the one-token fused step at dec's current state (dec is not advanced)."""
    from experiments.exp_22_decode_speed.check_fused import bf16_logits
    return bf16_logits(model, dec, True)


def parity(a):
    """Generate with TreeDecoder, then teacher-force the one-token FusedDecoder along that output. Every emitted token
    must be the reference argmax, or within `tie` logits of it (a BF16-noise near-tie: verification sums in another
    order). Also reports how far the free-running greedy streams agree."""
    model = load_slice(int(a.layers))
    if a.fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    torch.manual_seed(0)
    ref = make_decoder(model, a.n, FusedDecoder)
    with torch.inference_mode():
        init = (ref.kall[:, :, :a.n].clone(), ref.vall[:, :, :a.n].clone())
        ref.capture()
        ref.run(a.tokens)
        want = ref.generated()
        ok_all = True
        for size in map(int, a.sizes.split(",")):
            dec = TreeDecoder(model, a.n + 4 * a.tokens, tree=default_template(size), pld=a.pld)
            dec.kall[:, :, :a.n].copy_(init[0])
            dec.vall[:, :, :a.n].copy_(init[1])
            dec.length.fill_(a.n)
            dec.position.fill_(a.n)
            dec.step_i.zero_()
            dec.feed(1000)
            got, steps = dec.generate(a.tokens, block=1)
            same = next((j for j, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
            # teacher-forced reference along `got`
            tf = make_decoder(model, a.n, FusedDecoder)
            tf.kall[:, :, :a.n].copy_(init[0])
            tf.vall[:, :, :a.n].copy_(init[1])
            tf.feed(1000)
            bad, worst = 0, 0.0
            for t in got:
                lg = ref_logits(model, tf)
                arg = int(lg.argmax())
                if a.verbose and bad < 3 and arg != t:
                    print("   mismatch at", len([0 for _ in range(0)]), "ref argmax", arg, "tree token", t,
                          "tree/ref prefixes", got[:5], want[:5])
                if arg != t:
                    bad += 1
                    worst = max(worst, float(lg[arg] - lg[t]))
                tf.step()
                tf.feed(t)
            ok = worst < a.tie
            ok_all &= ok
            print(f"tree {dec.T:3d} nodes: {len(got)} tokens in {steps} steps ({len(got) / steps:.2f}/step); "
                  f"free-running streams agree for {same} tokens; teacher-forced: {bad} of {len(got)} tokens differ "
                  f"from the reference argmax, largest logit gap {worst:.3f} -> {'OK' if ok else 'MISMATCH'}",
                  flush=True)
            del dec, tf
            torch.cuda.empty_cache()
        print("PASS" if ok_all else "FAIL")


def speed(a):
    rows = []
    for L in map(int, a.layers.split(",")):
        model = load_slice(L, random=True)
        if a.fp8:
            from bigger_bird.runtime.fp8 import install_fp8
            install_fp8(model)
        for n in map(int, a.n_list.split(",")):
            dec = make_decoder(model, n, FusedDecoder)
            with torch.inference_mode():
                s = dec._state()
                dec.capture()
                t1 = min(time_replay(dec.graph.replay, 20) for _ in range(5))
                dec._restore(s)
            rows.append({"layers": L, "n": n, "nodes": 1, "ms": t1})
            print(f"L={L} n={n} fused 1-token step {t1:.3f} ms", flush=True)
            del dec
            torch.cuda.empty_cache()
            for size in map(int, a.sizes.split(",")):
                dec = TreeDecoder(model, n + 4096, tree=default_template(size), pld=a.pld)
                with torch.inference_mode():
                    for k, v in zip(dec.k, dec.v):
                        k[:, :n].normal_()
                        v[:, :n].normal_()
                    dec.length.fill_(n)
                    dec.position.fill_(n)
                    dec.feed(1000)
                    s = dec._state()
                    dec.capture()
                    best = float("inf")
                    for _ in range(5):
                        dec._restore(s)
                        best = min(best, time_replay(dec.graph.replay, 20))
                rows.append({"layers": L, "n": n, "nodes": size + 1, "ms": best})
                print(f"L={L} n={n} tree {dec.T:3d} nodes {best:.3f} ms ({best / t1:.2f}x the 1-token step)",
                      flush=True)
                del dec
                torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--layers", default="2")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--n-list", default="32832")
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--sizes", default="7,15,31")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--pld", type=int, default=8)
    p.add_argument("--tie", type=float, default=0.15, help="largest logit gap counted as a numerical near-tie")
    p.add_argument("--speed", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    speed(a) if a.speed else parity(a)


if __name__ == "__main__":
    main()
