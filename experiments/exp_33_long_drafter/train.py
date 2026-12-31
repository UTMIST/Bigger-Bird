"""Exp 33: fine-tune the EAGLE-3 head on Nemotron's own greedy trajectories (training-time test, window-capped).

Data: gen_data.py train shards (fed / pred / taps per conversation). Validation = 4% of documents (by name hash),
never seen in training. Loss: sum_k 0.8^k CE(step-k logits, target argmax P[t + 1 + k]) over the 32K draft
vocabulary (tokens outside it are ignored; their share is reported as `oov`).

  python -m experiments.exp_33_long_drafter.train --data R/train --init /scratch/dwjj/models/EAGLE3-LLaMA3.1-Instruct-8B \
      --out R/ckpt --epochs 4 --minutes 150
"""
import argparse
import glob
import json
import math
import random
import threading
import time
import zlib
from pathlib import Path

import torch

from experiments.exp_33_long_drafter.drafter import LongDrafter, load_target_embedding
from experiments.exp_33_long_drafter.sim import drafter_accept, rounds_tpv

TARGET = "/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"


def is_val(t, frac):
    m = t["meta"]
    key = f"{m.get('source')}|{(m.get('names') or [m.get('id')])[0]}"
    return (zlib.crc32(key.encode()) % 10000) < frac * 10000


class Prefetch:
    """Loads the next shard in a background thread."""

    def __init__(self, files):
        self.files, self.i, self.th, self.res = list(files), 0, None, None
        self._start()

    def _start(self):
        if self.i < len(self.files):
            f = self.files[self.i]
            self.th = threading.Thread(target=lambda: setattr(self, "res", torch.load(f, weights_only=False)))
            self.th.start()

    def __iter__(self):
        while self.i < len(self.files):
            self.th.join()
            data = self.res
            self.i += 1
            self._start()
            yield data


def batches(trajs, max_tokens, rng):
    """Group trajectories into micro-batches of similar length (padded), <= max_tokens rows each."""
    order = sorted(range(len(trajs)), key=lambda i: len(trajs[i]["fed"]) + rng.random() * 64)
    out, cur, cur_max = [], [], 0
    for i in order:
        n = len(trajs[i]["fed"])
        if cur and max(cur_max, n) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def soft_targets(r, t2d, n, temp=1.0):
    """Top-K target distribution of trajectory r's first n rows in draft ids: (idx [n, K] (-1 = OOV), prob [n, K])."""
    ti = t2d[r["topi"][:n].long()]
    lv = r["topv"][:n].float() / temp
    lv = lv.masked_fill(ti < 0, float("-inf"))
    p = torch.softmax(lv, -1).nan_to_num(0.0)
    return ti, p


def collate(trajs, idx, t2d, k_steps, dev, max_len, soft_k=0):
    rows = [trajs[i] for i in idx]
    S = min(max(len(r["fed"]) for r in rows), max_len)
    B = len(rows)
    H = rows[0]["taps"].shape[-1]                    # taps [n, >= 3, H]: EAGLE-3's three first
    taps = torch.zeros(B, S, 3, H, dtype=torch.bfloat16)
    ids = torch.zeros(B, S + k_steps, dtype=torch.long)
    lab = torch.full((B, S), -100, dtype=torch.long)
    gen = torch.zeros(B, S, dtype=torch.bool)
    sidx = torch.full((B, S, soft_k), -1, dtype=torch.long) if soft_k else None
    sp = torch.zeros(B, S, soft_k) if soft_k else None
    for b, r in enumerate(rows):
        n = min(len(r["fed"]), S)
        taps[b, :n] = r["taps"][:n, :3]
        full = torch.cat([r["fed"], r["pred"][-1:]]).long()
        ids[b, :n + 1] = full[:n + 1]
        lab[b, :n] = t2d[r["pred"][:n].long()]
        for a, z in r["segs"]:
            if a < n:
                gen[b, a:min(z + 1, n)] = True      # rows whose argmax is a generated token
        if soft_k:
            ti, p = soft_targets(r, t2d, n)
            sidx[b, :n], sp[b, :n] = ti[:, :soft_k], p[:, :soft_k]
    out = (taps.to(dev, non_blocking=True), ids.to(dev), lab.to(dev), gen.to(dev))
    if soft_k:
        out += ((sidx.to(dev), sp.to(dev)),)
    return out


@torch.no_grad()
def validate(m, val, t2d, a, dev, n_sim=24):
    m.eval()
    corr = [0] * a.k_steps
    cnt = [0] * a.k_steps
    gen_corr = gen_cnt = oov = tot = 0
    for idx in batches(val, a.max_tokens, random.Random(0)):
        taps, ids, lab, gen = collate(val, idx, t2d, a.k_steps, dev, a.max_len)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, stats, lgs = m.ttt_loss(taps, ids, lab, k_steps=a.k_steps, window=a.window, return_logits=True)
        for k, (c, n) in enumerate(stats):
            corr[k] += c
            cnt[k] += n
        g0 = gen[:, :-1] & (lab[:, 1:] >= 0)
        gen_corr += int(((lgs[0][:, :-1].argmax(-1) == lab[:, 1:]) & g0).sum())
        gen_cnt += int(g0.sum())
        del lgs
    for r in val:
        for a0, z in r["segs"]:
            seg = t2d[r["pred"][a0:z + 1].long()]
            oov += int((seg < 0).sum())
            tot += seg.numel()
    sims, gen_tok = 0, 0
    for r in val[:n_sim]:
        a0, z = r["segs"][0]
        A, _ = drafter_accept(m, r, (a0, z), window=a.window, top_k=4, depth=8, total=15)
        g, rd = rounds_tpv(A, a0, z)
        gen_tok += g
        sims += rd
    m.train()
    return {"acc_step": [round(c / max(n, 1), 4) for c, n in zip(corr, cnt)],
            "acc0_gen": round(gen_corr / max(gen_cnt, 1), 4), "oov_gen": round(oov / max(tot, 1), 4),
            "tpv_k4_D8_T15": round(gen_tok / max(sims, 1), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--k-steps", type=int, default=7)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=8192, help="rows per micro-batch (padded)")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--soft-weight", type=float, default=0.0, help="weight of the top-K soft-target CE (needs topk data)")
    ap.add_argument("--soft-k", type=int, default=32)
    ap.add_argument("--max-shards", type=int, default=0, help="use only the first N shards (sorted)")
    a = ap.parse_args(argv)
    t_start = time.time()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    embed = load_target_embedding(a.target, device=dev)
    m = LongDrafter.from_eagle(a.init, embed=embed, device=dev, dtype=torch.float32)
    m.train()
    t2d = m.t2d_index().cpu()
    files = sorted(glob.glob(str(Path(a.data) / "*.pt")) if not any(c in a.data for c in "*?") else glob.glob(a.data))
    files = [f for f in files if not f.endswith("_log.json")]
    if a.max_shards:
        files = files[:a.max_shards]
    # validation set: scan shards once (taps stay on CPU)
    val, n_train_rows, n_train_traj, n_micro = [], 0, 0, 0
    for f in files:
        tr = []
        for t in torch.load(f, weights_only=False):
            if is_val(t, a.val_frac):
                val.append(t)
            else:
                n_train_rows += len(t["fed"])
                n_train_traj += 1
                tr.append({"fed": t["fed"]})
        n_micro += len(batches(tr, a.max_tokens, random.Random(0)))
    steps_per_epoch = max(1, n_micro // a.accum)
    total_steps = int(steps_per_epoch * a.epochs)
    print(f"train: {n_train_traj} trajectories, {n_train_rows} rows in {len(files)} shards; val {len(val)} "
          f"trajectories; ~{total_steps} optimizer steps", flush=True)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total_steps, 1)))))
    hist = {"args": vars(a), "n_train_traj": n_train_traj, "n_train_rows": n_train_rows, "n_val": len(val),
            "val": [{"step": 0, **validate(m, val, t2d, a, dev)}], "train": []}
    print("zero-shot val:", hist["val"][-1], flush=True)
    step, micro, epoch, stop = 0, 0, 0.0, False
    run_loss, run_n = 0.0, 0
    while epoch < a.epochs and not stop:
        fl = files[:]
        rng.shuffle(fl)
        for shard in Prefetch(fl):
            tr = [t for t in shard if not is_val(t, a.val_frac)]
            for idx in batches(tr, a.max_tokens, rng):
                batch = collate(tr, idx, t2d, a.k_steps, dev, a.max_len, soft_k=a.soft_k if a.soft_weight else 0)
                taps, ids, lab = batch[:3]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, stats = m.ttt_loss(taps, ids, lab, k_steps=a.k_steps, window=a.window,
                                             soft=batch[4] if a.soft_weight else None, soft_weight=a.soft_weight)
                (loss / a.accum).backward()
                run_loss += float(loss.detach())
                run_n += 1
                micro += 1
                if micro % a.accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % 25 == 0:
                        hist["train"].append({"step": step, "loss": round(run_loss / run_n, 4),
                                              "lr": sched.get_last_lr()[0],
                                              "acc_step": [round(c / max(n, 1), 3) for c, n in stats],
                                              "min": round((time.time() - t_start) / 60, 1)})
                        print(hist["train"][-1], flush=True)
                        run_loss, run_n = 0.0, 0
                    if step >= total_steps or time.time() - t_start > 60 * a.minutes:
                        stop = True
                        break
            if stop:
                break
        epoch += 1
        hist["val"].append({"step": step, "epoch": epoch, **validate(m, val, t2d, a, dev)})
        print("val:", hist["val"][-1], flush=True)
        m.save(Path(a.out) / "last")
        Path(a.out, "train_log.json").write_text(json.dumps(hist, indent=1))
    if hist["val"][-1]["step"] != step:
        hist["val"].append({"step": step, **validate(m, val, t2d, a, dev)})
        print("val:", hist["val"][-1], flush=True)
    m.save(Path(a.out) / "final")
    hist["minutes"] = round((time.time() - t_start) / 60, 1)
    Path(a.out, "train_log.json").write_text(json.dumps(hist, indent=1))
    print(f"saved {a.out}/final after {step} steps, {hist['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
