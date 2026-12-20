"""Exp 35: fine-tune a DFlash block-diffusion drafter on Nemotron-8B-UltraLong-1M trajectories.

Initialises from `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` (5 Qwen3-style layers, block size 10, conditioning on
target entering layers 2, 9, 16, 23, 30) and optimizes DFlash's position-weighted block-diffusion CE loss
(w_k = exp(-(k - 1) / gamma)) over sampled anchors in generated segments, with window-capped context attention.

Imports model, simulator, and split helpers from exp 33 without modifying exp 33 files.
Supports atomic checkpointing (`last/`, `best/`, `final/` in z-lab safetensors format + `train_state.pt`, which also
holds the fp32 master weights) and resumption across Slurm job boundaries (`--resume`). `final/` is written only when
the run completes all its steps; a time-limited stop leaves `last/` + `train_state.pt`. A mid-epoch resume restarts at
the shard after the one being trained when the checkpoint was taken (the rest of that shard is skipped that epoch).

  python -m experiments.exp_35_dflash_ft.train_dflash \\
      --data /scratch/dwjj/results/exp_35/train \\
      --init /scratch/dwjj/models/LLaMA3.1-8B-Instruct-DFlash-UltraChat \\
      --out /scratch/dwjj/results/exp_35/ckpt \\
      --epochs 4 --minutes 165 --resume
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import glob
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Optional

import torch

from experiments.exp_33_long_drafter.dflash_sim import (
    DFLASH_ENTER,
    DFlashDrafter,
    dflash_accept,
    dflash_taps,
    load_lm_head,
)
from experiments.exp_33_long_drafter.drafter import load_target_embedding
from experiments.exp_33_long_drafter.sim import rounds_tpv
from experiments.exp_33_long_drafter.train import Prefetch, TARGET, is_val
from experiments.exp_35_dflash_ft.dflash_loss import (
    dflash_loss,
    load_train_state,
    resolve_gamma,
    sample_anchors,
    save_dflash_checkpoint,
    save_train_state,
)

DEFAULT_INIT = "/scratch/dwjj/models/LLaMA3.1-8B-Instruct-DFlash-UltraChat"


@dataclasses.dataclass
class TrainConfig:
    data: str
    init: str = DEFAULT_INIT
    target: str = TARGET
    out: str = ""
    epochs: int = 4
    lr: float = 1e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    warmup: int = 100
    grad_clip: float = 1.0
    window: int = 1024
    gamma: object = "auto"  # "auto" = DFlash's value for the drafter's block size (5 for B = 10)
    anchors_per_traj: int = 128
    val_anchors_per_traj: int = 64
    accum: int = 8
    max_len: int = 2048
    lm_chunk: int = 256
    val_frac: float = 0.04
    val_sim_n: int = 24
    eval_every: int = 0
    save_every: int = 100
    save_minutes: float = 0.0  # also checkpoint last/ every N minutes (0 = off)
    log_every: int = 25
    minutes: float = 165.0
    seed: int = 3500
    max_shards: int = 0
    max_steps: int = 0
    device: str = "cuda"
    amp_bf16: bool = True
    grad_checkpoint: bool = False
    resume: bool = False
    gen_only: bool = True


def _autocast_ctx(dev: torch.device, amp_bf16: bool):
    if dev.type == "cuda" and amp_bf16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _verify_dflash_taps(traj: dict, src_path: str) -> None:
    tl = traj.get("tap_layers")
    if tl is None:
        raise ValueError(
            f"{src_path}: trajectory has no 'tap_layers' (taps.shape={tuple(traj['taps'].shape)}); "
            f"DFlash requires entering layers {list(DFLASH_ENTER)}. Regenerate or replay with gen_dflash_data.py."
        )
    missing = [e for e in DFLASH_ENTER if e not in tl]
    if missing:
        raise ValueError(
            f"{src_path}: tap_layers={list(tl)} is missing DFlash entering layers {missing} "
            f"(need {list(DFLASH_ENTER)}). Regenerate or replay with gen_dflash_data.py."
        )


def _discover_shards(data_arg: str, max_shards: int = 0) -> list[str]:
    if any(c in data_arg for c in "*?"):
        files = sorted(glob.glob(data_arg))
    else:
        files = sorted(glob.glob(str(Path(data_arg) / "*.pt")))
    files = [f for f in files if not f.endswith("_log.json") and not f.endswith("_state.pt")]
    if max_shards > 0:
        files = files[:max_shards]
    if not files:
        raise FileNotFoundError(f"No training shard .pt files found for --data={data_arg!r}")
    return files


@torch.no_grad()
def validate(
    m: DFlashDrafter,
    val: list[dict],
    cfg: TrainConfig,
    dev: torch.device,
) -> dict:
    """Evaluate validation block-diffusion loss, per-position accuracy, and offline DFlash tpv via exp33's simulator."""
    was_training = m.training
    m.eval()
    D = m.block - 1
    corr = [0] * D
    cnt = [0] * D
    loss_num = 0.0
    loss_den = 0.0
    val_rng = random.Random(0)

    for r in val:
        anchors, root_tok, targets = sample_anchors(
            r, cfg.val_anchors_per_traj, m.block, val_rng, gen_only=cfg.gen_only, max_len=cfg.max_len
        )
        if anchors.numel() == 0:
            continue
        taps = dflash_taps(r)
        if cfg.max_len > 0:
            taps = taps[: cfg.max_len]
        with _autocast_ctx(dev, cfg.amp_bf16):
            loss, st = dflash_loss(
                m,
                taps,
                anchors,
                root_tok,
                targets,
                window=cfg.window,
                gamma=cfg.gamma,
                lm_chunk=cfg.lm_chunk,
            )
        wsum = st["weight_sum"]
        loss_num += float(loss) * wsum
        loss_den += wsum
        for d in range(D):
            corr[d] += st["corr_pos"][d]
            cnt[d] += st["cnt_pos"][d]

    sim_gen = 0
    sim_rounds = 0
    n_sim = min(len(val), cfg.val_sim_n) if cfg.val_sim_n > 0 else len(val)
    for r in val[:n_sim]:
        if not r.get("segs"):
            continue
        a0, z = r["segs"][0]
        if cfg.max_len > 0:
            z = min(int(z), cfg.max_len - 1)
            if z < a0:
                continue
        with _autocast_ctx(dev, cfg.amp_bf16):
            A, _ = dflash_accept(m, r, (int(a0), int(z)), window=cfg.window)
        g, rd = rounds_tpv(A, int(a0), int(z))
        sim_gen += g
        sim_rounds += rd

    if was_training:
        m.train()
    return {
        "val_loss": round(loss_num / max(loss_den, 1e-8), 4),
        "acc_pos": [round(c / max(n, 1), 4) for c, n in zip(corr, cnt)],
        "tpv_dflash": round(sim_gen / max(sim_rounds, 1), 3),
        "sim_gen": sim_gen,
        "sim_rounds": sim_rounds,
    }


def _lr_lambda(step: int, warmup: int, total_steps: int, min_lr_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    denom = max(total_steps - warmup, 1)
    prog = min(1.0, max(0.0, (step - warmup) / denom))
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cos


def _write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def train(cfg: TrainConfig, on_checkpoint=None) -> dict:
    """Run DFlash block-diffusion fine-tuning with checkpointing and resume. on_checkpoint (e.g. a Modal Volume
    commit) runs after every checkpoint write and at the end."""
    t_start = time.time()
    last_save = [t_start]
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(cfg.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    # Load frozen target embedding and lm_head (bf16 on CUDA, float32 on CPU).
    frozen_dt = torch.bfloat16 if (dev.type == "cuda" and cfg.amp_bf16) else torch.float32
    embed = load_target_embedding(cfg.target, device=dev, dtype=frozen_dt)
    lm_head = load_lm_head(cfg.target, device=dev, dtype=frozen_dt)

    last_ckpt = out_dir / "last"
    state_path = out_dir / "train_state.pt"
    resuming = bool(cfg.resume and (last_ckpt / "model.safetensors").exists() and state_path.exists())
    load_from = last_ckpt if resuming else Path(cfg.init)

    # Keep float32 master weights on both CUDA (with bf16 autocast) and CPU.
    m = DFlashDrafter.load(load_from, embed=embed, lm_head=lm_head, device=dev, dtype=torch.float32)
    m.train()

    files = _discover_shards(cfg.data, cfg.max_shards)
    val: list[dict] = []
    n_train_traj = 0
    n_train_rows = 0
    cfg.gamma = resolve_gamma(cfg.gamma, m.block)
    for f in files:
        shard = torch.load(f, weights_only=False)
        if not shard:
            continue
        _verify_dflash_taps(shard[0], f)
        for t in shard:
            if is_val(t, cfg.val_frac):
                val.append(t)
            else:
                n_train_traj += 1
                n_train_rows += len(t["fed"])

    if n_train_traj == 0:
        raise RuntimeError(f"Zero training trajectories after val_frac={cfg.val_frac} split across {len(files)} shards")

    steps_per_epoch = max(1, math.ceil(n_train_traj / max(cfg.accum, 1)))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else int(steps_per_epoch * cfg.epochs)
    print(
        f"exp35 DFlash train: {n_train_traj} train traj ({n_train_rows} rows) in {len(files)} shards, "
        f"{len(val)} val traj; ~{total_steps} opt steps (accum={cfg.accum}, anchors={cfg.anchors_per_traj}, "
        f"gamma={cfg.gamma}, W={cfg.window})",
        flush=True,
    )

    params = [p for p in m.parameters() if p.requires_grad]
    # Standard AdamW weight decay on 2D weights only, no decay on RMSNorm 1D weights.
    decay_p = [p for p in params if p.ndim >= 2]
    nodecay_p = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": cfg.weight_decay},
            {"params": nodecay_p, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: _lr_lambda(s, cfg.warmup, total_steps, cfg.min_lr_ratio)
    )

    if resuming:
        st = load_train_state(state_path)
        if "model" in st:
            # fp32 master weights (last/ holds only the bf16 export); last/ and train_state.pt are written separately,
            # so the state file alone is the consistent resume point.
            m.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"])
        step = int(st["step"])
        micro = int(st["micro"])
        start_shard_idx = int(st["shard_idx"])
        shard_order = list(st["shard_order"])
        best_val_tpv = float(st["best_val_tpv"])
        hist = dict(st["hist"])
        rng.setstate(st["rng_state"])
        torch.set_rng_state(st["torch_rng_state"])
        print(
            f"resumed from {last_ckpt} at epoch={start_epoch} shard_idx={start_shard_idx} "
            f"step={step} best_val_tpv={best_val_tpv:.3f}",
            flush=True,
        )
    else:
        start_epoch = 0
        step = 0
        micro = 0
        start_shard_idx = 0
        shard_order = []
        val0 = validate(m, val, cfg, dev) if val else {}
        best_val_tpv = float(val0.get("tpv_dflash", 0.0))
        hist = {
            "config": dataclasses.asdict(cfg),
            "n_train_traj": n_train_traj,
            "n_train_rows": n_train_rows,
            "n_val": len(val),
            "val": ([{"step": 0, "epoch": 0, **val0}] if val else []),
            "train": [],
        }
        if val:
            print("zero-shot val:", hist["val"][-1], flush=True)
        _write_json_atomic(out_dir / "train_log.json", hist)

    def _checkpoint(epoch_i: int, shard_i: int, order: list[str], tag: str = "last") -> None:
        save_dflash_checkpoint(m, out_dir / tag, dtype=torch.bfloat16)
        save_train_state(
            state_path,
            optimizer=opt,
            scheduler=sched,
            epoch=epoch_i,
            step=step,
            micro=micro,
            shard_idx=shard_i,
            shard_order=order,
            best_val_tpv=best_val_tpv,
            hist=hist,
            rng_state=rng.getstate(),
            torch_rng_state=torch.get_rng_state(),
            model=m,
        )
        _write_json_atomic(out_dir / "train_log.json", hist)
        if on_checkpoint is not None:
            on_checkpoint()

    def _run_val(epoch_i: int) -> None:
        nonlocal best_val_tpv
        if not val:
            return
        vr = validate(m, val, cfg, dev)
        rec = {"step": step, "epoch": epoch_i, **vr}
        hist["val"].append(rec)
        print("val:", rec, flush=True)
        if vr["tpv_dflash"] >= best_val_tpv:
            best_val_tpv = vr["tpv_dflash"]
            save_dflash_checkpoint(m, out_dir / "best", dtype=torch.bfloat16)

    opt.zero_grad(set_to_none=True)
    run_loss = 0.0
    run_n = 0
    D = m.block - 1
    run_corr = [0] * D
    run_cnt = [0] * D
    stop = False

    for epoch in range(start_epoch, cfg.epochs):
        if epoch == start_epoch and shard_order:
            fl = shard_order
            s0 = start_shard_idx
        else:
            fl = files[:]
            rng.shuffle(fl)
            s0 = 0

        remaining = fl[s0:]
        for offset, shard in enumerate(Prefetch(remaining)):
            si = s0 + offset
            tr = [t for t in shard if not is_val(t, cfg.val_frac)]
            rng.shuffle(tr)
            for traj in tr:
                anchors, root_tok, targets = sample_anchors(
                    traj, cfg.anchors_per_traj, m.block, rng, gen_only=cfg.gen_only, max_len=cfg.max_len
                )
                if anchors.numel() == 0:
                    continue
                taps = dflash_taps(traj)
                if cfg.max_len > 0:
                    taps = taps[: cfg.max_len]
                with _autocast_ctx(dev, cfg.amp_bf16):
                    loss, st = dflash_loss(
                        m,
                        taps,
                        anchors,
                        root_tok,
                        targets,
                        window=cfg.window,
                        gamma=cfg.gamma,
                        lm_chunk=cfg.lm_chunk,
                        grad_checkpoint=cfg.grad_checkpoint,
                    )
                (loss / cfg.accum).backward()
                run_loss += float(loss.detach())
                run_n += 1
                for d in range(D):
                    run_corr[d] += st["corr_pos"][d]
                    run_cnt[d] += st["cnt_pos"][d]
                micro += 1

                if micro % cfg.accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1

                    if cfg.log_every > 0 and step % cfg.log_every == 0:
                        rec = {
                            "step": step,
                            "epoch": epoch,
                            "loss": round(run_loss / max(run_n, 1), 4),
                            "lr": sched.get_last_lr()[0],
                            "acc_pos": [round(c / max(n, 1), 3) for c, n in zip(run_corr, run_cnt)],
                            "min": round((time.time() - t_start) / 60.0, 2),
                        }
                        hist["train"].append(rec)
                        print(rec, flush=True)
                        run_loss, run_n = 0.0, 0
                        run_corr, run_cnt = [0] * D, [0] * D

                    if cfg.eval_every > 0 and step % cfg.eval_every == 0:
                        _run_val(epoch)

                    if (cfg.save_every > 0 and step % cfg.save_every == 0) or (
                        cfg.save_minutes > 0 and time.time() - last_save[0] >= 60.0 * cfg.save_minutes
                    ):
                        _checkpoint(epoch, si + 1, fl, tag="last")
                        last_save[0] = time.time()

                    if step >= total_steps or (time.time() - t_start) >= 60.0 * cfg.minutes:
                        stop = True
                        _checkpoint(epoch, si + 1, fl, tag="last")
                        break
            if stop:
                break
        if stop:
            break

        # Flush any leftover accumulated gradients at epoch end if micro % accum != 0.
        if micro % cfg.accum != 0 and run_n > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {
                "step": step,
                "epoch": epoch,
                "loss": round(run_loss / max(run_n, 1), 4),
                "lr": sched.get_last_lr()[0],
                "acc_pos": [round(c / max(n, 1), 3) for c, n in zip(run_corr, run_cnt)],
                "min": round((time.time() - t_start) / 60.0, 2),
            }
            hist["train"].append(rec)
            run_loss, run_n = 0.0, 0
            run_corr, run_cnt = [0] * D, [0] * D

        _run_val(epoch + 1)
        _checkpoint(epoch + 1, 0, [], tag="last")

    # Record final train metric if steps ran after last log.
    if run_n > 0 and (not hist["train"] or hist["train"][-1]["step"] != step):
        hist["train"].append(
            {
                "step": step,
                "loss": round(run_loss / max(run_n, 1), 4),
                "lr": sched.get_last_lr()[0],
                "acc_pos": [round(c / max(n, 1), 3) for c, n in zip(run_corr, run_cnt)],
                "min": round((time.time() - t_start) / 60.0, 2),
            }
        )

    if val and (not hist["val"] or hist["val"][-1]["step"] != step):
        _run_val(cfg.epochs)
        if state_path.exists():
            st_last = load_train_state(state_path)
            save_train_state(
                state_path,
                optimizer=opt,
                scheduler=sched,
                epoch=int(st_last["epoch"]),
                step=step,
                micro=micro,
                shard_idx=int(st_last["shard_idx"]),
                shard_order=list(st_last["shard_order"]),
                best_val_tpv=best_val_tpv,
                hist=hist,
                rng_state=rng.getstate(),
                torch_rng_state=torch.get_rng_state(),
                model=m,
            )

    hist["minutes"] = round((time.time() - t_start) / 60.0, 2)
    hist["completed"] = not stop or step >= total_steps
    if hist["completed"]:
        # Only a finished run writes final/; a time-limited stop leaves last/ + train_state.pt for --resume.
        save_dflash_checkpoint(m, out_dir / "final", dtype=torch.bfloat16)
    hist["step"] = step
    hist["best_val_tpv"] = best_val_tpv
    _write_json_atomic(out_dir / "train_log.json", hist)
    if on_checkpoint is not None:
        on_checkpoint()
    print(
        f"{'saved ' + str(out_dir / 'final') if hist['completed'] else 'stopped (incomplete, resume from last/)'} "
        f"after {step}/{total_steps} steps, best_val_tpv={best_val_tpv:.3f}, {hist['minutes']} min",
        flush=True,
    )
    return hist


def parse_args(argv: Optional[list[str]] = None) -> TrainConfig:
    ap = argparse.ArgumentParser(description="Fine-tune DFlash block-diffusion drafter (exp 35).")
    ap.add_argument("--data", required=True, help="Dir or glob of 5-layer-tap training shards (*.pt)")
    ap.add_argument("--init", default=DEFAULT_INIT, help="Initial DFlash checkpoint dir (z-lab format)")
    ap.add_argument("--target", default=TARGET, help="Target model dir (for frozen embed_tokens and lm_head)")
    ap.add_argument("--out", required=True, help="Output checkpoint & log directory")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--gamma", default="auto",
                    help="Position-decay constant w_k = exp(-(k-1)/gamma); auto = DFlash's value for the block size "
                         "(7 / 5 / 4 for B = 16 / 10 / 8); <= 0 = uniform")
    ap.add_argument("--anchors-per-traj", type=int, default=128)
    ap.add_argument("--val-anchors-per-traj", type=int, default=64)
    ap.add_argument("--accum", type=int, default=8, help="Trajectories accumulated per optimizer step")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--lm-chunk", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--val-sim-n", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--save-minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--minutes", type=float, default=165.0)
    ap.add_argument("--seed", type=int, default=3500)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--all-rows", action="store_true", help="Sample anchors from all rows instead of generated segs only")
    a = ap.parse_args(argv)
    return TrainConfig(
        data=a.data,
        init=a.init,
        target=a.target,
        out=a.out,
        epochs=a.epochs,
        lr=a.lr,
        min_lr_ratio=a.min_lr_ratio,
        weight_decay=a.weight_decay,
        warmup=a.warmup,
        grad_clip=a.grad_clip,
        window=a.window,
        gamma=a.gamma,
        anchors_per_traj=a.anchors_per_traj,
        val_anchors_per_traj=a.val_anchors_per_traj,
        accum=a.accum,
        max_len=a.max_len,
        lm_chunk=a.lm_chunk,
        val_frac=a.val_frac,
        val_sim_n=a.val_sim_n,
        eval_every=a.eval_every,
        save_every=a.save_every,
        save_minutes=a.save_minutes,
        log_every=a.log_every,
        minutes=a.minutes,
        seed=a.seed,
        max_shards=a.max_shards,
        max_steps=a.max_steps,
        device=a.device,
        amp_bf16=not a.no_amp,
        grad_checkpoint=a.grad_checkpoint,
        resume=a.resume,
        gen_only=not a.all_rows,
    )


def main(argv: Optional[list[str]] = None, on_checkpoint=None) -> dict:
    return train(parse_args(argv), on_checkpoint=on_checkpoint)


if __name__ == "__main__":
    main()
