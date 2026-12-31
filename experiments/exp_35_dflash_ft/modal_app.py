"""Exp 35 on Modal: replay exp 33's recorded training trajectories with DFlash's taps, fine-tune DFlash, score it.

Everything lives on the `exp35-dflash` Volume (/vol):
  /vol/models/<name>        target + DFlash init, downloaded on Modal's side from Hugging Face (`download`)
  /vol/exp35/plan           replay plans exported where exp 33's data lives (export_replay_plan.py), put from local
  /vol/exp35/train          replayed 5-layer-tap shards (resumable; committed after every shard)
  /vol/exp35/ckpt           DFlash checkpoints + train_state.pt (resumable; committed after every checkpoint)
  /vol/exp35/eval           evalv2 trajectories + EAGLE-3 checkpoint (put from local) and eval outputs

The image pins the toolchain of the environment that recorded exp 33's trajectories (Python 3.12, torch 2.13.0 built
for CUDA 13.2, triton 3.9.0, transformers 5.16.1; nvcc 13.2 for the fast_read extension), because the replay must
reproduce the recording's arithmetic. The code is taken from EXP35_STAGE (default: this repository).

  modal run experiments/exp_35_dflash_ft/modal_app.py::download
  modal run experiments/exp_35_dflash_ft/modal_app.py::diag --part 0 --items taps
  modal run --detach experiments/exp_35_dflash_ft/modal_app.py::pipeline
"""
import os
import shlex
from pathlib import Path

import modal

# the code shipped in the image (only resolved locally; inside the container this file sits at /root/modal_app.py)
STAGE = Path(os.environ.get("EXP35_STAGE") or Path(__file__).resolve().parents[2]) if modal.is_local() else Path("/")
VOL = modal.Volume.from_name("exp35-dflash", create_if_missing=True)
TARGET_ID = "nvidia/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"
TARGET_REV = "fa3a10b9c6ad02f42c81e1d68dcf6967afb230ef"   # modal_rd.model_config's pinned revision
DFLASH_ID = "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat"
TARGET = "/vol/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"
DFLASH = "/vol/models/LLaMA3.1-8B-Instruct-DFlash-UltraChat"
W = "/vol/exp35"
PIN = f"{W}/autotune_pin.pt"   # autotune choices of a diag process whose chats reproduced the recording exactly
GPU = "H100!"

_IGNORE = ["**/__pycache__", "**/*.pyc", "**/.DS_Store"]
image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.13.0+cu132", index_url="https://download.pytorch.org/whl/cu132")
    .pip_install("torch==2.13.0+cu132", "transformers==5.16.1", "tokenizers==0.23.2", "safetensors==0.8.0",
                 "accelerate==1.16.0", "huggingface_hub==1.33.0", "datasets==5.0.1", "omegaconf", "ninja", "pytest",
                 extra_index_url="https://download.pytorch.org/whl/cu132")
    # Fir's arithmetic: triton 3.9.0 (torch's wheel pins an older one), cuDNN 9.21.1.3, and the CUDA 13.2.0 toolkit's
    # cuBLAS 13.3.0.5 (the wheel's pip cuBLAS 13.4 picks other GEMM algorithms for some prefill shapes)
    .run_commands("pip install --no-deps triton==3.9.0 nvidia-cudnn-cu13==9.21.1.3",
                  "L=$(python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], \"cu13/lib\"))') && "
                  "ln -sf /usr/local/cuda/lib64/libcublas.so.13.3.0.5 $L/libcublas.so.13 && "
                  "ln -sf /usr/local/cuda/lib64/libcublasLt.so.13.3.0.5 $L/libcublasLt.so.13")
    .env({"SCRATCH": "/vol", "BB_MODEL": "nemotron", "BB_QUANT": "bf16", "HF_HOME": "/vol/hf-cache",
          "PYTHONPATH": "/root/repo", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "TRITON_CACHE_DIR": "/root/triton-cache", "TORCH_EXTENSIONS_DIR": "/root/torch-ext"})
    .add_local_dir(STAGE / "experiments", "/root/repo/experiments", ignore=_IGNORE)
    .add_local_dir(STAGE / "modal_rd", "/root/repo/modal_rd", ignore=_IGNORE + ["logs", "results"])
    .add_local_dir(STAGE / "kernels", "/root/repo/kernels", ignore=_IGNORE)
    .add_local_dir(STAGE / "eval", "/root/repo/eval", ignore=_IGNORE)
    .add_local_dir(STAGE / "configs", "/root/repo/configs", ignore=_IGNORE)
    .add_local_dir(STAGE / "benchmarks/exp_33_long_drafter", "/root/repo/benchmarks/exp_33_long_drafter",
                   ignore=_IGNORE)
    .add_local_dir(STAGE / "tests", "/root/repo/tests", ignore=_IGNORE)
)
app = modal.App("exp35-dflash", image=image)


def _chdir():
    os.chdir("/root/repo")


@app.function(volumes={"/vol": VOL}, timeout=3600, cpu=2, memory=4096)
def download():
    from huggingface_hub import snapshot_download

    snapshot_download(TARGET_ID, revision=TARGET_REV, local_dir=TARGET,
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    snapshot_download(DFLASH_ID, local_dir=DFLASH, allow_patterns=["*.json", "*.safetensors", "*.py", "*.md"])
    VOL.commit()
    for d in (TARGET, DFLASH):
        print(d, sorted(p.name for p in Path(d).iterdir()))


@app.function(timeout=600, cpu=2, memory=8192)
def check_imports() -> str:
    """CPU check that every module the GPU stages import loads in this image (no GPU time spent on import errors)."""
    _chdir()
    import importlib

    import torch
    import triton
    import transformers

    for m in ("experiments.exp_21_kascade.common", "modal_rd.fp8", "modal_rd.attention",
              "experiments.exp_25_self_spec.bench_turbo_self_spec", "experiments.exp_25_self_spec.fast_read",
              "experiments.exp_31_fast_spec.fast_spec", "experiments.exp_31_fast_spec.fused_rows",
              "experiments.exp_33_long_drafter.taps", "experiments.exp_35_dflash_ft.gen_dflash_data",
              "experiments.exp_35_dflash_ft.train_dflash", "experiments.exp_35_dflash_ft.eval_dflash"):
        importlib.import_module(m)
    import subprocess

    r = subprocess.run(["python", "-m", "pytest", "-q", "tests/test_exp35_dflash_ft.py"], capture_output=True,
                       text=True)
    msg = f"torch {torch.__version__} cuda {torch.version.cuda} triton {triton.__version__} " \
          f"transformers {transformers.__version__}; imports ok; tests: {r.stdout.strip().splitlines()[-1]}"
    print(msg, flush=True)
    return msg


@app.function(volumes={"/vol": VOL}, timeout=600, cpu=1, memory=2048)
def shell(cmd: str) -> str:
    """CPU-only inspection (library versions, Volume files)."""
    import subprocess

    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    VOL.commit()
    print(out.stdout + out.stderr, flush=True)
    return out.stdout


@app.function(volumes={"/vol": VOL}, gpu=GPU, timeout=6 * 3600, cpu=4, memory=24576)
def replay(part: int, extra: str = "") -> dict:
    """Replay one part's plan into /vol/exp35/train (or a diag run with extra='--items taps --no-save ...')."""
    _chdir()
    VOL.reload()
    from experiments.exp_35_dflash_ft import gen_dflash_data

    argv = ["--plan-dir", f"{W}/plan", "--part", str(part), "--out", f"{W}/train", "--resume",
            "--pin-autotune", PIN] + shlex.split(extra)
    log = gen_dflash_data.plan_main(argv, on_flush=VOL.commit)
    VOL.commit()
    return {k: log[k] for k in ("items", "items_done", "n_traj", "n_rows", "completed", "minutes", "replay_summary")}


@app.function(volumes={"/vol": VOL}, gpu=GPU, timeout=20 * 60, cpu=4, memory=24576)
def diag(part: int = 0, items: str = "taps", extra: str = "", tag: str = "") -> dict:
    """Short replay check (no shards written; a trajectory failing the gate is logged as dropped, not raised):
    argmax agreement + tap comparison, with the same capacity search as the real replay."""
    _chdir()
    VOL.reload()
    from experiments.exp_35_dflash_ft import gen_dflash_data

    out = f"{W}/diag/part{part}{tag}"
    log = gen_dflash_data.plan_main(["--plan-dir", f"{W}/plan", "--part", str(part), "--items", items,
                                     "--max-drop", "100000", "--no-save", "--minutes", "12", "--out", out,
                                     "--save-autotune", f"{out}/autotune.pt"]
                                    + shlex.split(extra))
    VOL.commit()
    return {"summary": log["replay_summary"], "docs": [{k: d.get(k) for k in ("item", "source", "L", "logs",
                                                                               "autotune")} for d in log["docs"]]}


@app.function(volumes={"/vol": VOL}, gpu=GPU, timeout=6 * 3600, cpu=4, memory=49152)
def train(extra: str = "") -> dict:
    _chdir()
    VOL.reload()
    from experiments.exp_35_dflash_ft import train_dflash

    argv = ["--data", f"{W}/train", "--init", DFLASH, "--target", TARGET, "--out", f"{W}/ckpt", "--resume",
            "--minutes", "300", "--save-minutes", "9"] + shlex.split(extra)
    hist = train_dflash.main(argv, on_checkpoint=VOL.commit)
    VOL.commit()
    return {k: hist.get(k) for k in ("completed", "step", "best_val_tpv", "minutes")} | {"val": hist.get("val")}


@app.function(volumes={"/vol": VOL}, gpu=GPU, timeout=3600, cpu=4, memory=32768)
def evaluate(ckpt: str = f"{W}/ckpt/best", tag: str = "ft", extra: str = "") -> dict:
    """eval_dflash on the held-out evalv2 half, with the fine-tuned EAGLE-3 scored live on the same docs."""
    _chdir()
    VOL.reload()
    from experiments.exp_35_dflash_ft import eval_dflash

    if not Path(ckpt, "model.safetensors").exists():
        ckpt = f"{W}/ckpt/final"
    argv = ["--ckpt", ckpt, "--eval", f"{W}/eval/evalv2", "--target", TARGET, "--half", "test",
            "--eagle-ckpt", f"{W}/eval/eagle_final", "--overhead-ms", "1.15",
            "--out", f"{W}/eval/eval_dflash_{tag}.json"] + shlex.split(extra)
    res = eval_dflash.main(argv)
    VOL.commit()
    return res["pooled"]


@app.function(volumes={"/vol": VOL}, timeout=12 * 3600, cpu=0.25, memory=1024)
def pipeline(stage: str = "all", epochs: int = 4, replay_minutes: int = 100, train_minutes: int = 70,
             max_drop: int = 20) -> dict:
    """stage replay: both parts in parallel; train; eval (fine-tuned and zero-shot DFlash); all = the three in
    order. Every stage resumes from the Volume, and the minute caps bound the spend of a stage."""
    out = {}
    if stage in ("replay", "all"):
        calls = [replay.spawn(p, f"--minutes {replay_minutes} --max-drop {max_drop}") for p in (0, 1)]
        out["replay"] = []
        for c in calls:  # wait on each part independently: one part failing must not cancel the other
            try:
                out["replay"].append(c.get())
            except Exception as e:
                out["replay"].append({"completed": False, "error": repr(e)[:2000]})
        print("replay:", out["replay"], flush=True)
        if not all(r["completed"] for r in out["replay"]):
            return out
    if stage in ("train", "all"):
        out["train"] = train.remote(f"--epochs {epochs} --minutes {train_minutes}")
        print("train:", out["train"], flush=True)
        if not out["train"]["completed"]:
            return out
    if stage in ("eval", "all"):
        calls = {"ft": evaluate.spawn(f"{W}/ckpt/best", "ft"), "zs": evaluate.spawn(DFLASH, "zs")}
        out["eval"] = {k: c.get() for k, c in calls.items()}
        print("eval:", out["eval"], flush=True)
    return out
