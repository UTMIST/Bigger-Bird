# Running the exp 31 jobs on Fir, Rorqual and Nibi

The [Exp 31 launchers](../../../experiments/exp_31_fast_spec/scripts/) and [shared Fir jobs](../fir/) run unchanged on all three Alliance clusters, as long as each cluster has the same
layout under your scratch directory. `<scratch>` below is `/scratch/<user>`. The sbatch files spell that path out,
so edit it if your user name differs.

## Same on all three

- Modules: `module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0`. They come from CVMFS, so the
  versions are identical. cuBLAS and cuDNN come from the `cuda/13.2` module, not from pip.
- venv `<scratch>/venvs/bb`: all `+computecanada` wheels (torch 2.13.0, triton 3.9.0, transformers 5.16.1). To make
  one that matches a working cluster, freeze it there and install the freeze on the new cluster:

  ```bash
  pip freeze > venv_bb_freeze.txt                      # on the working cluster
  bash -lc 'module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0 &&
    virtualenv --no-download <scratch>/venvs/bb && source <scratch>/venvs/bb/bin/activate &&
    pip install --no-index -r venv_bb_freeze.txt'    # on the new cluster
  ```

  Run this through `bash -lc`. A plain `ssh host 'module load ...'` has no `module` command: it fails without an
  error, and the venv is then built on the system Python 3.11.
- `ninja`, which torch's `load_inline` needs, is on the default PATH from the CVMFS gentoo prefix.
- `--gpus=h100:1` asks for a whole H100 80GB HBM3 on every cluster. The MIG slices (`nvidia_h100_80gb_hbm3_3g.40gb`
  and smaller) are separate gres names and are never picked by `h100`.
- The group allocation (`--account=def-<group>`, as in the sbatch header) exists on all three.

## Layout (identical paths on each cluster)

| path | contents | how to fill it |
|---|---|---|
| `<scratch>/utmist-bigger-bird` | working tree; submit from here (the sbatch uses `SLURM_SUBMIT_DIR`) | `rsync -az --exclude .git --exclude __pycache__ ./ <host>:<scratch>/utmist-bigger-bird/` from the Mac |
| `<scratch>/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct` | target model, 30 GB | `hf download nvidia/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct --local-dir ...` on the login node: under a minute on Rorqual and Nibi |
| `<scratch>/results/exp_33/ckpt/final` | exp 33 drafter, 811 MB | stream it from a cluster that has it: `ssh a 'tar -C <dir> -cf - final' \| ssh b 'tar -C <dir> -xf -'` |
| `experiments/exp_21_kascade/results/phase5/prompts_mk1_4848732_5_25_10.pt` (in the repo copy) | 1M facts gate prompts, 137 MB, not in git | stream it the same way and check its md5 |
| `<scratch>/data/exp33` (`EXP33_DATA`) | exp 33 source documents. The eval split is enough for the bench and facts-dev prompts: pg19 `data/test-*`, arxiv and govreport `document/test-*`, and wikipedia `20231101.en/train-00000-*`, 548 MB in total | stream those files from Fir and check their md5s. **Without them, exp 33's `eval_plan_v2` silently skips every source but code**: Rorqual once built a bench prompt set with 1 of 6 documents per length, and the jobs ran on it. `bench_honest` and `facts_dev` now refuse a set with fewer than 6 documents per length. `HF_HOME` (`<scratch>/hf_cache`) is not needed: the jobs run offline from local paths |
| `experiments/exp_31_fast_spec/results/prompts/honest_*evalv2.pt` (in the repo copy) | built bench prompt sets, 42 MB each, not in git | copy them from Fir rather than rebuilding, so every cluster times the same prompts (check the md5s) |
| `<scratch>/cache/exp31_prefill` | prefill cache (`BB_PREFILL_CACHE`) | built by the jobs; about 31 GB per 1M prompt, so never copied between clusters |
| `<scratch>/logs`, `<scratch>/results/exp_31` | job logs, results | `mkdir -p` |
| `~/.cache/torch_extensions/py312_cu132` | compiled `load_inline` kernels | rebuilt on first use; copying them saves a few minutes of GPU time |

## Differences

| | Fir | Rorqual | Nibi |
|---|---|---|---|
| H100s per node | 4 | 4 | 8 |
| GPU partitions | `gpubase_bygpu_b1` (3 h) to `b3` (1 day), `gpubackfill` | `gpubase_bygpu_b1` (3 h) to `b4` (3 days), `gpubackfill`; also MIG slices | `gpubase_bygpu_b1` (3 h) to `b5` (7 days), `gpubackfill`; also MIG slices |
| scratch quota | large (holds the 2.2 TB exp 31 cache) | 20 TB | 1 TiB: too small to save the 1M prefill cache (about 31 GB per item); submit the gate with `PFC=off` there |
| prefill cache present | yes (exp 31 facts + bench sets) | no | no |
| model, venv, repo, data on | /scratch | /project, symlinked from /scratch (see below) | /scratch |

- Timings are per cluster. Never put Fir numbers and Rorqual numbers in one table. Re-run every arm of a comparison
  on the cluster you quote, and name the cluster next to the numbers.
- The H100s themselves decode at the same speed: the spec decoder's drafting-off step measured 7.34 / 14.15 / 23.87
  ms/token on Fir and 7.44 / 14.29 / 24.04 on Rorqual (same prompts, ~1%). The storage notes below are about
  loading files, not about decode speed. Compare a speedup with the best plain decoder measured on the same cluster
  (`bench_honest --best-plain`), not with another arm's "plain" column.
- The bench's `PART=BPA` / `BPB` time the best plain decoder on the bench prompts (no drafter, no prefill cache
  needed): 128K + 512K with the review-fix H100 tests, and 1M with the drafter-only item 14 smoke.
- On a cluster with no prefill cache, the facts gate prefills each 1M item (about 70 to 90 s each). The `R1` to `R4`
  parts of `exp31_stack.sbatch` split the gate into quarters of about 20 minutes, so each fits a 1 h limit with room
  to spare. `GA` and `GB` are the halves for Fir, which has the cache.
- Outputs do not depend on the cluster. The 1M facts gate on Rorqual (fresh prefill, its own autotune choices)
  gave byte-identical text to Fir's run for all 25 items and 10 long answers. A text difference between clusters
  is therefore a bug, not noise.
- Before trusting a new cluster, run `PART=SMOKE` (15 min). It decodes gate item 14 and compares the outputs exactly
  with Fir's run, then runs the H100 tests.
- **Rorqual /scratch reads compressible files slowly** (Dec 2026). /scratch stores data compressed: the 30 GB model
  takes 13 GB on disk. Compressible files such as weights, torch's shared libraries and pickled tensors read back at
  25-50 MB/s, even with 64 MB direct reads, while random data reads at 2.3 GB/s. Loading the model took over 15
  minutes, and `import torch` from a /scratch venv took over 10 minutes. /project
  (`/project/<group>/<user>`) reads the same model at 730 MB/s. So on Rorqual the model, the venv, the drafter
  checkpoint and the repo copy live on /project, with symlinks at the /scratch paths the sbatch files use:

  ```bash
  ln -s /project/<group>/<user>/models <scratch>/models
  ln -s /project/<group>/<user>/venvs <scratch>/venvs
  ln -s /project/<group>/<user>/utmist-bigger-bird <scratch>/utmist-bigger-bird
  ln -s /project/<group>/<user>/exp33_ckpt <scratch>/results/exp_33/ckpt
  ln -s /project/<group>/<user>/data <scratch>/data
  ```

  For the same reason, a prefill cache on Rorqual /scratch would reload more slowly than recomputing it (31 GB at
  about 30 MB/s, against about 80 s of prefill), and /project (1 TB) is too small to hold one. Submit the gate parts
  with `PFC=off` on Rorqual. Symptom to look for: the job log stops after `nvidia-smi` or the tokenizer warning, and
  `srun --jobid <id> --overlap ps -u $USER -o pid,stat,wchan:20,args` shows python threads in `cl_sync_io_wait`.
  Logs and results are small and can stay on /scratch.
- Check a new cluster's storage before the first GPU job: `dd if=<model shard> of=/dev/null bs=64M iflag=direct`
  should read at hundreds of MB/s.
