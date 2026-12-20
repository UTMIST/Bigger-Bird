#!/bin/bash
#SBATCH --account=def-guerzhoy
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/dwjj/logs/%x-%j.out
# Exp 31 full stack: exp 33 EAGLE-3 drafter (attach_drafter, fused round bookkeeping, lookup branch) + wg_read_v2
# FAST (WG_V2_FAST=1) + exp 32 split-K FP8 linears. Lossless (every arm match=True vs its own plain).
#   PART=S: H100 tests (ext hook / fused bookkeeping / wg2), then bench_honest at 128K + 512K
#   PART=M: bench_honest at 1M
#   PART=SO / MO: the same on the OOD-template prompt set (128K + 512K / 1M)
#   PART=D / D2: long gate idx 14 four ways (before / after the capacity fix)
#   PART=FD: facts-style DEV trajectories at 1M (facts_dev.py: dev documents, dev-only fact templates), their
#   drafter traces (exp 33 dyn_tree collect) and the hit-gated suffix gate scored on them (lookup_gate_sim --facts)
#   PART=GA / GB: the 1M facts gate halves (items 0-9 + 10 long / items 10-24) with the drafter (--ext); the
#   drafter path prefills the WHOLE prompt (the gated target state) and primes the drafter with prime_drafter
# bench_honest: 8 held-out prompts per length, 256 + 1024 tokens; arms plain, self-draft (default view), drafter
# tree+lookup (4,8,12,3) and pure tree (8,6,15,0), graph-timed round parts for predicted vs measured.
set -eo pipefail
: "${PART:?set PART=S, M, GA, GB or D (or a list, e.g. "D M")}"
module load StdEnv/2023 gcc/12.3 python/3.12 cuda/13.2 arrow/24.0.0
source /scratch/dwjj/venvs/bb/bin/activate
export SCRATCH=/scratch/dwjj BB_QUANT=bf16 BB_MODEL=nemotron HF_HOME=/scratch/dwjj/hf_cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}${PYTHONPATH:+:$PYTHONPATH}"
export WG_V2_FAST=1
cd "${SLURM_SUBMIT_DIR:-/scratch/dwjj/utmist-bigger-bird}"
OUT=/scratch/dwjj/results/exp_31
CKPT=${CKPT:-/scratch/dwjj/results/exp_33/ckpt/final}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv
BENCH="python -m experiments.exp_31_fast_spec.bench_honest --lens 256 1024 --read-kernel wg2 --linears splitk \
  --drafter $CKPT --ext-arms 4,8,12,3;8,6,15,0 --lsfx 6,5,2,3"          # + the hit-gated suffix round (0000L)
for P in $PART; do                                # PART may list several parts, run in order (e.g. "D M")
case "$P" in
  S)
    # failures are reported, not fatal: every bench arm below checks match=True against its own plain decode
    { WG_V2_FAST=0 python -m pytest tests/test_exp31_ext_hook.py tests/test_exp31_ext_round.py \
      tests/test_exp31_paths_long.py tests/test_exp31_prefill_cache.py tests/test_exp31_fast_spec.py \
      tests/test_exp31_determinism.py tests/test_exp31_suffix_lookup.py -q -rf \
      --tb=line 2>&1 || true; } | tail -15
    python -m pytest tests/test_exp31_ext_hook.py tests/test_exp31_paths_long.py -q -rf --tb=line \
      -k "external_tree or fused_and_torch or extend_advances or paths_rows or stop_inside" 2>&1 | tail -8   # again on the FAST build
    # --host-check-ab: plain / self-draft / drafter arms again with generate's old blocking host reads (0000K)
    $BENCH --tokens 131072 524288 --host-check-ab --out "$OUT/exp31_stack_S${TAG}.json"
    # stackS4 11871723: the CUDA evict-view reload test failed once on the H100 (decoder state differs), passed in
    # S3 and 6 / 6 on the 3080. Repeat it with the per-item diagnostic.
    for i in 1 2 3 4 5; do
      { WG_V2_FAST=0 python -m pytest tests/test_exp31_prefill_cache.py -q -k evict_view -p no:cacheprovider \
        --tb=line 2>&1 || true; } | grep -E "passed|failed|differs" | tail -2
    done
    ;;
  FD)
    FDIR="$OUT/facts_dev${TAG}"
    python -m experiments.exp_31_fast_spec.facts_dev --lengths 1048576 --out "$FDIR"
    python -m experiments.exp_33_long_drafter.dyn_tree collect --eval "$FDIR/evalfdev_*.pt" --drafter "$CKPT" \
      --out "$FDIR/traces.pt"
    python -m experiments.exp_31_fast_spec.lookup_gate_sim --facts --online-bits 22 --traces "$FDIR/traces.pt" \
      --eval "$FDIR/evalfdev_*.pt" --out "$FDIR/lookup_gate_facts.json"
    ;;
  SO)                                                # OOD question templates (bench_honest.OOD_TASKS), same documents
    $BENCH --tokens 131072 524288 --prompt-set ood --no-niah --out "$OUT/exp31_stack_SO${TAG}.json"
    ;;
  MO)
    $BENCH --tokens 1048576 --prompt-set ood --no-niah --out "$OUT/exp31_stack_MO${TAG}.json"
    ;;
  M)
    $BENCH --tokens 1048576 --host-check-ab --out "$OUT/exp31_stack_M${TAG}.json"
    # prefill cache at scale: reload 2 of the 1M prompts saved above (read-only); plain_sha256 / first_token must
    # equal the computed run's, and prefill_cache.load_s vs compute_s is the reload saving
    $BENCH --tokens 1048576 --labels pg190,niahdoc0 --lens 256 --prefill-cache read \
      --out "$OUT/exp31_stack_M${TAG}_reload.json"
    ;;
  GA|GB)
    PART=$P python - <<'PY'
import os, torch
src = "/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_5_25_10.pt"
d = "benchmarks/exp_21_kascade/phase5"
os.makedirs(d, exist_ok=True)
p = torch.load(src)
part = os.environ["PART"]                  # each half writes only its own slice (the halves run concurrently)
sl, name = (p[:10], "5_10_10") if part == "GA" else (p[10:], "15_15_0")
torch.save(sl, f"{d}/prompts_mk1_4848732_{name}.pt.tmp")
os.replace(f"{d}/prompts_mk1_4848732_{name}.pt.tmp", f"{d}/prompts_mk1_4848732_{name}.pt")
print("sliced idx", part, [x["idx"] for x in sl], flush=True)
PY
    # prime_drafter (full-prompt prefill, drafter primed without touching the target) on the H100 first
    python -m pytest tests/test_exp31_ext_hook.py -q -rf --tb=short -k "prime or stop_inside or external_tree" \
      2>&1 | tail -8
    python -m pytest tests/test_exp31_ext_round.py -q -rf --tb=short 2>&1 | tail -4   # incl. duplicate table keys
    if [ "$P" = GA ]; then                         # two fresh processes: bit-identical target (autotune_pin)
      python -m pytest tests/test_exp31_determinism.py -q -rf --tb=short 2>&1 | tail -4
    fi
    if [ "$P" = GA ]; then RANGE="--start 5 --n 10 --long-n 10"; else RANGE="--start 15 --n 15 --long-n 0"; fi
    python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 --bytes 4848732 $RANGE --fp8 \
      --decoder fastspec --gamma 0 --k-ws 0 --no-tail --read-kernel wg2 --linears splitk \
      --drafter "$CKPT" --ext 4,8,12,3 --prime-tail 1024 --prefill-cache on --tag "facts_1m_stack_part$P"
    ;;
  D)
    # long item idx 14 differed between the passing stack gate (11846252) and the combo gate (11720735), both
    # lossless by test. Same prompt, four ways: plain from the gate's cached prefill, plain from a fresh prefill
    # (prefill determinism across processes), the drafter, and the combo gate's self-draft config.
    python - <<'PY'
import os, torch
src = "/scratch/dwjj/utmist-bigger-bird/benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_5_25_10.pt"
d = "benchmarks/exp_21_kascade/phase5"
p = [x for x in torch.load(src) if x["idx"] == 14]
assert len(p) == 1 and "long_ids" in p[0]
torch.save(p, f"{d}/prompts_mk1_4848732_14_1_1.pt")
PY
    EF="python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 --bytes 4848732 --start 14 --n 1 \
      --long-n 1 --fp8 --read-kernel wg2 --linears splitk --no-tail"
    $EF --decoder fastspec-plain --gamma 0 --k-ws 0 --prefill-cache read --tag diag14_plain_cached
    $EF --decoder fastspec-plain --gamma 0 --k-ws 0 --prefill-cache off --tag diag14_plain_fresh
    $EF --decoder fastspec --gamma 0 --k-ws 0 --drafter "$CKPT" --ext 4,8,12,3 --prime-tail 1024 \
      --prefill-cache read --tag diag14_drafter
    $EF --decoder fastspec --gamma 12 --n-dfwd 4 --hier-k 4 --tree-sib 3 --k-ws 16 --tile-mode v8 \
      --draft-view evict --ev-keep 8192 --prefill-cache read --tag diag14_selfdraft
    ;;
  D2)
    # after the capacity fix (FastSpecDecoder.capacity_for): long idx 14 must decode identically under plain, the
    # drafter, and the combo self-draft config (before it: 151 / 151 / 172 tokens). (eval_facts forces gamma 0 for
    # fastspec-plain, so a "plain --gamma 12" run would only repeat plain.)
    test -f benchmarks/exp_21_kascade/phase5/prompts_mk1_4848732_14_1_1.pt
    EF="python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 --bytes 4848732 --start 14 --n 1 \
      --long-n 1 --fp8 --read-kernel wg2 --linears splitk --no-tail --prefill-cache read"
    $EF --decoder fastspec-plain --gamma 0 --k-ws 0 --tag diag14cap_plain_g0
    $EF --decoder fastspec --gamma 0 --k-ws 0 --drafter "$CKPT" --ext 4,8,12,3 --prime-tail 1024 --tag diag14cap_drafter
    $EF --decoder fastspec --gamma 12 --n-dfwd 4 --hier-k 4 --tree-sib 3 --k-ws 16 --tile-mode v8 \
      --draft-view evict --ev-keep 8192 --tag diag14cap_selfdraft
    ;;
esac
done
