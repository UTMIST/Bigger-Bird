"""Exp 35: data/eval disjointness verification against exp 33 evalv2 and exp 21 eval_facts.

Proves (and enforces at data-generation time) that training data stays strictly disjoint from:
  1. exp 33 evalv2 documents (different dataset splits, wiki rows, code packages, and zero overlapping doc names).
  2. exp 21 eval_facts.py test set (all facts templates, questions, and RULER/NIAH haystack fillers).

The name check against evalv2 is incomplete on its own: exp 33's logs keep only the first 4 names of a train document
and the first 20 of an eval document. The structural check (`check_train_split`) is the complete one: exp 33's
`build_doc` draws every part of a document from a single split pool, so the document is in the train split iff its
names are `<source>:train:<i>` (pg19 / arxiv / govreport / wiki), `code:<pkg>/...` with pkg in CODE_TRAIN, or its
chat id is `chat:train:<prompt_id>`. evalv2 draws only from the eval pools (`:eval:` names, CODE_EVAL packages).
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
from pathlib import Path
from typing import Iterable, Optional

from experiments.exp_33_long_drafter import data as D

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALV2_LOG = REPO_ROOT / "experiments/exp_33_long_drafter/results/v2/evalv2_log.json"

# Superset of exp33's FORBIDDEN list: adds eval_facts.py question prefixes and NIAH needle prefixes.
FACTS_QUESTION_PREFIXES = (
    "What is the access code for the",
    "What is the serial number of the",
    "What is the ticket number for the",
    "What is the PIN for the",
    "A special magic number is hidden",
    "One of the special magic numbers for",
)
EXP35_FORBIDDEN = tuple(dict.fromkeys(D.FORBIDDEN + FACTS_QUESTION_PREFIXES))


def is_clean_text(text: str) -> bool:
    """True iff `text` contains no RULER/NIAH haystack filler or eval_facts template string."""
    return D.clean(text) and not any(f in text for f in EXP35_FORBIDDEN)


def load_facts_templates() -> list[tuple[str, str]]:
    """Parse (fact_template, question_template) pairs directly from experiments/exp_21_kascade/eval_facts.py."""
    path = REPO_ROOT / "experiments/exp_21_kascade/eval_facts.py"
    tree = ast.parse(path.read_text())
    out: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id == "TEMPLATES" and isinstance(node.value, ast.List):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Tuple) and len(elt.elts) == 3:
                        fact = ast.literal_eval(elt.elts[1])
                        ques = ast.literal_eval(elt.elts[2])
                        out.append((fact, ques))
    return out


def load_ruler_fillers() -> list[str]:
    """Parse _NOISE_FILLER and _ESSAY_FILLER strings from bigger_bird/eval/ruler/ruler_dataset.py."""
    path = REPO_ROOT / "bigger_bird/eval/ruler/ruler_dataset.py"
    tree = ast.parse(path.read_text())
    fillers: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id in ("_NOISE_FILLER", "_ESSAY_FILLER"):
                fillers += ast.literal_eval(node.value)
    return fillers


def load_evalv2_doc_names(evalv2_log: Optional[str | Path] = None, evalv2_dir: Optional[str | Path] = None) -> set[str]:
    """Collect all held-out document names from evalv2_log.json and/or evalv2 .pt shards."""
    names: set[str] = set()
    log_path = Path(evalv2_log) if evalv2_log else DEFAULT_EVALV2_LOG
    if log_path.exists():
        data = json.loads(log_path.read_text())
        for d in data.get("docs", []):
            for n in d.get("names", []) or []:
                names.add(str(n))
    if evalv2_dir:
        import torch

        p = Path(evalv2_dir)
        pts = sorted(glob.glob(str(p / "eval*.pt"))) if p.is_dir() else sorted(glob.glob(str(p)))
        for f in pts:
            for traj in torch.load(f, weights_only=False):
                for n in traj.get("meta", {}).get("names", []) or []:
                    names.add(str(n))
    return names


def check_facts_and_ruler_blocked() -> list[str]:
    """Verify every eval_facts template/question and every RULER filler is rejected by `is_clean_text`."""
    errors: list[str] = []
    for fact, ques in load_facts_templates():
        sample_f = fact.format("blue", "123456")
        sample_q = ques.format("blue")
        if is_clean_text(sample_f):
            errors.append(f"eval_facts fact template not blocked: {sample_f!r}")
        if is_clean_text(sample_q):
            errors.append(f"eval_facts question template not blocked: {sample_q!r}")
    for s in load_ruler_fillers():
        if is_clean_text(s):
            errors.append(f"RULER filler not blocked: {s!r}")
    if set(D.CODE_TRAIN) & set(D.CODE_EVAL):
        errors.append(f"CODE_TRAIN and CODE_EVAL overlap: {set(D.CODE_TRAIN) & set(D.CODE_EVAL)}")
    return errors


SPLIT_SOURCES = ("pg19", "arxiv", "govreport", "wiki")


def check_train_split(meta: dict) -> list[str]:
    """Structural split check: every recorded name / id of the document must come from its source's train pool."""
    src = str(meta.get("source", ""))
    if src == "chat":
        cid = str(meta.get("id", ""))
        return [] if cid.startswith("chat:train:") else [f"chat id not from ultrachat train_sft: {cid!r}"]
    names = [str(n) for n in (meta.get("names") or [])]
    if not names:
        return [f"{src} document has no recorded names"]
    errors: list[str] = []
    for n in names:
        if src in SPLIT_SOURCES:
            if not n.startswith(f"{src}:train:"):
                errors.append(f"{src} doc name not from the train split: {n}")
        elif src == "code":
            pkg = n.split(":", 1)[1].split("/", 1)[0] if n.startswith("code:") else ""
            if pkg not in D.CODE_TRAIN:
                errors.append(f"code doc not from a CODE_TRAIN package: {n}")
        else:
            errors.append(f"unknown training source {src!r}: {n}")
    return errors


def check_doc_meta(meta: dict, eval_names: set[str]) -> list[str]:
    """Check one training trajectory/document metadata dict against evalv2 and eval_facts invariants."""
    errors: list[str] = check_train_split(meta)
    src = str(meta.get("source", ""))
    if src == "niah_doc":
        errors.append("niah_doc source is eval-only and forbidden in training")
    names = [str(n) for n in (meta.get("names") or [])]
    for n in names:
        if n in eval_names:
            errors.append(f"train doc name collides with evalv2: {n}")
        if ":eval:" in n:
            errors.append(f"train doc name comes from eval split: {n}")
        if n.startswith("code:"):
            pkg = n.split(":", 1)[1].split("/", 1)[0]
            if pkg in D.CODE_EVAL:
                errors.append(f"train code doc from eval package {pkg!r}: {n}")
    for q in meta.get("questions") or []:
        if isinstance(q, str) and not is_clean_text(q):
            errors.append(f"forbidden text in question: {q[:80]!r}")
    return errors


def check_trajectories(
    trajs: Iterable[dict],
    eval_names: set[str],
    *,
    decode_fn=None,
) -> dict:
    """Verify a collection of training trajectories is disjoint from evalv2 and eval_facts."""
    errors = check_facts_and_ruler_blocked()
    n_checked = 0
    seen_sources: dict[str, int] = {}
    for i, t in enumerate(trajs):
        n_checked += 1
        meta = t.get("meta", {})
        src = str(meta.get("source", "unknown"))
        seen_sources[src] = seen_sources.get(src, 0) + 1
        for err in check_doc_meta(meta, eval_names):
            errors.append(f"traj[{i}]: {err}")
        if decode_fn is not None and "fed" in t:
            txt = decode_fn(t["fed"].tolist())
            if not is_clean_text(txt):
                errors.append(f"traj[{i}]: forbidden haystack/facts text found in decoded fed tokens")
    return {
        "ok": len(errors) == 0,
        "n_checked": n_checked,
        "n_eval_names": len(eval_names),
        "sources": seen_sources,
        "errors": errors[:50],
        "n_errors": len(errors),
    }


def check_log_files(log_paths: Iterable[str | Path], eval_names: set[str]) -> dict:
    """Verify train*_log.json files are disjoint from evalv2 and eval_facts."""
    errors = check_facts_and_ruler_blocked()
    n_docs = 0
    seen_sources: dict[str, int] = {}
    for lp in log_paths:
        data = json.loads(Path(lp).read_text())
        for i, d in enumerate(data.get("docs", [])):
            n_docs += 1
            src = str(d.get("source", "unknown"))
            seen_sources[src] = seen_sources.get(src, 0) + 1
            for err in check_doc_meta(d, eval_names):
                errors.append(f"{Path(lp).name}[{i}]: {err}")
    return {
        "ok": len(errors) == 0,
        "n_docs": n_docs,
        "n_eval_names": len(eval_names),
        "sources": seen_sources,
        "errors": errors[:50],
        "n_errors": len(errors),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify exp 35 training data disjointness vs evalv2 and eval_facts.")
    ap.add_argument("--train-dir", default="", help="Directory of train shards (*.pt) and/or *_log.json")
    ap.add_argument("--evalv2-log", default=str(DEFAULT_EVALV2_LOG))
    ap.add_argument("--evalv2-dir", default="", help="Optional dir of evalv2*.pt shards")
    ap.add_argument("--logs-only", action="store_true", help="Check *_log.json only (fast, no shard load)")
    a = ap.parse_args(argv)

    eval_names = load_evalv2_doc_names(a.evalv2_log, a.evalv2_dir or None)
    if not a.train_dir:
        errs = check_facts_and_ruler_blocked()
        res = {"ok": len(errs) == 0, "n_eval_names": len(eval_names), "errors": errs}
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    p = Path(a.train_dir)
    if a.logs_only:
        logs = sorted(p.glob("*_log.json"))
        res = check_log_files(logs, eval_names)
    else:
        import torch

        pts = sorted(f for f in p.glob("*.pt") if not f.name.endswith("_state.pt"))
        if pts:
            def _iter_trajs():
                for f in pts:
                    for t in torch.load(f, weights_only=False):
                        yield t
            res = check_trajectories(_iter_trajs(), eval_names)
        else:
            res = check_log_files(sorted(p.glob("*_log.json")), eval_names)

    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
