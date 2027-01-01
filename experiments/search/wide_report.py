"""Check the paired development pilot and reproduce its report without GPU access."""
import argparse
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import mean

from experiments.atlas.atlas_report import paired
from experiments.search.wide_read import JOBS, WIDTHS, choose, coverage

ARCHIVE = Path(__file__).parent / "results" / "wide_bl1m_dev.json"


def validate(run):
    rows = run["rows"]
    assert [r["name"] for r in rows] == [f"1048576_babilong_{t}_{i}" for t, i in JOBS]
    assert len({r["sha256"] for r in rows}) == len(JOBS)
    arms = choose(rows)
    assert [tuple(a) for a in run["arms"]] == arms
    if arms:
        assert run["gate"]["ok"] and min(run["cosine"]) > .98
    for r in rows:
        assert set(r["arms"]) == {f"{mode}{w}" for mode, w in arms}
        cuts = r["retrieved"]
        before = 0
        for w in WIDTHS:
            cut = cuts[str(w)]
            assert 0 <= before <= cut["hits"] <= r["facts"] and r["facts"] > 0
            assert cut["search_s"] > 0 and w * 1024 - 96 <= cut["tokens"] <= w * 1024 + 512
            before = cut["hits"]
        for mode, w in arms:
            rec = r["arms"][f"{mode}{w}"]
            assert rec["score"] in (0, 1) and 0 <= rec["hits"] <= cuts[str(w)]["hits"]
            assert 2048 - 64 <= rec["tokens"] <= 2048 + 512
            assert rec["answer_s"] > 0 and rec["select_s"] > 0
            assert isclose(rec["seconds"], cuts[str(w)]["search_s"] + rec["answer_s"] + rec["select_s"])
    return rows


def regrade(rows):
    """Optional independent check against the pinned bAbI targets (requires dataset access)."""
    from bigger_bird.eval import babilong as bl

    for row, (task, i) in zip(rows, JOBS, strict=True):
        gold = bl._samples(task)[i]["target"].strip()
        for key, rec in row["arms"].items():
            assert bl.score_vocab(rec["response"], gold, bl.vocab(task)) == rec["score"], (row["name"], key)
    print("Verified every answer against the pinned dataset.")


def report(run, check_targets=False):
    rows = validate(run)
    print("Retrieval: mean story-token recall, complete stories, search seconds")
    for w in WIDTHS:
        recall, complete = coverage(rows, w)
        print(f"{w}K {recall:.2%} {complete}/{len(rows)} {mean(r['retrieved'][str(w)]['search_s'] for r in rows):.3f}")
    if not run["arms"]:
        print("Stopped after retrieval")
        return
    if check_targets:
        regrade(rows)
    scores = {}
    print("First read: correct, final story-token recall, mean seconds (selection, answer, total incl. search)")
    for mode, w in run["arms"]:
        key = f"{mode}{w}"
        data = [r["arms"][key] for r in rows]
        label = f"{mode}-{w}K"
        scores[label] = [a["score"] for a in data]
        recall = mean(a["hits"] / r["facts"] for a, r in zip(data, rows, strict=True))
        t = [mean(a[field] for a in data) for field in ("select_s", "answer_s", "seconds")]
        print(f"{label} {sum(scores[label])}/{len(rows)} {recall:.2%}", *(f"{x:.3f}" for x in t))
    for a, b in combinations(scores, 2):
        won, lost, p = paired(scores[b], scores[a])
        print(f"{b} vs {a}: +{won} / -{lost}, exact paired p = {p:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--regrade", action="store_true", help="check saved model outputs against bAbI targets")
    args = parser.parse_args()
    report(json.loads(args.file.read_text()), args.regrade)
