"""Validate and summarize Stage S raw records locally, without CUDA or downloads."""
import argparse
from collections import Counter
import gzip
import json
from math import comb
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.atlas.atlas import metrics, FINAL_MAX, PROBE_MAX


def paired(x, y):
    wins = sum(a > b for a, b in zip(x, y, strict=True))
    losses = sum(a < b for a, b in zip(x, y, strict=True))
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses)+1)) / (2**n))
    return wins, losses, p


def interval(wins, losses, n):
    # Resampling paired binary differences is equivalent to sampling these three counts.
    p = np.array([losses, n - wins - losses, wins]) / n
    draws = np.random.default_rng(20261230).multinomial(n, p, 100_000)
    return np.percentile((draws[:, 2] - draws[:, 0]) * 100 / n, [2.5, 97.5])


def check_round(root):
    """Reproduce the counts behind the demo, the primary result and the scale check."""
    pilot = read(root / "s2p")
    rs = read(root / "s2fresh")
    assert [r["id"] for r in read(root / "s1p")] == [r["id"] for r in pilot]
    assert len({r["id"] for r in pilot + rs}) == len(pilot) + len(rs)
    assert all(len(set(r["support"])) == 2 for r in rs)
    configs = [json.loads((root / tag / "run.json").read_text()) for tag in ["s2p", "s2fresh"]]
    for k in ["model", "index", "source"]:
        assert configs[0][k] == configs[1][k]
    check_neutral(rs, root / "s2edit" / "neutral.jsonl")
    for metric in ("both", "em"):
        win, loss, p = paired(*([r["arms"][name][metric] for r in rs] for name in ["guided2", "text2"]))
        low, high = interval(win, loss, len(rs))
        print(f"{metric} +{win}/-{loss}, p={p:.5g}, difference {100*(win-loss)/len(rs):.3f} pp [95% {low:.2f}, {high:.2f}]")
    print("Direct", sum(r["probe_tokens"] == 0 for r in rs))
    print("Mean tokens, probe plus final", mean(r["probe_tokens"] + r["arms"]["guided2"]["tokens"] for r in rs))
    for arm in ["text2", "guided2"]:
        outside = [r["arms"][arm] for r in rs if set(r["arms"][arm]["ids"]) - set(r["arms"]["bm32"]["ids"])]
        recovered = [x for x in outside if x["both"]]
        print(arm, "outside", len(outside), "complete", len(recovered), "complete and exact", sum(x["em"] for x in recovered))
    pts = json.loads((root / "scale_s1" / "scale.json").read_text())["points"]
    assert len(pts) == 6 and len(pts[-1]["matches"]) == 16 and all(pts[-1]["matches"])
    for key in ["docs", "tokens"]:
        assert pts[-1][key] == configs[0]["index"][key]
    for pt in pts:
        print(pt["docs"], pt["tokens"], round(median(pt["query_s"]) * 1e3, 2), "ms")


def read(folder):
    cfg = json.loads((folder / "run.json").read_text())
    start, count = cfg["args"]["start"], cfg["args"]["count"]
    assert cfg["completed"] == count, "Partial run"
    bundle = folder / "rows.jsonl.gz"
    if bundle.exists():
        with gzip.open(bundle, "rt") as f:
            lines = f.readlines()
        assert len(lines) == count
        assert not (folder / f"{start:04d}.json").exists(), "Choose the bundle or numbered files"
    else:
        lines = [(folder / f"{i:04d}.json").read_text() for i in range(start, start+count)]
    data = []
    totals = Counter()
    budget = {"closed": 0, "bm2": 2, "text2": 2, "guided2": 2, "bm32": 32}
    for line in lines:
        r = json.loads(line)
        assert r["probe_tokens"] <= PROBE_MAX
        assert r["support"]
        if "guided2" in r["arms"]:
            assert (r["probe_tokens"] == 0) == (len(r["explicit"]) >= 2)
            assert r["arms"]["bm2"]["ids"] == r["arms"]["bm32"]["ids"][:2]
            for arm in ("text2", "guided2"):
                if r["trace"][arm]:
                    edge, = r["trace"][arm]
                    assert edge["src"] in r["arms"]["bm32"]["ids"]
                    assert r["arms"][arm]["ids"] == [edge["src"], edge["dst"]]
                    assert 0 <= edge["lo"] < edge["hi"] <= r["probe_tokens"]
                else:
                    assert r["arms"]["text2"]["ids"] == r["arms"]["guided2"]["ids"]
        for k, result in r["arms"].items():
            titles = [r["pages"][str(j)][0] for j in result["ids"]]
            assert len(set(result["ids"])) == len(result["ids"])
            assert len(titles) <= budget.get(k, 8)
            assert result["tokens"] <= (PROBE_MAX if k == "bm32" else FINAL_MAX)
            assert result["both"] == set(r["support"]).issubset(titles)
            totals[k] += result["both"]
            assert ("response" in result) == (k in cfg["args"]["arms"].split(","))
            if "response" in result:
                assert metrics(result["response"], r["answer"]) == (result["em"], result["f1"])
                totals[k+"_em"] += result["em"]
        data.append(r)
    assert len({r["id"] for r in data}) == count
    assert dict(totals) == cfg["totals"]
    return data


def check_neutral(rs, path):
    other = [json.loads(line) for line in path.read_text().splitlines()]
    scores = []
    for row, control in zip(rs, other, strict=True):
        assert row["id"] == control["id"]
        assert row["arms"]["text2"]["ids"] == control["lexical"]
        if row["probe_tokens"] == 0:
            assert row["arms"]["guided2"]["ids"] == control["ids"]
        scores.append(int(set(row["support"]).issubset(control["titles"])))
    print("Neutral probe complete evidence", sum(scores), "of", len(rs))
    for name in ("text2", "guided2"):
        win, loss, p = paired([r["arms"][name]["both"] for r in rs], scores)
        print(f"{name} vs neutral, evidence: +{win}/-{loss} p={p:.5g}")


def report(rs, primary, compare):
    print("n", len(rs), Counter(r["kind"] for r in rs))
    print("arm         all  exact   F1%  mean final prompt tokens")
    for k in rs[0]["arms"]:
        vals = [r["arms"][k] for r in rs]
        em = sum(v["em"] for v in vals) if "em" in vals[0] else "-"
        f = f'{100*mean(v["f1"] for v in vals):5.1f}' if "f1" in vals[0] else "    -"
        print(f'{k:10s} {sum(v["both"] for v in vals):4d} {em:6} {f} {mean(v["tokens"] for v in vals):7.1f}')
    for arm in compare:
        for metric in ("both", "em"):
            if metric not in rs[0]["arms"][arm]:
                continue
            win, loss, p = paired(*([r["arms"][k][metric] for r in rs] for k in (primary, arm)))
            print(f"{primary} vs {arm}, {metric}: +{win}/-{loss} p={p:.5g}")
    for k in ["probe_tokens", "bm25_s", "expand_s", "active_s", "neutral_s", "wall_s"]:
        print(k, "mean", round(mean(r[k] for r in rs), 4), "median", round(median(r[k] for r in rs), 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--primary")
    p.add_argument("--compare")
    p.add_argument("--neutral", type=Path)
    p.add_argument("--round", action="store_true", help="Verify an entire results directory instead of a single run")
    p.add_argument("--breakdown", action="store_true")
    a = p.parse_args()
    if a.round:
        check_round(a.folder)
        raise SystemExit
    rows = read(a.folder)
    if "guided2" in rows[0]["arms"]:
        a.primary = a.primary or "guided2"
        a.compare = a.compare or "text2,bm2,bm8,bm32,lexical"
    else:
        a.primary = a.primary or "raw"
        a.compare = a.compare or "bm8,bm32,lexical,neutral"
    report(rows, a.primary, a.compare.split(","))
    if a.neutral:
        check_neutral(rows, a.neutral)
    if a.breakdown:
        for kind in sorted({r["kind"] for r in rows}):
            report([r for r in rows if r["kind"] == kind], a.primary, a.compare.split(","))
