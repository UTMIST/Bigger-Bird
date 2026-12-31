"""Verify the saved Stage T records and recompute paired results without a GPU."""

import argparse
import gzip
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.atlas.atlas import FINAL_MAX, PROBE_MAX, mentions, metrics
from experiments.atlas.atlas_blocks import layout
from experiments.atlas.atlas_pair import pair_plans
from experiments.atlas.atlas_report import interval, paired, read
from experiments.atlas.atlas_t import direct, shared_first
from experiments.atlas.atlas_t_run import ANCHOR, FRESH, ORDER_SEED, PILOT, arms, check_index

ROOT = Path(__file__).parent / "results" / "atlas_20261230"


def load_run(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def verify(run, earlier):
    args, rows = run["args"], run["rows"]
    split, cap = args["split"], args["budget"]
    indices = {"dev": PILOT, "fresh": FRESH, "anchor": ANCHOR}[split]
    assert [r["i"] for r in rows] == list(indices), "partial or reordered"
    assert len({r["id"] for r in rows}) == len(rows)
    if split != "dev":
        check_index(run["index"], indices)
        assert {r["id"] for r in rows}.isdisjoint(r["id"] for r in earlier)
    else:
        assert [r["id"] for r in rows] == [r["id"] for r in earlier[:len(rows)]]
    if split == "anchor":
        assert cap == 6 and "anchor" in run["check"]["cosine"]
    assert min(run["check"]["cosine"].values()) > 0.98
    assert all(mae < 0.003 and peak < 0.035 for mae, peak in run["check"]["errors"])
    assert run["order_seed"] == ORDER_SEED
    rng = random.Random(ORDER_SEED)
    names = arms(split, cap)
    for row in rows:
        assert list(row["arms"]) == rng.sample(names, len(names))
        assert row["support"] and set(map(str, row["first"])) <= row["pages"].keys()
        for k, a in row["arms"].items():
            ids = a["ids"]
            assert len(ids) == len(set(ids)) <= int(k[-1])
            assert 0 < a["tokens"] <= FINAL_MAX
            titles = {row["pages"][str(i)][0] for i in ids}
            assert a["both"] == int(set(row["support"]) <= titles)
            assert ("response" in a) == (not k.startswith("neutral"))
            if "response" in a:
                assert (a["em"], a["f1"]) == metrics(a["response"], row["answer"])
            n = a["probe_tokens"]
            assert 0 <= n <= PROBE_MAX + (128 if k.startswith("neutral") else 0)
            assert 0 <= a["probe_ms"] <= a["selection_ms"] <= a["ms"]
            if k not in ("lexical8", "guided2"):
                assert a["direct"] == direct(row["first"], a["explicit"])
                if a["direct"]:
                    assert ids == row["first"][:len(ids)]
            if k.startswith("text") or k == "lexical8" or a["direct"]:
                assert not n
            elif row["first"]:
                assert n
            if n and k.startswith(("sparse", "neutral", "anchor")):
                assert a["edges"] == layout(n, a["bounds"])[1]
            else:
                assert a["edges"] == n * (n + 1) // 2
            for link in a["trace"]:
                assert link["src"] in row["first"]
                if n:
                    assert 0 <= link["lo"] < link["hi"] <= n
                if "weight" in link:
                    multiplier = link["attention"] if n else 1
                    assert link["score"] == link["weight"] * multiplier
        for b in ([4, 6] if split == "dev" else [cap]):
            full, sparse = [row["arms"][f"{m}{b}"] for m in ("full", "sparse")]
            assert full["probe_tokens"] == sparse["probe_tokens"]
            assert full.get("bounds") == sparse.get("bounds")
            if sparse["direct"]:
                assert full["ids"] == sparse["ids"] == row["arms"][f"text{b}"]["ids"]
            if split == "anchor":
                hub = row["arms"]["anchor6"]
                assert hub["probe_tokens"] == sparse["probe_tokens"]
                assert sparse["edges"] <= hub["edges"] <= full["edges"]
                if hub["probe_tokens"]:
                    assert hub["bounds"] == shared_first(sparse["bounds"])


def summary(rows, arm):
    values = [r["arms"][arm] for r in rows]
    active = [a for a in values if a["probe_tokens"]]
    possible = sum(a["probe_tokens"] * (a["probe_tokens"] + 1) // 2 for a in active)
    result = dict(n=len(rows), both=sum(a["both"] for a in values), probes=len(active),
                  mean_articles=mean(len(a["ids"]) for a in values),
                  probe_tokens=mean(a["probe_tokens"] for a in values),
                  final_tokens=mean(a["tokens"] for a in values))
    if active:
        result.update(probe_ms=median(a["probe_ms"] for a in active),
                      edges=sum(a["edges"] for a in active), possible=possible,
                      edge_fraction=sum(a["edges"] for a in active) / possible)
    if "em" in values[0]:
        result.update(em=sum(a["em"] for a in values), f1=mean(a["f1"] for a in values),
                      selection_ms=median(a["selection_ms"] for a in values),
                      read_ms=median(a["ms"] - a["selection_ms"] for a in values),
                      median_ms=median(a["ms"] for a in values),
                      p90_ms=float(np.percentile([a["ms"] for a in values], 90)),
                      mean_ms=mean(a["ms"] for a in values))
    return result


def choose(dev):
    small, large = (summary(dev["rows"], k) for k in ("sparse4", "sparse6"))
    return 4 if small["both"] >= large["both"] - 3 and small["em"] >= large["em"] - 2 else 6


def comparison(rows, primary, other, metric):
    wins, losses, p = paired(*([r["arms"][k][metric] for r in rows] for k in (primary, other)))
    low, high = interval(wins, losses, len(rows))
    return f"+{wins}/-{losses}, {100 * (wins - losses) / len(rows):+.2f} pp [{low:.2f}, {high:.2f}], p={p:.5g}"


def report(run):
    rows, args = run["rows"], run["args"]
    b = args["budget"] or choose(run)
    primary = "anchor6" if args["split"] == "anchor" else f"sparse{b}"
    print(args["split"], len(rows), "reader cap", b, Counter(r["kind"] for r in rows),
          "reference title counts", Counter(len(set(r["support"])) for r in rows))
    for k in arms(args["split"], args["budget"]):
        stats = summary(rows, k)
        print(k, {name: round(v, 4) for name, v in stats.items()})
        if k == primary:
            continue
        for metric in (["both"] if k.startswith("neutral") else ["both", "em"]):
            print(primary, "vs", k, metric, comparison(rows, primary, k, metric))
        if "em" in stats:
            print("faster", sum(r["arms"][primary]["ms"] < r["arms"][k]["ms"] for r in rows))
    active = [r for r in rows if r["arms"][primary]["probe_tokens"]]
    outside = [r["arms"][primary] for r in rows if set(r["arms"][primary]["ids"]) - set(r["first"])]
    print("outside / complete / complete & exact", len(outside), sum(a["both"] for a in outside),
          sum(a["both"] * a["em"] for a in outside))
    if active:
        delta = [r["arms"][f"full{b}"]["probe_ms"] - r["arms"][primary]["probe_ms"] for r in active]
        print("probe faster vs full", sum(d > 0 for d in delta), "/", len(delta),
              "median paired ms saved", round(median(delta), 3))
    print("median CPU search + expansion (separate)", median((r["bm25_s"] + r["expand_s"]) * 1000 for r in rows))


def live_report(live, fresh):
    """Verify live search against all cached rankings and the exact timed subset."""
    from experiments.atlas.atlas_t_live import ORDER_SEED as LIVE_SEED, protocol

    split = live["args"].get("split", "fresh")
    indices, sample, methods = protocol(split)
    assert split == fresh["args"]["split"]
    assert live["model"] == fresh["model"] and live["index"] == fresh["index"]
    assert all(live["source"][k] == v for k, v in fresh["source"].items())
    assert live["rankings"] == [r["first"] for r in fresh["rows"]]
    assert [r["i"] for r in live["rows"]] == sample
    assert live["order_seed"] == LIVE_SEED
    rng = random.Random(LIVE_SEED)
    for _ in (51, 42):
        rng.sample(list(methods), len(methods))
    changed = Counter()
    exact = Counter()
    for row in live["rows"]:
        ref = fresh["rows"][row["i"] - indices.start]
        assert row["id"] == ref["id"]
        assert list(row["arms"]) == rng.sample(list(methods), len(methods))
        for method, name in methods.items():
            a, expected = row["arms"][method], ref["arms"][name]
            assert a["first"] == ref["first"]
            assert all(a[k] == expected[k] for k in ("ids", "tokens", "probe_tokens", "edges"))
            assert a["titles"] == [ref["pages"][str(i)][0] for i in expected["ids"]]
            assert a["pipeline_ms"] + 1e-5 >= a["retrieval_ms"] + a["ms"]
            changed[method] += a["response"] != expected["response"]
            exact[method] += metrics(a["response"], ref["answer"])[0]
    print(split, "live setup", {k: live[k] for k in ("setup_s", "build_s", "impacts_s", "weighted_terms",
                                                      "extra_array_bytes", "seconds", "peak_gb")})
    print("rankings matched", len(live["rankings"]), "response changes", dict(changed))
    for method in methods:
        values = [r["arms"][method] for r in live["rows"]]
        ms = [a["pipeline_ms"] for a in values]
        medians = {k: round(median(a[k] for a in values), 2)
                   for k in ("search_ms", "retrieval_ms", "ms", "pipeline_ms")}
        print(method, medians, "p90", round(float(np.percentile(ms, 90)), 2),
              "max", round(max(ms), 2), "under 1s", sum(t < 1000 for t in ms), "exact", exact[method])
    primary = methods["original"]
    diff = np.array([r["arms"]["original"]["pipeline_ms"] - r["arms"][primary]["pipeline_ms"]
                     for r in live["rows"]])
    boot = np.random.default_rng(20261230).choice(diff, (50_000, len(diff)))
    print("faster", int(sum(diff > 0)), "paired median ms saved", median(diff),
          "95% interval", np.percentile(np.median(boot, axis=1), [2.5, 97.5]))


def check_round(dev, fresh, anchor=None, live=None, anchor_live=None):
    earlier = read(ROOT / "s2p") + read(ROOT / "s2fresh")
    verify(dev, earlier)
    verify(fresh, earlier)
    assert fresh["args"]["budget"] == choose(dev)
    assert all(fresh[k] == dev[k] for k in ("source", "model", "torch", "gpu"))
    if anchor is not None:
        verify(anchor, earlier + fresh["rows"])
        assert anchor["index"]["offset_hash"] == fresh["index"]["offset_hash"]
        assert all(anchor[k] == fresh[k] for k in ("model", "torch", "gpu"))
        changed = {k for k, v in fresh["source"].items() if anchor["source"][k] != v}
        assert {Path(k).name for k in changed} <= {"atlas_t.py", "atlas_t_run.py"}
    if live is not None:
        live_report(live, fresh)
    if anchor_live is not None:
        assert anchor is not None
        live_report(anchor_live, anchor)


def check_probe(path, earlier):
    """Replay just S2 pair ranking on the optional large tprobe1 development dump."""
    totals = Counter()
    with gzip.open(path, "rt") as f:
        for i, line in zip(PILOT, f, strict=True):
            row = json.loads(line)
            x = row["item"]
            assert row["i"] == i and x["id"] == earlier[i]["id"]
            docs, links = ({int(k): v for k, v in x[name].items()} for name in ("docs", "links"))
            for top in ("8", "32"):
                pack = row[top]
                starts = {int(k): v for k, v in pack["starts"].items()}
                off = np.array(pack["offsets"])
                assert layout(len(off), pack["bounds"])[1] == pack["edges"]
                for mode in ("dense", "sparse"):
                    edges = mentions(links, starts, off, anchors=0)
                    signal = np.array(pack[mode]).sum(0)
                    ids = pair_plans(x["question"], docs, starts, edges, signal)[0]["guided2"]
                    totals[top, mode] += int(set(x["support"]).issubset(docs[j][0] for j in ids))
    print("S2 pairs on seen prompts", dict(totals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", type=Path, help="development, validation, then shared-first files")
    p.add_argument("--probe", type=Path)
    p.add_argument("--live", type=Path)
    p.add_argument("--anchor-live", type=Path)
    args = p.parse_args()
    if args.probe:
        check_probe(args.probe, read(ROOT / "s2p") + read(ROOT / "s2fresh"))
    runs = [load_run(path) for path in args.runs]
    if len(runs) > 3 or (args.live and len(runs) < 2) or (args.anchor_live and len(runs) < 3):
        p.error("supply the corresponding validation files before the live timings")
    if len(runs) >= 2:
        check_round(*runs, live=load_run(args.live) if args.live else None,
                    anchor_live=load_run(args.anchor_live) if args.anchor_live else None)
    elif runs:
        verify(runs[0], read(ROOT / "s2p") + read(ROOT / "s2fresh"))
    for run in runs:
        report(run)


if __name__ == "__main__":
    main()
