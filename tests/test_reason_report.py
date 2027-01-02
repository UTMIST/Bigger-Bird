"""The offline tables of Stage V (experiments.search.reason_report) on made-up rows; CPU."""
import gzip
import json

import pytest

from experiments.search import reason_report as rep, reason_run as rr


def row(job, main, loop, pool, sel):
    step = dict(pool=pool, sel=sel, query="q", fixed=[])
    arm = lambda score, x: dict(score=score, sel=x, seconds=1.0, response="r")
    return dict(name=rr.name_of(job), kind=job[0], where=job[1], task=job[2], idx=job[3], n=100, story=[[10, 11], [20, 21], [30, 31]],
                key=[0, 2], arms=dict(main=arm(main, sel), loop1=arm(loop, [[10, 40]]), story=arm(1, [[10, 40]]),
                                      story_notes=arm(1, [[10, 40]])),
                steps=dict(main=[step], v=[dict(step, pool=[[0, 50]])]))


def test_selections_become_deciding_sentences():
    r = rep.slim(row(rr.SETS["pilot"][0], 0, 1, [[5, 25]], [[10, 12], [30, 31]]))
    assert r["steps"]["main"][0]["pool"] == dict(tokens=20, key=[True, False], story=0.6667)
    assert r["arms"]["main"]["sel"] == dict(tokens=3, key=[True, False], story=0.3333)
    assert "story" not in r and r["arms"]["loop1"]["sel"]["key"] == [True, True]


def test_merge_checks_the_set_and_report_finds_what_stopped_a_question(tmp_path, capsys, monkeypatch):
    jobs = rr.SETS["pilot"][:4]
    monkeypatch.setitem(rr.SETS, "pilot", jobs)
    full, cut = [[0, 50]], [[10, 12]]
    rows = [row(jobs[0], 0, 1, cut, cut), row(jobs[1], 0, 1, full, cut), row(jobs[2], 0, 0, full, full), row(jobs[3], 1, 1, full, full)]
    head = dict(model="m", embed="e", gpu="g", torch="t", notes={"v": "note"}, check={}, seconds=5.0)
    for k in (0, 1):
        (tmp_path / f"part_{k}of2.json").write_text(json.dumps(dict(head, rows=rows[k::2])))
    run = rep.merge(tmp_path, "pilot")
    assert [r["name"] for r in run["rows"]] == [rr.name_of(j) for j in jobs] and not run["missing"]
    step = lambda r: r["steps"]["main"][0]
    assert rep.where_lost(run["rows"], "main", step) == [1, 1, 1, 1]
    with gzip.open(tmp_path / "x.json.gz", "wt") as f:
        json.dump(run, f)
    rep.report(run)
    text = capsys.readouterr().out
    assert "1 / 1 / 1 / 1" in text and "75.0" in text and "2/0 0.50" in text


def test_the_declared_rule():
    def rows(main, one, two, n=100):
        return [dict(arms={a: dict(score=float(i < k)) for a, k in (("main", main), ("loop1", one), ("loop2", two))}) for i in range(n)]
    assert rep.decide(rows(50, 52, 49)) == (pytest.approx(2), "loop1", "keep Stage R")
    assert rep.decide(rows(50, 53, 54)) == (pytest.approx(4), "loop1", "small confirmation run")
    assert rep.decide(rows(50, 52, 56)) == (pytest.approx(6), "loop2", "run Stage 2")
    assert rep.decide(rows(50, 40, 45))[2] == "keep Stage R"


def test_the_longbench_rule():
    def rows(main, one, two, n=100):
        return [dict(arms={a: dict(score=float(i < k)) for a, k in (("main", main), ("loop1", one), ("loop2", two))}) for i in range(n)]
    assert [rep.decide_longbench(rows(30, *x))[1] for x in ((34, 34), (35, 30), (30, 35), (36, 37), (36, 38), (38, 36), (20, 25))] == [
        None, "loop1", "loop2", "loop1", "loop2", "loop1", None]


def test_longbench_tables_keep_seen_questions_out_of_the_rule(capsys):
    say = lambda right: f"The correct answer is ({'A' if right else 'B'})."
    def row(i, *right):
        return dict(name=f"lbv2_lbv2_{i}", kind="lbv2", where="", task="lbv2", idx=i, n=100, arms={
            a: dict(score=float(r), response=say(r), seconds=k + 1.0) for k, (a, r) in enumerate(zip(("main", "loop1", "loop2"), right))})
    pilot = dict(rows=[row(i, 0, 0, 1) for i in range(30)])
    new = [row(4, 0, 0, 1), row(30, 0, 1, 1), row(31, 0, 0, 0), *(row(i, 0, i % 2, 0) for i in range(35, 39))]
    index = [dict(length="short" if i < 20 else "long", difficulty="hard", domain="x") for i in range(503)]
    rep.longbench(dict(set="longbench", rows=new, gpu="g", seconds=[1.0], missing=[], errors=[], index=index), pilot)
    text = capsys.readouterr().out
    assert "3 of 3 answers are the same" in text and "unseen (5)" in text and "all (36)" in text
    assert "run loop1 on the other final benchmarks" in text and "+40.0" in text and "  long (16)" in text

