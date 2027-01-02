"""The offline tables of Stage W (experiments.search.final_report) on made-up rows; CPU."""
import csv
import gzip
import json
import random

import pytest

from tests.test_reason_loop import no_gpu                                       # noqa: F401 (stubs the GPU for final_run)

from bigger_bird.eval import babilong_official as bo
from experiments.search import final_report as rep, final_run, longmem_judge as lj, reason_run as rr


def test_the_tables_want_what_the_run_asks():
    assert sorted(rep.wanted()) == sorted(rr.name_of(j) for j in final_run.questions()[len(final_run.REPEATED):])


def official(where, task, i, score, first=True, final=True, n=1000):
    return dict(name=rr.name_of(("official", where, task, i)), kind="official", where=where, task=task, idx=i, n=n, question=f"Where {task} {i}?",
                answer="garden", response="garden", score=float(score), first=[first], final=[final], seconds=2.0, steps=dict(index_s=1.5),
                peak_gb=10.0 + i / 100)


def others(flags):
    """Published scores in the stored form: the sister model right where `flags(task, i)`."""
    asked = {f"{w} {t}": rep.digest((f"Where {t} {i}?", "garden") for i in range(100)) for w in ("128k", "1M") for t in bo.TASKS}
    one = {t: "".join(str(int(flags(t, i))) for i in range(100)) for t in bo.TASKS}
    no = dict(one, qa2="-" * 10 + one["qa2"][10:])
    return dict(asked=asked, reordered=["x/other 1M qa1"], models={rep.SISTER: {"128k": one, "1M": one}, "x/other": {"1M": no}},
                table={"Search 8B": {"1M": 39}, "Short 8B": {"128k": 50}})


def test_babilong_is_compared_question_by_question(capsys):
    rows = [official("1M", t, i, i < 50, first=i < 90, final=i < 70) for t in bo.TASKS for i in range(100)]
    random.Random(1).shuffle(rows)
    out = rep.babilong(rows, others(lambda t, i: i < 30 or i == 99))["1M"]
    assert out["tasks"][rep.OURS] == [50.0] * 5 and out["tasks"][rep.SISTER] == [31.0] * 5
    assert out["paired"][:2] == (100, 5) and out["paired"][2] < 1e-20
    assert out["unseen"][:2] == (90, 5)                                         # stories 48 and 49 are left out
    text = capsys.readouterr().out
    assert "10/20/20/50" in text and "+19.0 points" in text and f"{100 * 48 / 76:.1f} against {100 * 31 / 76:.1f}" in text
    row = {x.split("  ")[0]: x for x in text.splitlines()}
    assert "100 / 5" in row[rep.SISTER] and "80 / 4" in row["x/other"]          # without the task in another order
    assert out["tasks"]["x/other"][1] == pytest.approx(100 * 21 / 90)           # ten refusals are left out
    assert "39.0" in row["Search 8B (rounded)"] and "Short 8B" not in text


def test_babilong_refuses_other_questions():
    rows = [official("128k", t, i, 1) for t in bo.TASKS for i in range(100)]
    rows[7]["answer"] = "office"
    with pytest.raises(AssertionError, match="not the published questions"):
        rep.babilong(rows, others(lambda t, i: True))


def test_published_answers_are_scored_by_question(tmp_path):
    def save(model, rows):
        f = tmp_path / model / "qa1_1M_instruction_yes.csv"
        f.parent.mkdir(parents=True)
        with f.open("w") as x:
            w = csv.DictWriter(x, ["target", "output", "question"])
            w.writeheader()
            w.writerows(dict(zip(("question", "target", "output"), r)) for r in rows)
    a, b = ("Where is Mary? ", "garden"), ("Where is John?", "office")
    save(rep.SISTER, [(*a, "Mary is in the garden."), (*b, "The garden.")])
    save("google/other", [(*b, "office"), (*a, "the kitchen or the garden")])                    # another order
    save("google/shy", [(*a, "Refused to answer"), (*b, "office")])
    x = rep.published(tmp_path)
    assert x["models"] == {rep.SISTER: {"1M": {"qa1": "10"}}, "google/other": {"1M": {"qa1": "10"}}, "google/shy": {"1M": {"qa1": "-1"}}}
    assert x["reordered"] == ["google/other 1M qa1"] and rep.score("-1") == 100 and rep.score("-10-0") == pytest.approx(100 / 3)
    assert x["asked"] == {"1M qa1": rep.digest([("Where is Mary?", "garden"), ("Where is John?", "office")])}
    save("google/wrong", [(*a, "garden"), ("Where is Ann?", "office", "office")])
    with pytest.raises(AssertionError, match="other questions"):
        rep.published(tmp_path)


def test_merging_finds_missing_and_repeated_answers(tmp_path):
    rows = [dict(official("1M", "qa1", i, 1), sel=[[0, 9]], pool=[[0, 9]], story=[[1, 2]]) for i in range(3)]
    old = dict(rows[0], name="babilong_1048576_qa2_48", kind="babilong", response="Lost.")
    head = dict(model="m", embed="e", gpu="g", torch="t", source={"a": "1"}, check={}, seconds=5.0, errors=[dict(name="longmem_s_longmem_1", error="x")])
    def part(k, head, rows):
        (tmp_path / f"part_{k}of2.json").write_text(json.dumps(head))
        (tmp_path / f"part_{k}of2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    part(0, head, [old, rows[2]])
    part(1, dict(head, errors=[dict(name=rows[1]["name"], error="y")]), rows[:2])                 # failed once, answered later
    run = rep.merge(tmp_path)
    assert [r["idx"] for r in run["rows"]] == [0, 1, 2] and len(run["missing"]) == 2017 and [e["error"] for e in run["errors"]] == ["x"]
    assert [r["name"] for r in run["repeated"]] == [old["name"]] and not {"sel", "pool", "story"} & set(run["rows"][0])
    assert rep.repeats(run["repeated"]) == [(old["name"], True)] and rep.repeats([dict(old, response="Kitchen.")]) == [(old["name"], False)]
    part(1, head, [rows[2]])
    with pytest.raises(AssertionError, match="ran twice"):
        rep.merge(tmp_path)
    part(1, dict(head, source={"a": "2"}), rows[:1])
    with pytest.raises(AssertionError, match="different code"):
        rep.merge(tmp_path)


def test_ruler_averages_tasks_and_adds_the_4m_run(capsys):
    row = lambda n, t, i, s: dict(kind="ruler", where=f"{n}/chunk_200x8", task=t, idx=i, score=s)
    rows = [row(n, t, i, 0.0 if t in ("cwe", "fwe") else 1.0) for n in (131072, 2097152) for t in rr.RULER for i in range(8)]
    rows.append(row("1048576/chunk_100x2"[:7], "vt", 0, 0.5))
    longest = [r for f in rep.STAGE_U for r in rep.read(f)["rows"]]
    out = rep.ruler(rows, longest)
    assert list(out) == ["131072", "1048576", "2097152", "4194304"]
    assert out["131072"] == pytest.approx(100 * 11 / 13) and out["4194304"] == pytest.approx(83.73, abs=0.01)
    text = capsys.readouterr().out.splitlines()
    assert "100.0" in text[-2] and "85-85" in text[-3] and "80-88" in text[-3]


def test_longmem_uses_the_judge_and_the_same_questions(capsys):
    old = lj.earlier()
    stored = {r["qid"]: r for _, r, _ in old}
    rows = [dict(kind="longmem", qid=q, type=r["type"], question=r["question"], answer=r["answer"], abs=r["abs"], response="ours " + q,
                 first=1.0, final=0.5) for q, r in stored.items()]
    rows += [dict(rows[0], qid="new1", response="a"), dict(rows[0], qid="new2_abs", abs=True, response="b")]
    full = {lj.key_of(r["qid"], x) for m, r, x in old if m == "dense"}         # other methods often gave the same answer
    marks = {k: dict(reply="Yes." if k in full else "No", judge="j") for m, r, x in old for k in [lj.key_of(r["qid"], x)]}
    marks |= {lj.key_of(r["qid"], r["response"]): dict(reply="no" if r["qid"] == "new1" else "yes", judge="j") for r in rows}
    out = rep.longmem(rows, marks)
    assert out["new"] == 50 and out["all"] == pytest.approx(100 * (len(rows) - 1) / len(rows))
    other = sum(lj.key_of(r["qid"], x) not in full for m, r, x in old if m == "prf16k_u2k")
    assert out["dense"] == (100, 100, 0, 0, 1) and 0 < other < 90 and out["prf16k_u2k"][1:4] == (100, other, 0)
    text = capsys.readouterr().out
    assert "not used by any earlier run (2)" in text and "first read 100.0%, in the final read 50.0%" in text


def test_the_judge_is_compared_with_the_grades_by_hand(capsys):
    hand = lj.by_hand()
    marks = {lj.key_of(r["qid"], x): dict(reply="yes" if g else "no") for r, x, g in hand}
    flip = [lj.key_of(r["qid"], x) for r, x, g in hand if g][:3]
    marks |= {k: dict(reply="No") for k in flip}
    assert rep.agreement(marks)["all"] == [len(hand) - 3, 0, 3]
    assert "unanswerable" in capsys.readouterr().out


def test_growth_counts_the_index(capsys):
    rows = [official("1M", "qa1", i, 1) for i in range(3)] + [dict(official("1M", "qa1", 0, 1), kind="ruler", where="262144/chunk_200x8", seconds=4.0)]
    assert rep.growth(rows) == {("BABILong", "1M"): 2.0, ("RULER", "256K"): 4.0}
    assert "10.0" in capsys.readouterr().out


def test_the_stored_published_scores():
    x = json.loads(rep.PUBLISHED.read_text())
    assert x["reordered"] == ["google/gemini-1.5-pro-002 1M qa1"] and x["table"] == rep.TABLE
    assert len(x["asked"]) == 15 and all(len(v) == 100 for m in x["models"].values() for t in m.values() for v in t.values())
    average = lambda m, l: sum(map(rep.score, x["models"][m][l].values())) / 5
    assert average(rep.SISTER, "128k") == pytest.approx(43.0) and average(rep.SISTER, "1M") == pytest.approx(22.8)
    # The averages in the table that the authors print (images/babilong_evals_all.png), for every model in both places.
    printed = {"google/gemini-1.5-pro-002": dict(zip(("128k", "512k", "1M"), (59, 51, 42))), **{m: {"128k": v} for m, v in {
        "Qwen/Qwen2.5-72B-Instruct": 58, "Qwen/Qwen2.5-7B-Instruct": 45, "meta-llama/Meta-Llama-3.1-70B-Instruct": 45,
        "meta-llama/Meta-Llama-3.1-8B-Instruct": 39, "openai/gpt-4-0125-preview": 36, "openai/gpt-4o-mini-2024-07-18": 43}.items()}}
    assert {m: {n: round(average(m, n)) for n in v} for m, v in printed.items()} == printed
