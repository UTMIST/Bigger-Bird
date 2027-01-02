"""Stage X's arms (experiments.search.v3_middle) with a fake model and GPU; CPU."""
import numpy as np

from tests.test_reason_loop import Reader, book, item, no_gpu, probe                # noqa: F401 (stubs the GPU)

from experiments.search import reason_loop as rl, v3_middle as vm


def run(monkeypatch, wide=4000, pool=1500, read=300):
    monkeypatch.setattr(vm, "WIDE", wide)
    monkeypatch.setattr(rl, "POOL", pool)
    monkeypatch.setattr(rl, "READ", read)
    seen = []

    def watched(reader, ids, mode):
        seen.append((mode, len(ids), reader.tok.decode(ids)))
        return probe(reader, ids, mode)

    reader = Reader()
    it = item(reader.tok, book())
    reader.tok(vm.HINT)
    x = vm.Kept(reader, it, 20, watched, notes_arms=False)
    x.start()
    return x, it, seen


def test_two_step_narrowing(monkeypatch):
    x, it, seen = run(monkeypatch)
    frame, main = it.head + len(it.ids) - it.tail, x.arms["main"]["sel"]
    for name, (mode, hint) in vm.ARMS.items():
        del seen[:]
        s = vm.middle(x, name, mode, hint)
        assert [m for m, _, _ in seen] == [mode, "dense"]
        assert np.isin(s["sel"], s["pool"]).all() and np.isin(s["pool"], s["wide"]).all()
        assert len(s["sel"]) <= 300 + frame < len(s["pool"]) <= 1500 + frame < len(s["wide"]) <= 4000 + frame
        assert (vm.HINT in seen[0][2]) == hint and vm.HINT not in seen[1][2]        # the last read is Stage R's
        assert seen[0][1] == len(s["wide"]) + (len(x.tokens(vm.HINT)) + len(main) - frame if hint else 0)
        assert seen[0][2].endswith(x.reader.tok.decode(x.after))
        if hint:
            assert np.isin(main, s["pool"]).all()                                   # what `main` found stays available
        np.testing.assert_array_equal(x.arms[name]["sel"], s["sel"])


def test_main_is_stage_r(monkeypatch):
    x, it, _ = run(monkeypatch)
    y = rl.Loop(x.reader, it, 20, probe, notes_arms=False)
    y.start()
    np.testing.assert_array_equal(x.arms["main"]["sel"], y.arms["main"]["sel"])
    assert x.lists == y.archive.search(it.question)[0]


def test_questions_are_ones_already_used():
    from experiments.search.final_report import CHOSEN
    assert len(vm.JOBS) == 80 and {j[3] for j in vm.JOBS} <= set(CHOSEN)


def test_saved_result():
    from pathlib import Path
    right = vm.report(Path(vm.__file__).parent / "results/v3_middle.jsonl")
    assert {a: sum(x) for a, x in right.items()} == dict(main=48, v3=36, hint_v3=43, hint_full=41)
