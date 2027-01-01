import numpy as np
import pytest

from experiments.dual_memory import dual_memory as dm
from experiments.search import keyword as kw
from bigger_bird.eval import ruler_pieces as rp
from experiments.atlas.atlas_blocks import reference_mask


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def batch_decode(self, rows):
        return [self.decode(ids) for ids in rows]

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]


def prompt(body):
    pre, post = "example " * 10, "\nQuestion: Where is the lake?"
    ids = np.asarray(Tokenizer()(pre + body + post)["input_ids"])
    breaks = (ids == ord(".")).astype(int)
    head, tail = len(pre), len(pre + body)
    pieces = rp.cut(breaks, head, tail, 64)
    return dm.Prompt(ids, head, tail, post, breaks, pieces,
                     [Tokenizer().decode(ids[x:y]) for x, y in pieces])


def test_histogram_respects_frame_and_word_boundaries():
    tok = Tokenizer()
    item = prompt("1. gem...gem 2. deep-blue 3. lake. 4. Gem. 5. deep-blue\n")
    ids, info = dm.frequency_prompt(tok, item)
    counts = dict(info["top"])
    assert counts["gem"] == counts["deep-blue"] == 2 and counts["Gem"] == 1
    assert "example" not in counts and "Question" not in counts and counts["lake"] == 1
    np.testing.assert_array_equal(ids[:item.head], item.ids[:item.head])
    np.testing.assert_array_equal(ids[-len(item.ids) + item.tail:], item.ids[item.tail:])
    assert len(ids) <= dm.READ + item.head + len(item.ids) - item.tail


def test_router_cannot_see_body_or_answer_prefix():
    item = prompt("private_context " * 50)
    suffix = np.asarray(Tokenizer()("<|eot_id|>hidden_answer_prefix")["input_ids"])
    item.ids = np.concatenate((item.ids, suffix))
    text = dm.routing_prompt(Tokenizer(), item)
    assert "example" in text and "Where is the lake?" in text
    assert "private_context" not in text and "hidden_answer_prefix" not in text


def test_pack_shares_best_block_and_keeps_global_queries():
    sel = np.arange(31) * 3
    packed, bounds = dm.pack(sel, 2, 3, sel[16], block=7, rows=5)
    np.testing.assert_array_equal(np.sort(packed), sel)
    np.testing.assert_array_equal(packed[:2], sel[:2])
    np.testing.assert_array_equal(packed[2:9], sel[16:23])
    np.testing.assert_array_equal(packed[-5:], sel[-5:])
    assert bounds == [9, 16, 23, 26]
    mask = reference_mask(len(sel), bounds, "cpu").numpy()
    assert mask[22, :9].all() and not mask[22, 9:16].any()
    assert mask[-5, :-4].all() and not mask[-5, -4:].any()
    with pytest.raises(ValueError):
        dm.pack(sel, 2, 3, 5, rows=30)


def test_hop_discards_partial_overlap_and_words_used_before():
    index = kw.Index(["gate harbor", "harbor", "harbor", "gate"])
    spans = np.array([[2, 6], [6, 10], [10, 14], [14, 18]])
    # The high-attention head and suffix tokens are not text evidence.
    pos = np.array([0, 1, 3, 4, 19])
    signal = np.array([8.0, 8.0, 0.1, 0.2, 8.0])
    visited = np.array([0, 1, 3, 4, 7, 19])
    terms, new = dm.expand(index, spans, pos, signal, {"gate"}, visited)
    assert list(terms) == ["harbor"] and new.tolist() == [10, 11, 12, 13]
    assert not dm.expand(index, spans, pos, signal, set(terms) | {"gate"}, visited)[1].size
    assert not dm.expand(index, spans, pos, signal, {"gate"}, visited, budget=3)[1].size


class Reader:
    tok = Tokenizer()

    def __init__(self, route):
        self.route = route

    def read(self, ids, cap):
        s = self.tok.decode(ids)
        reply = self.route if cap == 6 else ("global" if "Exact word frequencies" in s else "local")
        return {"response": reply, "new_tokens": 1, "margin": [3.0]}, None

    def embedding_order(self, item):
        return np.arange(len(item.ps))

    def probe(self, ids, bounds, mode):
        return np.ones((2, len(ids)))

    def narrow(self, item, sel, *args):
        return sel, None, None


@pytest.mark.parametrize("route,expected", [("COUNT.", "global"), ("FIND", "local"), ("unknown", "local")])
def test_label_free_routing_and_counterfactuals(route, expected):
    item = prompt("The lake is near the harbor. " * 50)
    rec = dm.evaluate(Reader(route), item, 32, ["shared", "full", "r"])
    assert set(rec["arms"]) == set(dm.ARMS)
    assert rec["stop"] == "confident" and not rec["hops"]
    for name in dm.ARMS:
        assert rec["arms"][name]["response"] == (expected if name in dm.MEMORY else "local")
    assert rec["arms"]["shared"]["edges"] < rec["arms"]["full"]["edges"]
    assert (rec["memory"] is not None) == (route == "COUNT.")


@pytest.mark.parametrize("answers,stop,count", [(["A"], "stable", 1), (["B", "C"], "limit", 2)])
def test_loop_stops_and_uses_last_answer(monkeypatch, answers, stop, count):
    pos = np.arange(5)
    state = ({"response": "A", "min_gap": 0.2}, pos, pos, np.ones(5))
    choices = iter(answers)

    def expand(ix, spans, positions, signal, used, visited):
        new = len(visited)
        return {str(new): 1.0}, np.array([new])

    def step(reader, item, sel, anchor, cap, mode):
        assert mode == "sparse" and len(np.unique(sel)) == len(sel)
        return {"response": next(choices), "min_gap": 0.1}, sel, sel, np.ones(len(sel))

    monkeypatch.setattr(dm, "expand", expand)
    monkeypatch.setattr(dm, "read_selection", step)
    result, steps, reason = dm.loop(None, None, state, None, None, set(), 32)
    assert (reason, len(steps), result["response"]) == (stop, count, answers[-1])


def test_offline_audit_rejects_missing_rows_and_changed_grades():
    from experiments.dual_memory.stage_u_report import ROOT, audit, read

    run = read(ROOT / "smoke_frame.json.gz")
    audit(run)
    last = run["rows"].pop()
    with pytest.raises(AssertionError, match="incomplete"):
        audit(run)
    run["rows"].append(last)
    last["arms"]["combined"]["score"] = -1
    with pytest.raises(AssertionError):
        audit(run)


def test_equal_task_weight_even_if_prompt_counts_differ():
    from statistics import mean
    from experiments.dual_memory.stage_u_report import TASKS, task_means

    rows = [{"task": task, "arms": {"r": {"score": float(i == 0)}}} for i, task in enumerate(TASKS)]
    rows.extend([rows[0]] * 20)
    assert mean(task_means(rows, "r").values()) == pytest.approx(1 / len(TASKS))


def test_stage_u_validation_and_counter_diagnostics():
    from experiments.dual_memory.stage_u_report import diagnostics, load_validation, task_means
    from statistics import mean

    rows = load_validation()
    assert len(rows) == 104
    assert [100 * mean(task_means(rows, k).values()) for k in ("r", "combined", "r_mem")] == pytest.approx(
        [83.73, 92.07, 93.03], abs=0.005
    )
    stats = diagnostics(rows)
    assert stats["count_prompts"] == stats["top_matches"] == 16
    assert stats["count_full_credit"] == 15
    assert stats["count_word_score_mismatches"] == stats["find_score_changes"] == 0
    assert stats["count_question_templates"] == 2 and stats["phrase_agreement"] == len(rows)
    assert all(r["arms"]["r"]["score"] == r["arms"]["r_mem"]["score"]
               for r in rows if r["task"] not in ("fwe", "cwe"))


def test_audit_rejects_incorrect_stop_and_unsorted_count_table():
    from experiments.dual_memory.stage_u_report import ROOT, audit, read

    run = read(ROOT / "smoke_frame.json.gz")
    row = next(r for r in run["rows"] if r["memory"])
    original = row["stop"]
    row["stop"] = "stable" if original != "stable" else "limit"
    with pytest.raises(AssertionError, match="stopping rule"):
        audit(run)
    row["stop"] = original
    row["memory"]["top"].reverse()
    with pytest.raises(AssertionError):
        audit(run)


def test_post_hoc_full_control_uses_only_recorded_route_and_path():
    from experiments.dual_memory.stage_u_report import ROOT, add_full_control, read

    rows = read(ROOT / "smoke_frame.json.gz")["rows"]
    for before, after in zip(rows, add_full_control(rows), strict=True):
        assert "full_mem" not in before["arms"]
        control = after["arms"]["full_mem"]
        if before["decision"]["route"] == "COUNT":
            assert control == before["arms"]["r_mem"]
        else:
            full = before["arms"]["full"]
            assert control["response"] == full["response"]
            assert control["seconds"] == full["seconds"] + before["decision"]["seconds"]
