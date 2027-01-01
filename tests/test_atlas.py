import numpy as np
import pytest

from experiments.atlas.atlas import metrics, prompt, routes
from experiments.atlas.atlas_index import Archive


class Tokenizer:
    # One token per character, so a link's token offsets can be verified exactly.
    def apply_chat_template(self, messages, **kwargs):
        return "<s>" + messages[0]["content"] + "</s>"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i+1) for i in range(len(text))]}


def archive():
    a = Archive()
    for i in range(12):
        text = "Ganymede. Twin Peaks then Jupiter." if i == 0 else "Ganymede."
        a.add("Orbit " + str(i), text, i+5)
    a.add("Twin", "Sibling", 9)
    a.add("Twin Peaks", "A fictional town.", 21)
    a.add("Jupiter", "A planet.", 6)
    a.finish()
    return a


def test_search():
    a = archive()
    assert a.search("Ganymede", 3) == [1, 2, 3]
    assert a.search("Ganymede", 14) == [*range(1,12), 0]
    assert a.search("NothingMatches") == []
    assert a.search("Orbit 3")[0] == 3
    assert a.offset[-1] == sum(range(5, 17)) + 36
    assert [i for _, _, i in a.links(0) if i >= 12] == [13, 14]


def test_route_alignment_and_controls(monkeypatch):
    import bigger_bird.runtime.model_config as mc
    monkeypatch.setattr(mc, "PROMPT_FORMAT", "chat")
    a = archive()
    q = "Which planet?"
    docs = dict(enumerate(a.docs))
    first = list(range(10))
    x, starts, off = prompt(Tokenizer(), q, docs, first, 1000)
    values = np.full(len(x), .01)
    target = "".join(map(chr, x)).index("Twin Peaks")
    values[target] = .5
    values["".join(map(chr, x)).index("Jupiter")] = .4
    neutral = np.full(len(x), .01)
    neutral[target] = .5
    links = {i: a.links(i) for i in first}
    plans, trace = routes(q, docs, links, starts, off, values, neutral)
    assert plans["raw"][5] == 13 and plans["contrast"][5] == 14
    assert plans["lexical"][5] == 14
    assert all(len(set(v)) == len(v) == 8 for k,v in plans.items() if k != "bm32")
    r = trace["raw"][0]
    assert "".join(map(chr, x[r["lo"]:r["hi"]])) == "Twin Peaks"
    cut, used, _ = prompt(Tokenizer(), q, docs, first, len(x)-1)
    assert list(used) == first[:-1] and len(cut) < len(x)
    assert "".join(map(chr, cut)).endswith(q + "</s>")


@pytest.mark.parametrize("pred,gold,out", [("The Cat.", "cat", (1, 1)), ("cat dog", "dog", (0, 2/3)),
                                              ("no more", "no", (0, 0)), ("no", "No", (1, 1))])
def test_metrics(pred, gold, out):
    assert metrics(pred, gold) == out


def test_batched_greedy_decode_pads_tuples():
    import torch
    from experiments.atlas.atlas import answer_batch

    class Model:
        device = "cpu"

        def generate(self, input_ids, attention_mask, **kw):
            assert input_ids.tolist() == [[0, 1], [1, 2]]
            assert attention_mask.tolist() == [[0, 1], [1, 1]]
            return torch.cat([input_ids, torch.tensor([[3], [4]])], dim=1)

    class Tok:
        pad_token_id = 0
        eos_token_id = 9

        def convert_tokens_to_ids(self, name):
            return 9

        def batch_decode(self, v, **kw):
            return [str(i.item()) for i in v]

    assert answer_batch(Model(), Tok(), [(1,), (1, 2)]) == ["3", "4"]


def test_adaptive_choice():
    from experiments.atlas.atlas_pair import pair_plans
    docs = {1:["Rook", "Mariner called Luna."], 2:["Mariner", "Lunar station."],
            3:["Luna", "City."], 4:["Term", "Other."]}
    starts = {1: 0, 2: 10, 4: 20}
    edges = [(1, 2, 0, 0, 7, 0, 1), (1, 3, 0, 15, 19, 1, 2)]
    plans, trace, named = pair_plans("Where is Rook?", docs, starts, edges, np.array([.01, .7]))
    assert named == [1] and plans["text2"] == [1, 2] and plans["guided2"] == [1, 3]
    assert trace["guided2"][0]["mention"] == "Luna"
    plans, trace, named = pair_plans("Did Term help Rook?", docs, starts, edges, None)
    assert named == plans["guided2"] == [1, 4] and not trace["guided2"]


def test_intervention_is_isolated():
    from experiments.atlas.atlas_intervention import edit
    item = {"answer":"1987", "docs":{0:["A","One"], 1:["B","Built in 1987.",20,30]}, "first":[0]}
    r = {"trace":{"guided2":[{"src":0,"dst":1}]},"arms":{"guided2":{"ids":[0,1]}}}
    new, changed, _, _ = edit(item, r)
    assert new == "1982" and changed[1][1] == "Built in 1982."
    assert item["docs"][1][1] == "Built in 1987."
    item["first"].append(1)
    assert edit(item, r) is None


def test_empty_and_nested_titles():
    from experiments.atlas.atlas_pair import named, pair_plans
    docs = {1: ["York", ""], 2: ["New York", ""], 3: ["Berlin (city)", ""]}
    assert named("New York and Berlin?", docs, docs) == [2, 3]
    plans, trace, explicit = pair_plans("Where?", docs, {}, [], None)
    assert plans == {"bm2": [], "guided2": [], "text2": []}
    assert not explicit and not trace["guided2"]


def test_paired_statistics():
    from experiments.atlas.atlas_report import paired
    assert paired([0, 1], [0, 1]) == (0, 0, 1)
    assert paired([1] * 6, [0] * 6) == (6, 0, 0.03125)
    with pytest.raises(ValueError):
        paired([1], [])


def test_neutral_probe(monkeypatch):
    import experiments.atlas.atlas_intervention as control
    import bigger_bird.runtime.model_config as mc

    monkeypatch.setattr(mc, "PROMPT_FORMAT", "chat")
    a = archive()
    item = {**a.retrieve("Orbit 0 planet"), "id": "sample", "question": "Orbit 0 planet"}

    def fake_probe(model, ids):
        text = "".join(map(chr, ids))
        assert text.endswith(control.NEUTRAL + "</s>") and "Orbit 0 planet" not in text
        score = np.zeros(len(ids))
        score[text.index("Jupiter.")] = 1.
        return score, 0.1

    monkeypatch.setattr(control, "probe", fake_probe)
    route = control.neutral_route(None, Tokenizer(), item)
    assert route["titles"] == ["Orbit 0", "Jupiter"]


def test_saved_round_and_replay():
    from pathlib import Path
    from experiments.atlas.atlas_report import check_round
    from experiments.atlas.atlas_demo import example, refresh

    rd = Path(__file__).resolve().parents[1] / "experiments/atlas"
    path = rd / "results" / "atlas_20261230"
    check_round(path)
    html = (rd / "atlas_demo.html").read_text()
    assert html == refresh(html, example(path))
