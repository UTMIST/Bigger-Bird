"""The sentences that decide each bAbI answer (bigger_bird.eval.babi_key_facts), replayed against the dataset's targets."""
import pytest

from bigger_bird.eval import babilong as bl
from bigger_bird.eval.babi_key_facts import key_facts


def test_an_item_moves_with_its_holder():
    story = ["Mary went to the office.", "Mary took the apple.", "John moved to the garden.", "Mary went to the hallway.",
             "Mary dropped the apple there.", "Mary went to the kitchen."]
    assert key_facts("qa2", story, "Where is the apple?") == ("hallway", [3, 4])
    assert key_facts("qa3", story, "Where was the apple before the hallway?") == ("office", [0, 1, 3])


def test_relations_read_both_ways():
    story = ["The office is north of the kitchen.", "The garden is west of the kitchen."]
    assert key_facts("qa4", story, "What is north of the kitchen?") == ("office", [0])
    assert key_facts("qa4", story, "What is the kitchen south of?") == ("office", [0])


def test_every_story_gives_the_dataset_answer():
    wrong = {}
    for task in ("qa1", "qa2", "qa3", "qa4", "qa5"):
        try:
            rows = bl._samples(task)
        except Exception as e:                              # no network and not in the cache
            pytest.skip(f"bAbI samples not available: {type(e).__name__}")
        for i, row in enumerate(rows):
            got, used = key_facts(task, bl.facts_of(task, i), row["question"])
            assert used
            if got != row["target"].strip():
                wrong[task, i] = got, row["target"].strip()
    # "What did Bill give to Mary?" after two gifts: the dataset names the first here and the last everywhere else
    assert list(wrong) == [("qa5", 33)]
