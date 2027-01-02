"""The official BABILong prompts and scorer (bigger_bird.eval.babilong_official), and the story finder."""
import hashlib

from bigger_bird.eval import babilong_official as bo
from bigger_bird.eval.babi_key_facts import key_facts, story


def test_the_prompts_are_the_authors_own():
    """The hash comes from `get_formatted_input` in the authors' prompts.py at the commit the module names."""
    text = "".join(bo.prompt(t, "C", "Q") for t in bo.TASKS)
    assert hashlib.sha256(text.encode()).hexdigest() == "8224b6d08af0deaa4dc6cea26fd5669569e4b0aa9de3415bdf07abfb4da90c14"
    assert bo.prompt("qa4", " a {b}\n", "What? ").endswith("<context>\na {b}\n</context>\n\nQuestion: What?")


def test_scoring_takes_the_first_sentence_and_one_place_only():
    ok = lambda out, task="qa1", gold="kitchen", q="Where is Mary? ": bo.correct(task, gold, out, q)
    assert ok("The most recent location of Mary is kitchen. Then the garden.") and ok("Kitchen")
    assert not ok("the kitchen or the garden") and not ok("garden") and not ok("")
    q = "Where was the apple before the garden? "
    assert ok("Before the garden the apple was in the kitchen.", "qa3", q=q)             # the question's own place does not count
    assert ok("Fred", "qa5", "Fred", "Who gave the apple to Mary?") and not ok("Fred or Bill", "qa5", "Fred", "Who gave the apple to Mary?")


def test_a_story_is_found_by_its_wording():
    parts = ["He went to the kitchen of the inn.\n", "Mary went back to the office.", " \"Ah!\" said he. ", "Mary took the apple there.",
             " Mary moved to the door. ", "Mary travelled to the garden.", " The garden is west of the river. ", "John went to the kitchen."]
    text = "".join(parts)
    found = [text[a:b] for a, b in story(text)]
    assert found == [parts[1], parts[3], parts[5], parts[7]]
    assert key_facts("qa2", found, "Where is the apple? ") == ("garden", [1, 2])
    assert [*map(len, map(story, ("The office is north of the kitchen.", "Bill handed the milk to Jeff.", "Ann took the milk.")))] == [1, 1, 0]
