import re

import pytest

from bigger_bird.eval.babilong import question_after


def prompt(book):
    return (f"Read the text.\n\n<context>\n{book}\n</context>\n\nQuestion: Where is the apple?\n"
            "Answer with a single word.")


def test_question_after_skips_a_question_in_the_book():
    book = ('Mary went to the kitchen. "Question: Can the people of a Territory exclude it?" he said. '
            "John took the apple there. " * 50)
    text = prompt(book)
    # the old search over the whole prompt returned the book from its "Question: " to the end of the context
    assert len(re.search(r"Question: (.*)\n", text).group(1)) > 1000
    assert question_after(text[text.index("\n</context>"):]) == "Where is the apple?"


def test_question_after_rejects_a_long_match():
    with pytest.raises(ValueError):
        question_after("Question: " + "x" * 600 + "\n")
