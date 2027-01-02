"""Which sentences of a bAbI story decide its answer. Diagnosis only: no method may use this to select text.

A BABILong story has up to ~60 sentences and most do not matter for the question. `key_facts` replays the story, keeps
the sentences the answer follows from, and returns the answer they give. That answer equals the dataset's target in 499 of
the 500 stories (tests/test_babi_key_facts.py), so the labels rest on the same rules as the data. The exception is qa5
story 33: after two gifts the dataset names the first, while in its 26 other questions of that kind it names the last.
"""
import re

MOVE = re.compile(r"^(\w+) (?:went back|went|travelled|journeyed|moved) to the (\w+)\.$")
TAKE = re.compile(r"^(\w+) (?:got|grabbed|took|picked up) the (\w+)(?: there)?\.$")
DROP = re.compile(r"^(\w+) (?:discarded|dropped|left|put down) the (\w+)(?: there)?\.$")
GIVE = re.compile(r"^(\w+) (?:gave|handed|passed) the (\w+) to (\w+)\.$")
SIDE = re.compile(r"^The (\w+) is (north|south|east|west) of the (\w+)\.$")
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
_WHO, _WHERE, _WHAT = ("(?:Mary|John|Sandra|Daniel|Bill|Fred|Jeff)", "(?:bathroom|bedroom|garden|hallway|kitchen|office)",
                       "(?:apple|football|milk)")
STORY = re.compile(rf"{_WHO} (?:went back|went|travelled|journeyed|moved) to the {_WHERE}\.|"
                   rf"{_WHO} (?:got|grabbed|took|picked up|discarded|dropped|left|put down) the {_WHAT}(?: there)?\.|"
                   rf"{_WHO} (?:gave|handed|passed) the {_WHAT} to {_WHO}\.|"
                   rf"The {_WHERE} is (?:north|south|east|west) of the {_WHERE}\.")
ASK = {
    "qa1": re.compile(r"^Where is (\w+)\?$"),
    "qa2": re.compile(r"^Where is the (\w+)\?$"),
    "qa3": re.compile(r"^Where was the (\w+) before the (\w+)\?$"),
}


def story(text):
    """[(start, end)]: where the story's sentences are in a BABILong text, by their fixed wording. The official files do not
    say, and at some lengths qa3 and qa5 tell another story than the short version of the same question."""
    return [m.span() for m in STORY.finditer(text)]


def _path(facts, item):
    """Where `item` has been, in order: [(place, sentence numbers that put it there)]. Places before anyone is known to
    have moved are left out, as the story does not say them."""
    at, came, holder, took, out = {}, {}, None, None, []
    for i, s in enumerate(facts):
        if m := MOVE.match(s):
            who, place = m.groups()
            at[who], came[who] = place, i
            if who == holder:
                out.append((place, {took, i}))
        elif (m := TAKE.match(s)) and m[2] == item:
            holder, took = m[1], i
            if holder in at:
                out.append((at[holder], {i, came[holder]}))
        elif (m := DROP.match(s)) and m[2] == item:
            if m[1] in at:
                out.append((at[m[1]], {i, came[m[1]]}))
            holder = None
    return out


def key_facts(task, facts, question):
    """(answer, sorted numbers of the sentences in `facts` that decide it)."""
    q = question.strip()
    if task == "qa1":
        who = ASK[task].match(q)[1]
        i, m = [(i, m) for i, s in enumerate(facts) if (m := MOVE.match(s)) and m[1] == who][-1]
        return m[2], [i]
    if task == "qa2":
        place, used = _path(facts, ASK[task].match(q)[1])[-1]
        return place, sorted(used)
    if task == "qa3":
        item, then = ASK[task].match(q).groups()
        steps = _path(facts, item)
        path = [p for k, p in enumerate(steps) if not k or p[0] != steps[k - 1][0]]
        last = max(k for k in range(1, len(path)) if path[k][0] == then)
        return path[last - 1][0], sorted(path[last - 1][1] | path[last][1])
    if task == "qa4":
        a, b = re.match(r"^What is (.*) of(?: the (\w+))?\?$", q).groups()
        for i, s in enumerate(facts):
            x, side, y = SIDE.match(s).groups()
            for x, side, y in ((x, side, y), (y, OPPOSITE[side], x)):
                if b and (side, y) == (a, b):                   # "What is north of the office?"
                    return x, [i]
                if not b and a == f"the {x} {side}":            # "What is the office north of?"
                    return y, [i]
        raise ValueError(f"no relation answers {q!r}")
    if task == "qa5":
        gives = [(i, *m.groups()) for i, s in enumerate(facts) if (m := GIVE.match(s))]
        rules = [(r"^What did (\w+) give to (\w+)\?$", lambda g, x: (g[1], g[3]) == x, 2),
                 (r"^Who did (\w+) give the (\w+) to\?$", lambda g, x: (g[1], g[2]) == x, 3),
                 (r"^Who gave the (\w+) to (\w+)\?$", lambda g, x: (g[2], g[3]) == x, 1),
                 (r"^Who gave the (\w+)\?$", lambda g, x: (g[2],) == x, 1),
                 (r"^Who received the (\w+)\?$", lambda g, x: (g[2],) == x, 3)]
        for pattern, fits, slot in rules:
            if m := re.match(pattern, q):
                g = [g for g in gives if fits(g, m.groups())][-1]
                return g[slot], [g[0]]
    raise ValueError(f"{task}: {q!r}")
