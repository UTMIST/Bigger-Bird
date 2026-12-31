"""Export compact paired scores for Stages H/I/R without distributing the source documents.

Run python3 -m experiments.search.score_archive on the machine with the dated raw exports.
The resulting archive is sufficient for the benchmark explorer and the Stage U QA overlap check.
"""
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).parent / "results"
ARCHIVE = ROOT / "paired_scores_20261229.json.gz"
SIZES = {"f_bl128": 80, "f_bl1m": 80, "f_bl4m": 40, "f_ruler4m": 37,
         "f_ezoom1m": 80, "gem_bl1m": 40, "gem_bl128": 80, "f_lme": 90, "i_ruler4m": 37}


def question_hash(text):
    return sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def load(path=ARCHIVE):
    with gzip.open(path, "rt") as data:
        result = json.load(data)
    for key, size in SIZES.items():
        rows = result[key]
        if len(rows) != size or len({r["name"] for r in rows}) != size:
            raise ValueError(f"Missing or repeated examples in {key}")
    return result


def raw(directory):
    for path in sorted((directory / "q").glob("*.json")):
        yield json.loads(path.read_text())


def chat_scores(root, hybrid):
    """Join the recorded rubric decisions by question and response, including later manual grades."""
    h2 = root / "longmemeval_h2_20261210"
    key = json.loads((h2 / "grading_key.json").read_text())
    grades = json.loads((h2 / "grades.json").read_text())
    known = {(key[i]["qid"], key[i]["response"]): grade for i, grade in grades.items()}
    for path in (root / "longmemeval_h3_20261211/new_grades.json", hybrid / "lme_new_grades.json"):
        known.update({(qid, answer): score for qid, answer, score in json.loads(path.read_text())})
    previous = {r["qid"]: r for r in raw(h2)}
    union = {r["qid"]: r for r in raw(root / "longmemeval_h3_20261211")}
    for r in raw(hybrid / "f_lme"):
        qid = r["qid"]
        old = previous[qid]
        assert r["question"] == old["question"]
        reads = dict(old["reads"])
        reads.update({k: union[qid]["reads"][k] for k in ("uc2k", "uc2k_48", "u2k")})
        reads.update(r["arms"])
        scores = {k: {"score": known[qid, val["response"]]} for k, val in reads.items()}
        yield dict(name=r["name"], task=r["type"], arms=scores)


def build(root=ROOT):
    hybrid = root / "hybrid_20261229"
    data = {"f_lme": list(chat_scores(root, hybrid)), "i_ruler4m": []}
    for tag in SIZES.keys() - data.keys():
        data[tag] = [
            dict(name=r["name"], task=r["task"], question_hash=question_hash(r["question"]),
                 arms={k: {"score": a["score"], "seconds": a["seconds"]} for k, a in r["arms"].items()})
            for r in raw(hybrid / tag)
        ]
    for d in sorted((root / "ruler_20261211").glob("ruler_4m_?")):
        for r in raw(d):
            arms = {k: {"score": v["score"], "seconds": r["seconds_to_answer"][k]} for k, v in r["reads"].items()}
            data["i_ruler4m"].append(dict(name=f'{r["task"]}_{r["idx"]}', task=r["task"], arms=arms))
    data["qa_hashes"] = sorted({question_hash(r["question"]) for tag in ("r1_bl1m_ruler4m", "f_ruler4m")
                                for r in raw(hybrid / tag) if r["task"].startswith("qa_")})
    for tag, size in SIZES.items():
        assert len(data[tag]) == size and len({r["name"] for r in data[tag]}) == size, tag
    assert len(data["qa_hashes"]) == 8
    return data


if __name__ == "__main__":
    payload = json.dumps(build(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ARCHIVE.write_bytes(gzip.compress(payload, mtime=0))
    print({k: len(rows) for k, rows in load().items()})
