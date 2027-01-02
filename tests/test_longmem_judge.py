"""The official LongMemEval judge (experiments.search.longmem_judge), without calling it."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import sys
import threading

from experiments.search import longmem_judge as lj

KINDS = ("single-session-user", "single-session-assistant", "multi-session", "temporal-reasoning", "knowledge-update",
         "single-session-preference")


def test_the_prompts_are_the_authors_own():
    """The hash comes from `get_anscheck_prompt` in the authors' evaluate_qa.py at the commit the module names."""
    text = "".join(lj.prompt(k, "Q", "A", "R", x) for x in (False, True) for k in KINDS)
    assert hashlib.sha256(text.encode()).hexdigest() == "41f89d37cffecbd1d68d65160b24834b23c90823a93d39eba4d4e8666cb682ef"


def test_answers_are_put_in_as_they_are():
    x = lj.prompt("multi-session", "How {a}?", "{r} 5", "{q} {}", False)
    assert "Question: How {a}?\n\nCorrect Answer: {r} 5\n\nModel Response: {q} {}\n\nIs the model" in x


def test_a_batch_hides_the_method_and_marks_equal_answers_once():
    row = dict(qid="q1", type="multi-session", question="How many?", answer=5, abs=False, response="five")
    same, other = dict(row), dict(row, qid="q2", abs=True)
    stored, hand = lj.earlier(), lj.by_hand()
    assert {m for m, _, _ in stored} == {*lj.STAGE_H, *lj.STAGE_R}
    assert all(sum(m == x for m, _, _ in stored) in (90, 100) for x in (*lj.STAGE_H, *lj.STAGE_R))
    assert len(hand) > 900 and {g for *_, g in hand} == {0, 1}
    todo = lj.batch([row, same, other])
    extra = len({lj.key_of(r["qid"], x) for _, r, x in stored} | {lj.key_of(r["qid"], x) for r, x, _ in hand})
    assert len(todo) == extra + 2 and list(todo) != sorted(todo)
    assert "unanswerable" in todo[lj.key_of("q2", "five")] and "unanswerable" not in todo[lj.key_of("q1", "five")]
    assert not any(name in text for text in todo.values() for name in ("prf16k", "ec2k", "oracle_turn"))


def test_marking_continues_and_keeps_every_reply(tmp_path):
    todo, seen = {f"q{i}": "x" * (9 - i) for i in range(5)}, []

    def reply(messages):
        seen.append([len(m) for m in messages])
        return [dict(reply="Yes." if len(m) > 6 else "No", judge="j") for m in messages]

    out = tmp_path / "marks.json"
    lj.mark(todo, out, reply, 2, limit=3)
    marks = lj.mark(todo, out, reply, 2)
    assert seen == [[5, 6], [7], [8, 9]] and json.loads(out.read_text()) == marks
    assert [lj.yes(marks[f"q{i}"]) for i in range(5)] == [1, 1, 1, 0, 0]


def test_gpt_is_asked_with_the_authors_settings(tmp_path, monkeypatch):
    """A local server plays the judge and is busy once."""
    asked = []

    class Judge(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append((self.headers["Authorization"], body))
            busy = len(asked) == 1
            self.send_response(429 if busy else 200)
            self.end_headers()
            self.wfile.write(json.dumps({} if busy else dict(model=body["model"], choices=[dict(message=dict(content=" Yes. "))])).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Judge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(lj, "URL", f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    monkeypatch.setattr(lj.time, "sleep", lambda s: None)
    (tmp_path / "batch.json").write_text(json.dumps({"q1:a": "Is it?", "q2:b": "And this?"}))
    (tmp_path / "key").write_text("secret\n")
    monkeypatch.setattr(sys, "argv", ["judge", "--mark", str(tmp_path / "batch.json"), str(tmp_path / "marks.json"), "--key-file", str(tmp_path / "key")])
    lj.main()
    server.shutdown()
    text = (tmp_path / "marks.json").read_text()
    assert {k: m["reply"] for k, m in json.loads(text).items()} == {"q1:a": "Yes.", "q2:b": "Yes."} and "secret" not in text
    auth, body = asked[-1]
    assert len(asked) == 3 and auth == "Bearer secret"
    assert (body["model"], body["temperature"], body["max_tokens"], body["n"]) == ("gpt-4o-2024-08-06", 0, 10, 1)
