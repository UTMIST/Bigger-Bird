"""eval_facts' drafter arm: drafter + gated suffix round (exp 31 HANDOFF 0000L) by default since 2026-12-20, --no-lsfx
= the drafter-only --ext arm, and the chat driver hands lsfx to FastSpecDecoder.generate together with ext=(k, D, 15,
0) (bench_honest's lsfx arm)."""
import pytest

pytest.importorskip("omegaconf")                 # eval_facts -> bigger_bird.eval.niah -> bigger_bird.eval.lra_llama


def test_drafter_arm_lsfx_on_and_off_cpu():
    from experiments.exp_21_kascade.eval_facts import drafter_arm
    assert drafter_arm("4,8,12,3") == ((4, 8, 12, 3), None)
    assert drafter_arm("4,8,12,3", "") == ((4, 8, 12, 3), None)
    assert drafter_arm("4,8,12,3", "6,5,2,3") == ((4, 8, 15, 0), (6, 5, 2, 3))
    assert drafter_arm("8,6,15,0", "6,5,2,3") == ((8, 6, 15, 0), (6, 5, 2, 3))
    with pytest.raises(ValueError):
        drafter_arm("4,8,12,3", "6,5,2")


def _spec(monkeypatch, argv):
    """eval_facts.main's parsed spec (stops at the prompt load)."""
    from experiments.exp_21_kascade import eval_facts

    class Stop(Exception):
        pass

    seen = {}

    def load_prompts(tok, a):
        seen["a"] = a
        raise Stop

    monkeypatch.setattr(eval_facts, "load_prompts", load_prompts)
    monkeypatch.setattr(eval_facts, "load_tok", lambda *x, **k: None)
    with pytest.raises(Stop):
        eval_facts.main(argv)
    return seen["a"]


def test_lsfx_is_the_default_with_a_drafter_cpu(monkeypatch):
    base = ["--arm", "turbo", "--decoder", "fastspec", "--gamma", "0", "--drafter", "ckpt"]
    assert _spec(monkeypatch, base).lsfx == "6,5,2,3"
    assert _spec(monkeypatch, base + ["--no-lsfx"]).lsfx == ""
    assert _spec(monkeypatch, base + ["--lsfx", "8,5,2,3"]).lsfx == "8,5,2,3"
    assert _spec(monkeypatch, ["--arm", "turbo", "--decoder", "fastspec", "--gamma", "0"]).lsfx is None


class _Dec:
    """Records generate()'s keyword arguments; emits a fixed answer."""
    def __init__(self):
        self.calls = []

    def feed(self, tok):
        self.first = tok

    def generate(self, max_tokens, eos, **kw):
        self.calls.append(kw)
        return [11, 12], {"accepted": [1], "seconds": 0.001, "rounds": 1, "emitted": 2}


@pytest.mark.parametrize("lsfx", [None, (6, 5, 2, 3)])
def test_fastspecchat_passes_lsfx_to_generate_cpu(lsfx):
    from experiments.exp_21_kascade.eval_facts import FastSpecChat
    dec = _Dec()
    ext = (4, 8, 15, 0) if lsfx else (4, 8, 12, 3)
    chat = FastSpecChat(dec, tok=None, eos={2}, gamma=0, ext=ext, lsfx=lsfx)
    assert chat.answer(7, 8) == [7, 11, 12]
    assert dec.calls == [{"graph": True, "ext": ext, "lsfx": lsfx}]
