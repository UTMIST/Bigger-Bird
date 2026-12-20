"""Exp 31 bench prompt sets: the OOD question templates (bench_honest.OOD_TASKS) are outside the exp 33 drafter's
training template pools (data.GENERIC / SPECIFIC / FOLLOW), and the overlap check catches a training template."""
import pytest

from experiments.exp_31_fast_spec.bench_honest import OOD_TASKS, ood_check


def test_ood_templates_are_outside_the_drafter_training_pools_cpu():
    from experiments.exp_33_long_drafter import data as D
    ood_check()
    train = [t for t, _ in D.GENERIC + D.FOLLOW] + [t for v in D.SPECIFIC.values() for t, _ in v]
    assert not set(OOD_TASKS) & set(train) and len(set(OOD_TASKS)) == len(OOD_TASKS) == 6
    with pytest.raises(ValueError):
        ood_check(OOD_TASKS + [D.GENERIC[0][0]])


def test_short_prompt_sets_are_refused_cpu():
    """An offline node without the exp 33 source datasets built 1 of 6 documents per length (Rorqual, Dec 2026) and
    cached it; the bench then ran on a degraded set. check_six_docs refuses that."""
    from experiments.exp_31_fast_spec.bench_honest import check_six_docs
    from experiments.exp_33_long_drafter.data import EVAL2_LENGTHS
    check_six_docs({L: 6 for L in EVAL2_LENGTHS}, "full")
    with pytest.raises(RuntimeError, match="expected 6"):
        check_six_docs({L: (1 if L == 1048576 else 6) for L in EVAL2_LENGTHS}, "short")
    check_six_docs({1048576: 6}, "subset", [1048576])
    with pytest.raises(RuntimeError):
        check_six_docs({}, "empty", [1048576])
