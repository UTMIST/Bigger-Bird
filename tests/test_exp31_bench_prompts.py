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
