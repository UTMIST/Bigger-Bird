"""Stage L (experiments.search.qsink): the question is inserted right after the first user header, and the sink covers it."""
import sys
import types

import numpy as np
import pytest

for name in ("bigger_bird.kernels.bigger_bird_decode", "bigger_bird.kernels.bigger_bird_route", "bigger_bird.kernels.turbo_decode"):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            setattr(stub, name.split(".")[-1], None)
            sys.modules[name] = stub

from experiments.search.qsink import find, sink_for, with_question   # noqa: E402


def test_find():
    ids = np.array([1, 2, 3, 2, 3, 4])
    assert find(ids, [2, 3]) == 1
    assert find(ids, [3, 4]) == 4
    assert find(ids, [4, 5]) == -1
    assert find(ids, [9]) == -1


def test_with_question():
    hdr = [7, 8, 9]
    ids = np.array([0, 5, 7, 8, 9, 10, 11, 7, 8, 9, 12], dtype=np.int64)
    out, at = with_question(ids, hdr, [100, 101])
    assert at == 5                                      # right after the first header only
    assert out.tolist() == [0, 5, 7, 8, 9, 100, 101, 10, 11, 7, 8, 9, 12]
    assert out.dtype == ids.dtype
    with pytest.raises(ValueError):
        with_question(np.array([1, 2, 3]), hdr, [100])


def test_sink_for():
    assert sink_for(10) == 64
    assert sink_for(64) == 64
    assert sink_for(65) == 128
    assert sink_for(200, base=256) == 256
