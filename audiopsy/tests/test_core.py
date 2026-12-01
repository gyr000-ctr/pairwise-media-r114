import math

import pytest

import audiopsy

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return audiopsy.AudioPsy(32)


def _spec(n=32):
    return [1.0 if i % 8 == 0 else 0.01 for i in range(n)]

CASES = [
    ("masking", lambda: isinstance(_p().masking(_spec()), list)),
    ("smr", lambda: isinstance(_p().smr(_spec()), list)),
    ("nonneg", lambda: all(v >= 0.0 for v in _p().smr(_spec()))),
    ("abs_thr", lambda: isinstance(_p().absolute_threshold(0), float)),
    ("spread", lambda: isinstance(_p().spread_matrix(), list)),
    ("row_sum", lambda: abs(sum(_p().spread_matrix()[0]) - 1.0) < 1e-12),
    ("bad_bins", lambda: _raises(lambda: audiopsy.AudioPsy(0))),
    ("bad_spec", lambda: _raises(lambda: _p().masking([]))),
    ("bad_len", lambda: _raises(lambda: _p().masking([0.1]))),
    ("type", lambda: isinstance(_p().masking(_spec()), list)),
    ("det", lambda: _p().masking(_spec()) == _p().masking(_spec())),
    ("nan", lambda: _raises(lambda: _p().masking([float('nan')] * 32))),
    ("no_mut", lambda: _p().smr(_spec()) is not None),
    ("smr_type", lambda: isinstance(_p().smr(_spec()), list)),
    ("thr_type", lambda: isinstance(_p().absolute_threshold(1), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
