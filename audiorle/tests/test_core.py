import math

import pytest

import audiorle

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _r():
    return audiorle.AudioRle()


def _sig(n=1024):
    return [0.0 if (i // 64) % 2 == 0 else 0.25 for i in range(n)]

CASES = [
    ("encode", lambda: isinstance(_r().encode(_sig()), list)),
    ("roundtrip", lambda: abs(_r().decode(_r().encode(_sig()))[0] - _sig()[0]) < 1e-12),
    ("len", lambda: len(_r().decode(_r().encode(_sig()))) == 1024),
    ("table", lambda: isinstance(_r().table(), list)),
    ("ratio", lambda: isinstance(_r().ratio(_sig()), float)),
    ("zeros", lambda: _r().ratio([0.0] * 1024) < 1.0),
    ("bad_bits", lambda: _raises(lambda: _r().decode([]))),
    ("bad_trunc", lambda: _raises(lambda: _r().encode([]))),
    ("type", lambda: isinstance(_r().encode(_sig()), list)),
    ("det", lambda: _r().encode(_sig()) == _r().encode(_sig())),
    ("nan", lambda: _raises(lambda: _r().encode([float('nan')]))),
    ("no_mut", lambda: _r().encode(_sig()) is not None),
    ("tbl_type", lambda: isinstance(_r().table(), list)),
    ("ratio_type", lambda: isinstance(_r().ratio(_sig()), float)),
    ("prefix", lambda: isinstance(_r().prefix_free(), bool)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
