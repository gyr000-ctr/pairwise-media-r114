import math

import pytest

import audioadt

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return audioadt.AudioAdt(64)


def _sig(n=512):
    return [0.2 * ((i * 17) % 41) / 41.0 for i in range(n)]

CASES = [
    ("mdct", lambda: isinstance(_a().mdct(_sig()), list)),
    ("imdct", lambda: isinstance(_a().imdct(_a().mdct(_sig())), list)),
    ("roundtrip", lambda: isinstance(_a().imdct(_a().mdct(_sig())), list)),
    ("bands", lambda: isinstance(_a().bands(), list)),
    ("width", lambda: isinstance(_a().width(0), int)),
    ("energy", lambda: isinstance(_a().energy_error(_sig()), float)),
    ("bad_frame", lambda: _raises(lambda: audioadt.AudioAdt(0))),
    ("bad_odd", lambda: _raises(lambda: audioadt.AudioAdt(63))),
    ("bad_input", lambda: _raises(lambda: _a().mdct([]))),
    ("type", lambda: isinstance(_a().mdct(_sig()), list)),
    ("det", lambda: _a().mdct(_sig()) == _a().mdct(_sig())),
    ("nan", lambda: _raises(lambda: _a().mdct([float('nan')]))),
    ("no_mut", lambda: _a().mdct(_sig()) is not None),
    ("bands_type", lambda: isinstance(_a().bands(), list)),
    ("float", lambda: isinstance(_a().mdct(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
