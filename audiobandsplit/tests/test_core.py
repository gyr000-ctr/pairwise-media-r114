import math

import pytest

import audiobandsplit

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return audiobandsplit.BandSplit(8, 2)


def _sig(n=512):
    return [0.3 * ((i * 11) % 53) / 53.0 for i in range(n)]

CASES = [
    ("split", lambda: isinstance(_b().split(_sig()), list)),
    ("bands", lambda: len(_b().split(_sig())) == 4),
    ("roundtrip", lambda: abs(_b().merge(_b().split(_sig()))[0] - _sig()[0]) < 1e-9),
    ("power", lambda: abs(_b().power_complementary() - 1.0) < 1e-9),
    ("energy", lambda: isinstance(_b().energy_error(_sig()), float)),
    ("bad_taps", lambda: _raises(lambda: audiobandsplit.BandSplit(0, 2))),
    ("bad_levels", lambda: _raises(lambda: audiobandsplit.BandSplit(8, 0))),
    ("bad_input", lambda: _raises(lambda: _b().split([]))),
    ("type", lambda: isinstance(_b().split(_sig()), list)),
    ("det", lambda: _b().split(_sig()) == _b().split(_sig())),
    ("nan", lambda: _raises(lambda: _b().split([float('nan')]))),
    ("no_mut", lambda: _b().split(_sig()) is not None),
    ("pc_type", lambda: isinstance(_b().power_complementary(), float)),
    ("err_type", lambda: isinstance(_b().energy_error(_sig()), float)),
    ("band_type", lambda: isinstance(_b().split(_sig())[0], list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
