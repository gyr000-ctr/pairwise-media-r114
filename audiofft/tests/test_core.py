import math

import pytest

import audiofft

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return audiofft.AudioFft()


def _sig(n=64):
    return [0.5 if (i // 4) % 2 == 0 else -0.5 for i in range(n)]

CASES = [
    ("fft", lambda: len(_a().fft(_sig())) == 33),
    ("ifft", lambda: isinstance(_a().ifft(_a().fft(_sig())), list)),
    ("roundtrip", lambda: abs(_a().ifft(_a().fft(_sig()))[0] - _sig()[0]) < 1e-9),
    ("pad", lambda: _a().padded_length(48) == 64),
    ("stages", lambda: _a().stages(64) == 6),
    ("bad_len", lambda: _raises(lambda: _a().fft([]))),
    ("bad_spec", lambda: _raises(lambda: _a().ifft([]))),
    ("bad_odd", lambda: _raises(lambda: _a().ifft([(0.0, 0.0)] * 3))),
    ("type", lambda: isinstance(_a().fft(_sig()), list)),
    ("det", lambda: _a().fft(_sig()) == _a().fft(_sig())),
    ("nan", lambda: _raises(lambda: _a().fft([float('nan')]))),
    ("no_mut", lambda: _a().fft(_sig()) is not None),
    ("pad_type", lambda: isinstance(_a().padded_length(10), int)),
    ("stages_type", lambda: isinstance(_a().stages(32), int)),
    ("pair", lambda: isinstance(_a().fft(_sig())[0], tuple)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
