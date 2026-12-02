"""audiorle 行为约束测试（题面各条约束的可测形式）。

注意：这是与 ``tests/test_core.py`` 并列的补充测试，不替换验收用例。
"""

import math

import pytest

import audiorle


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _blocks(n, period=64):
    return [0.0 if (i // period) % 2 == 0 else 0.25 for i in range(n)]


def test_lossless_roundtrip_exact():
    for sig in (_blocks(4096), [0.0], [1.0], [0.0, 0.0, 0.5, 1.5, -2.0],
                [0.3 * ((i * 17) % 41) / 41.0 for i in range(1000)]):
        assert audiorle.AudioRle().decode(audiorle.AudioRle().encode(sig)) == sig


def test_encode_returns_bytes():
    data = audiorle.AudioRle().encode(_blocks(128))
    assert isinstance(data, list) and data
    assert all(isinstance(b, int) and 0 <= b <= 255 for b in data)


def test_zeros_ratio_beats_per_sample_storage():
    rle = audiorle.AudioRle()
    ratio = rle.ratio([0.0] * 1024)
    assert isinstance(ratio, float) and ratio < 1.0


def test_ratio_not_worse_than_naive_token_header():
    """码长满足前缀约束时，编码应优于对每个游程用固定字节记录值+长度。"""
    rle = audiorle.AudioRle()
    sig = [round((i // 16) % 8 * 0.125, 3) for i in range(8192)]
    data = rle.encode(sig)
    n_runs = 1 + sum(1 for a, b in zip(sig, sig[1:]) if a != b)
    assert len(data) < n_runs * 2  # 每个游程平均不到 2 字节


def test_table_travels_with_stream():
    a = audiorle.AudioRle()
    sig = _blocks(1024)
    stream = a.encode(sig)
    # 换一个全新的实例（不共享任何状态）也必须能解码。
    fresh = audiorle.AudioRle()
    assert fresh.decode(stream) == sig
    # 解码后表被恢复，且满足前缀无歧义。
    assert fresh.table() == a.table()
    assert fresh.prefix_free() is True


def test_prefix_free_property():
    rle = audiorle.AudioRle()
    for sig in (_blocks(1024), [float(i % 5) for i in range(500)],
                [1.0] * 10):
        rle.encode(sig)
        table = rle.table()
        codes = [code for _, code in table]
        assert len(set(codes)) == len(codes)
        # 任意两码互不为前缀（单符号表的 0 长码除外）。
        if len(codes) > 1:
            ordered = sorted(codes)
            for first, second in zip(ordered, ordered[1:]):
                assert not second.startswith(first)
        assert rle.prefix_free() is True


def test_truncated_stream_is_detectable():
    rle = audiorle.AudioRle()
    stream = rle.encode(_blocks(512) + [0.1, 0.2, 0.3])
    for cut in range(len(stream)):
        assert _raises(lambda cut=cut: audiorle.AudioRle().decode(stream[:cut]))


def test_invalid_inputs_raise_valueerror():
    rle = audiorle.AudioRle()
    for bad in ([], [float("nan")], [float("inf")], [float("-inf")], None):
        assert _raises(lambda bad=bad: rle.encode(bad))


def test_deterministic_output():
    sig = _blocks(2048)
    assert audiorle.AudioRle().encode(sig) == audiorle.AudioRle().encode(sig)


def test_value_grouping_handles_large_alphabet():
    rle = audiorle.AudioRle()
    sig = [float(i) for i in range(10000)]
    data = rle.encode(sig)
    assert audiorle.AudioRle().decode(data) == sig
