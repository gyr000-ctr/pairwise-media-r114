"""audiorle 题面硬约束的规范测试（与 test_core.py 冒烟用例、
test_behavior.py 行为用例互补）。

所有参照量（游程长度分布、香农熵、Kraft 不等式、耗时）都在测试内独立
按题面定义计算，不调用被测实现的私有编码逻辑；被测包只通过公开 API
``AudioRle`` 使用。仅依赖 pytest 与 Python 标准库。
"""

import ast
import math
import sys
import time
from collections import Counter

import pytest

import audiorle
from audiorle import (
    AudioRle,
    RleError,
    InvalidSamplesError,
    InvalidBitstreamError,
)


# ---------------------------------------------------------------------------
# 独立参照工具
# ---------------------------------------------------------------------------
def _blocks(n, period=64):
    return [0.0 if (i // period) % 2 == 0 else 0.25 for i in range(n)]


def _run_lengths(sig):
    out = []
    prev = sig[0]
    count = 1
    for value in sig[1:]:
        if value == prev:
            count += 1
        else:
            out.append(count)
            prev = value
            count = 1
    out.append(count)
    return out


def _shannon(counts, total):
    return -sum(
        (c / total) * math.log2(c / total)
        for c in counts.values()
        if c
    )


def _rich_run_signal(n_runs=40_000, seed=11):
    """游程长度取自一个富离散分布（H 约 3.2 bit/游程），值随游程轮换。"""
    import random
    rng = random.Random(seed)
    choices = [1, 1, 2, 2, 3, 4, 5, 8, 13, 21, 34, 64]
    out = []
    for k in range(n_runs):
        length = rng.choice(choices)
        out.extend([0.1 * (k % 3)] * length)
    return out


# ---------------------------------------------------------------------------
# 无损往返：逐样本完全一致（误差 0，远严于 1e-12）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sig", [
    [0.0],
    [1.0],
    [-1.0],
    [0.0, 0.0, 0.5, 1.5, -2.0],
    _blocks(4096),
    [0.3 * ((i * 17) % 41) / 41.0 for i in range(1000)],
    [float(i) for i in range(10_000)],
    [float(i % 5) for i in range(500)],
    [1.0] * 10,
    [round((i // 16) % 8 * 0.125, 3) for i in range(8192)],
    _rich_run_signal(2_000),
])
def test_lossless_roundtrip_exact(sig):
    rle = AudioRle()
    stream = rle.encode(sig)
    assert isinstance(stream, list) and stream
    assert all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255
               for b in stream)
    decoded = AudioRle().decode(stream)
    assert decoded == sig
    assert max(abs(a - b) for a, b in zip(decoded, sig)) <= 1e-12


def test_random_signals_exact_roundtrip():
    import random
    rng = random.Random(20261203)
    for trial in range(60):
        n = rng.randint(1, 500)
        kind = trial % 4
        if kind == 0:
            sig = [rng.choice([0.0, 1.0, -1.0, 0.25, 0.125]) for _ in range(n)]
        elif kind == 1:
            sig = [float(rng.randint(-5, 5)) for _ in range(n)]
        elif kind == 2:
            sig = [round(rng.gauss(0, 1), rng.choice([0, 1, 2])) for _ in range(n)]
        else:
            sig = [rng.random() for _ in range(n)]
        stream = AudioRle().encode(sig)
        assert AudioRle().decode(stream) == sig


# ---------------------------------------------------------------------------
# 码表随流存储 + 前缀无歧义（独立按码串 / Kraft 复核）
# ---------------------------------------------------------------------------
def test_table_is_independently_prefix_free():
    sig = _rich_run_signal(4_000)
    rle = AudioRle()
    stream = rle.encode(sig)
    table = rle.table()
    assert isinstance(table, list) and table
    codes = [code for _symbol, code in table]
    # 码串唯一、只含 0/1
    assert all(isinstance(c, str) and set(c) <= {"0", "1"} for c in codes)
    assert len(set(codes)) == len(codes)
    # 任意两码互不为前缀（字典序相邻即可判定）
    ordered = sorted(codes)
    for first, second in zip(ordered, ordered[1:]):
        assert not second.startswith(first), (first, second)
    # Kraft 不等式（按真实码长，0 长码仅单符号表可能出现）
    lengths = [len(c) for c in codes]
    max_len = max(lengths)
    kraft = sum(1 << (max_len - length) for length in lengths if length > 0)
    assert kraft <= (1 << max_len)
    assert rle.prefix_free() is True
    # 全新实例仅凭流即可解码并恢复同一张表
    fresh = AudioRle()
    assert fresh.decode(stream) == sig
    assert fresh.table() == rle.table()
    assert fresh.prefix_free() is True


def test_fresh_instance_table_empty_and_prefix_free():
    rle = AudioRle()
    assert rle.table() == []
    assert rle.prefix_free() is True


# ---------------------------------------------------------------------------
# 压缩率 vs 香农熵下界：差距 <= 20%
# ---------------------------------------------------------------------------
def test_run_length_huffman_within_20pct_of_shannon():
    sig = _rich_run_signal(40_000)
    n_runs = len(_run_lengths(sig))
    counts = Counter(_run_lengths(sig))
    h_rl = _shannon(counts, n_runs)
    assert h_rl > 2.0  # 该夹具确有丰富的游程长度分布
    rle = AudioRle()
    rle.encode(sig)
    code_of = dict(rle.table())
    # 实际加权平均码长（霍夫曼码），与香农下界比较
    avg_len = sum(counts[symbol] * len(code_of[symbol])
                  for symbol in counts) / n_runs
    gap = (avg_len - h_rl) / h_rl
    assert gap <= 0.20, f"Huffman run-length gap {gap*100:.2f}% > 20%"


def test_whole_stream_within_20pct_of_joint_token_entropy():
    sig = _rich_run_signal(40_000)
    n_runs = len(_run_lengths(sig))
    # 独立计算 (值, 游程长度) 联合令牌熵
    pairs = []
    prev = sig[0]
    count = 1
    for value in sig[1:]:
        if value == prev:
            count += 1
        else:
            pairs.append((prev, count))
            prev = value
            count = 1
    pairs.append((prev, count))
    h_joint = _shannon(Counter(pairs), n_runs)
    stream = AudioRle().encode(sig)
    actual_bits_per_run = len(stream) * 8.0 / n_runs
    gap = (actual_bits_per_run - h_joint) / h_joint
    assert gap <= 0.20, f"stream vs joint entropy gap {gap*100:.2f}% > 20%"


def test_zero_input_ratio_beats_raw_storage():
    rle = AudioRle()
    ratio = rle.ratio([0.0] * 1024)
    assert isinstance(ratio, float)
    assert 0.0 < ratio < 1.0
    # 远优于 float64 逐样本存储（约 1/400）
    assert ratio < 0.01
    assert rle.ratio([0.0] * 1_000_000) < 1e-3


def test_ratio_is_float_and_deterministic():
    sig = _blocks(2048)
    rle = AudioRle()
    r1 = rle.ratio(sig)
    r2 = AudioRle().ratio(sig)
    assert isinstance(r1, float) and isinstance(r2, float)
    assert r1 == r2


# ---------------------------------------------------------------------------
# 性能：100 万样本 <= 800 ms（题面标准夹具：周期 64 的双电平音频块）
# ---------------------------------------------------------------------------
def test_1m_blocks_encode_decode_under_800ms():
    n = 1_000_000
    sig = _blocks(n)
    rle = AudioRle()
    t0 = time.perf_counter()
    stream = rle.encode(sig)
    encode_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    decoded = AudioRle().decode(stream)
    decode_ms = (time.perf_counter() - t0) * 1000.0
    assert len(decoded) == n and decoded == sig
    assert encode_ms < 800.0, f"encode {encode_ms:.1f} ms > 800"
    assert decode_ms < 800.0, f"decode {decode_ms:.1f} ms > 800"


def test_1m_rich_run_signal_encode_under_800ms():
    # 更“硬”的音频式信号：游程长度多变、约 3 个值。
    sig = [(i // (1 + i % 50)) % 3 * 0.1 for i in range(1_000_000)]
    t0 = time.perf_counter()
    stream = AudioRle().encode(sig)
    encode_ms = (time.perf_counter() - t0) * 1000.0
    assert AudioRle().decode(stream) == sig
    assert encode_ms < 800.0, f"encode {encode_ms:.1f} ms > 800"


# ---------------------------------------------------------------------------
# 非法比特流（截断）：每个前缀都可区分报错，且为 ValueError 体系
# ---------------------------------------------------------------------------
def test_truncated_stream_every_prefix_raises():
    sig = _blocks(512) + [0.1, 0.2, 0.3]  # 与行为测试相同的题面夹具
    stream = AudioRle().encode(sig)
    for cut in range(len(stream)):
        with pytest.raises(ValueError):
            AudioRle().decode(stream[:cut])


@pytest.mark.parametrize("bad", [[], b"", None, [256], ["not-a-byte"], [1, 2, 3]])
def test_invalid_bitstreams_raise_value_error(bad):
    with pytest.raises(ValueError):
        AudioRle().decode(bad)


@pytest.mark.parametrize("bad", [[], [float("nan")], [float("inf")],
                                [float("-inf")], None])
def test_invalid_samples_raise_distinct_error(bad):
    with pytest.raises(InvalidSamplesError):
        AudioRle().encode(bad)
    assert issubclass(InvalidSamplesError, ValueError)
    assert issubclass(InvalidBitstreamError, ValueError)
    assert issubclass(RleError, ValueError)
    assert InvalidSamplesError is not InvalidBitstreamError


def test_truncation_raises_specific_bitstream_error():
    stream = AudioRle().encode(_blocks(256))
    with pytest.raises(InvalidBitstreamError):
        AudioRle().decode(stream[: len(stream) // 2])
    with pytest.raises(InvalidBitstreamError):
        AudioRle().decode([])


# ---------------------------------------------------------------------------
# 确定性 / 无副作用 / 逐比特列表兼容
# ---------------------------------------------------------------------------
def test_deterministic_and_input_not_mutated():
    sig = _blocks(2048)
    snapshot = sig[:]
    r1 = AudioRle().encode(sig)
    r2 = AudioRle().encode(sig)
    assert r1 == r2
    assert sig == snapshot


def test_pure_bit_list_is_accepted():
    sig = _blocks(256)
    stream = AudioRle().encode(sig)
    bits = [(byte >> k) & 1 for byte in stream for k in range(7, -1, -1)]
    assert AudioRle().decode(bits) == sig


# ---------------------------------------------------------------------------
# 仅使用 Python 标准库（AST 检查导入模块）
# ---------------------------------------------------------------------------
def test_core_uses_only_standard_library():
    source_path = audiorle.core.__file__
    tree = ast.parse(open(source_path, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    third_party = imported - set(sys.stdlib_module_names) - {"audiorle"}
    assert not third_party, f"non-standard-library imports: {third_party}"
