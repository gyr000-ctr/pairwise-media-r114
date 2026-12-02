"""audioadt 题面硬约束的独立规范测试。

与 ``test_core.py`` 的 15 项冒烟用例互补：本文件的参照量（MDCT/IMDCT 直接
定义式、临界带边缘、能量划分、重叠率、耗时）全部在测试内按题面定义独立重写，
只通过公开 API ``audioadt.AudioAdt`` 使用被测实现，不调用被测模块的私有
参照函数。仅依赖 pytest 与 Python 标准库。
"""

import ast
import math
import sys
import time
from pathlib import Path

import pytest

import audioadt
from audioadt import (
    AudioAdt,
    AudioAdtError,
    FrameLengthError,
    InvalidSamplesError,
    InvalidSpectrumError,
    SpectrumLengthError,
    CRITICAL_BAND_COUNT,
    CRITICAL_BAND_EDGES_HZ,
)


# ---------------------------------------------------------------------------
# 独立参照工具（按题面 MDCT 直接定义式重写）
# ---------------------------------------------------------------------------

def _lcg(n, seed=20261203):
    out = []
    x = seed & 0x7FFFFFFF
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append((x / 0x7FFFFFFF) * 2.0 - 1.0)
    return out


def _smoke_sig(n=512):
    return [0.2 * ((i * 17) % 41) / 41.0 for i in range(n)]


def _ref_mdct_windowed(x, n_bins):
    """正交归一化 + 正弦窗 MDCT 的朴素直接定义（O(N^2)）。"""
    N = n_bins
    L = 2 * N
    scale = math.sqrt(2.0 / N)
    out = []
    for k in range(N):
        acc = 0.0
        for n in range(L):
            wn = math.sin(math.pi * (n + 0.5) / (2.0 * N))
            ang = math.pi / N * (n + (N + 1) / 2.0) * (k + 0.5)
            acc += x[n] * wn * math.cos(ang)
        out.append(scale * acc)
    return out


def _ref_imdct_transpose(spectrum, n_bins):
    """IMDCT 直接定义（MDCT 矩阵转置）。"""
    N = n_bins
    L = 2 * N
    scale = math.sqrt(2.0 / N)
    out = []
    for n in range(L):
        acc = 0.0
        for k in range(N):
            ang = math.pi / N * (n + (N + 1) / 2.0) * (k + 0.5)
            acc += spectrum[k] * math.cos(ang)
        out.append(scale * acc)
    return out


# ---------------------------------------------------------------------------
# 1) MDCT 与直接定义式 <= 1e-9（实际 ~1e-13），IMDCT 同理
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 32, 64, 128, 256])
def test_mdct_matches_direct_definition(n):
    adt = AudioAdt(n)
    x = _lcg(2 * n, seed=n + 1)
    got = adt.mdct(x)
    assert isinstance(got, list) and len(got) == n
    assert all(isinstance(v, float) and math.isfinite(v) for v in got)
    ref = _ref_mdct_windowed(x, n)
    err = max(abs(a - b) for a, b in zip(got, ref))
    assert err <= 1e-9, f"N={n} MDCT vs direct max err={err:.3e}"


@pytest.mark.parametrize("n", [4, 8, 16, 64, 128])
def test_imdct_matches_direct_transpose(n):
    adt = AudioAdt(n)
    x = _lcg(2 * n, seed=n + 7)
    spec = adt.mdct(x)
    got = adt.imdct(spec)
    assert len(got) == 2 * n
    ref = _ref_imdct_transpose(spec, n)
    err = max(abs(a - b) for a, b in zip(got, ref))
    assert err <= 1e-9, f"N={n} IMDCT vs direct max err={err:.3e}"


def test_mdct_deterministic_and_no_mutation():
    adt = AudioAdt(64)
    sig = _smoke_sig(512)
    snapshot = sig[:]
    r1 = adt.mdct(sig)
    r2 = adt.mdct(sig)
    assert r1 == r2
    assert sig == snapshot
    assert adt.mdct(sig) is not r1  # 每次返回新列表


def test_mdct_accepts_multiple_frames_and_odd_length_tail():
    adt = AudioAdt(8)  # 窗长 16
    x = _lcg(40, seed=3)  # 40 = 2*16 + 8 残块
    spec = adt.mdct(x)
    assert len(spec) == math.ceil(40 / 16) * 8 == 24
    # 残块零填充后与“补零到 48”的首三帧一致
    padded = x + [0.0] * 8
    ref_blocks = []
    for b in range(3):
        ref_blocks.extend(_ref_mdct_windowed(padded[b * 16:(b + 1) * 16], 8))
    assert max(abs(a - b) for a, b in zip(spec, ref_blocks)) <= 1e-9


# ---------------------------------------------------------------------------
# 2) 比例因子带：临界频带划分 + 带宽严格单调递增 + 精确划分
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
def test_bands_partition_and_monotonic_widths(n):
    adt = AudioAdt(n)
    bounds = adt.bands()
    widths = [adt.width(i) for i in range(adt.band_count())]
    # 边界结构：长度 = 带数+1，首尾正确，内部严格递增
    assert isinstance(bounds, list)
    assert bounds[0] == 0 and bounds[-1] == n
    assert len(bounds) == len(widths) + 1
    assert all(bounds[i] < bounds[i + 1] for i in range(len(bounds) - 1))
    # 每条谱线恰好划分一次：带宽之和 == N，且 width 返回 int
    assert sum(widths) == n
    assert all(type(w) is int for w in widths)
    # 带宽单调递增（严格；单带情形空序列自然成立）
    assert all(widths[i] < widths[i + 1] for i in range(len(widths) - 1))
    # bands() 返回独立副本
    bounds[0] = -12345
    assert adt.bands()[0] == 0


@pytest.mark.parametrize("n", [32, 64, 128, 256, 1024])
def test_band_boundaries_track_critical_edges(n):
    adt = AudioAdt(n)
    delta_hz = adt.sample_rate / (2.0 * n)
    edges = CRITICAL_BAND_EDGES_HZ
    assert CRITICAL_BAND_COUNT == len(edges) - 1 == 24
    for b in adt.bands()[1:-1]:
        f = b * delta_hz
        # 每个内部边界都应落在某条 Zwicker 临界带边缘附近（容差一个 bin 宽）
        assert min(abs(f - e) for e in edges) <= delta_hz * 1.5 + 1.0


def test_default_sample_rate_is_44100():
    assert AudioAdt(64).sample_rate == 44100.0


# ---------------------------------------------------------------------------
# 3) 带内能量和 == 总能量（<= 1e-9）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [8, 16, 64, 128])
@pytest.mark.parametrize("signal_fn", [_smoke_sig, lambda: _lcg(512, seed=11),
                                      lambda: [1.0] * 512, lambda: [0.0] * 512])
def test_band_energies_partition_total(n, signal_fn):
    adt = AudioAdt(n)
    sig = signal_fn() if signal_fn is _smoke_sig else signal_fn()
    for base in range(0, len(sig) - 2 * n + 1, 2 * n):
        spec = adt.mdct(sig[base:base + 2 * n])
        assert len(spec) == n
        e_bands = adt.band_energies(spec)
        total_band = math.fsum(e_bands)
        total_spec = math.fsum(v * v for v in spec)
        tol = 1e-9 * max(1.0, total_spec)
        assert abs(total_band - total_spec) <= tol


def test_energy_error_within_tolerance():
    adt = AudioAdt(64)
    assert adt.energy_error(_smoke_sig(512)) <= 1e-9
    assert adt.energy_error(_lcg(1024, seed=5)) <= 1e-9
    assert isinstance(adt.energy_error(_smoke_sig()), float)


def test_split_merge_bands_roundtrip():
    adt = AudioAdt(64)
    spec = adt.mdct(_smoke_sig(128))
    parts = adt.split_bands(spec)
    assert len(parts) == adt.band_count()
    merged = adt.merge_bands(parts)
    assert merged == spec


# ---------------------------------------------------------------------------
# 4) 帧重叠严格 50%（<= 1e-12）与帧长 2 的幂
# ---------------------------------------------------------------------------

def test_overlap_is_exactly_half():
    adt = AudioAdt(64)
    assert abs(adt.overlap_ratio() - 0.5) <= 1e-12
    assert adt.overlap_ratio() == 0.5
    assert adt.hop == 64 and adt.window_length == 128
    assert adt.frame_positions(512) == list(range(0, 512 - 128 + 1, 64))
    assert adt.frame_positions(10) == []


@pytest.mark.parametrize("good", [1, 2, 4, 8, 16, 32, 64, 128, 1024, 4096])
def test_power_of_two_frame_accepted(good):
    assert isinstance(AudioAdt(good), AudioAdt)
    assert AudioAdt(good).N == good


@pytest.mark.parametrize("bad", [0, -1, -64, 63, 65, 100, 1000, 3.0, 1.5, "64", None])
def test_illegal_frame_length_distinguishable(bad):
    with pytest.raises(FrameLengthError):
        AudioAdt(bad)
    # 同时仍是 ValueError，保证冒烟式 _raises(ValueError) 成立
    with pytest.raises(ValueError):
        AudioAdt(bad)


def test_error_hierarchy_distinct():
    assert issubclass(FrameLengthError, AudioAdtError)
    assert issubclass(AudioAdtError, ValueError)
    assert issubclass(InvalidSamplesError, AudioAdtError)
    assert issubclass(InvalidSpectrumError, AudioAdtError)
    assert issubclass(SpectrumLengthError, InvalidSpectrumError)
    assert FrameLengthError is not InvalidSamplesError


# ---------------------------------------------------------------------------
# 5) 非法输入可区分报错
# ---------------------------------------------------------------------------

def test_empty_and_nan_raise():
    adt = AudioAdt(64)
    with pytest.raises(ValueError):
        adt.mdct([])
    with pytest.raises(InvalidSamplesError):
        adt.mdct([float("nan")])
    with pytest.raises(InvalidSamplesError):
        adt.mdct([float("inf")] * 128)
    with pytest.raises(InvalidSamplesError):
        adt.mdct(["not-a-number"] * 128)
    with pytest.raises(InvalidSpectrumError):
        adt.imdct([float("nan")] * 64)
    with pytest.raises(SpectrumLengthError):
        adt.band_energies([0.0] * 32)
    with pytest.raises(ValueError):
        adt.width(999)


# ---------------------------------------------------------------------------
# 6) 50% 重叠分析-合成完美重构（正弦窗 PR，机器精度）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [16, 64, 256])
def test_overlap_add_perfect_reconstruction(n):
    adt = AudioAdt(n)
    x = _lcg(4096, seed=n + 100)
    frames = adt.analyze(x, pad_edges=True)
    rec = adt.synthesize(frames, n_samples=len(x), pad_edges=True)
    assert len(rec) == len(x)
    err = max(abs(a - b) for a, b in zip(rec, x))
    assert err <= 1e-9, f"N={n} OLA reconstruction err={err:.3e}"


def test_reconstruct_flat_ola_length():
    adt = AudioAdt(64)
    frames = adt.analyze(_lcg(2048, seed=9), pad_edges=False)
    flat = [v for fr in frames for v in fr]
    ola = adt.reconstruct(flat)
    assert len(ola) == len(frames) * 64 + 64


# ---------------------------------------------------------------------------
# 7) 性能：100 万样本 MDCT <= 900 ms（纯标准库，本机实测余量充足）
# ---------------------------------------------------------------------------

def test_1m_samples_mdct_under_900ms():
    adt = AudioAdt(64)  # 与仓库冒烟夹具同一帧长
    big = [0.1 * ((i * 37) % 101) / 101.0 for i in range(1_000_000)]
    adt.mdct(big[:128])  # 预热（表已在构造时建好）
    t0 = time.perf_counter()
    out = adt.mdct(big)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(out) == math.ceil(1_000_000 / 128) * 64
    assert elapsed_ms < 900.0, f"1M mdct took {elapsed_ms:.1f} ms"


def test_1m_samples_energy_error_under_900ms():
    adt = AudioAdt(64)
    big = [0.1 * ((i * 37) % 101) / 101.0 for i in range(1_000_000)]
    t0 = time.perf_counter()
    err = adt.energy_error(big)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert err <= 1e-9
    assert elapsed_ms < 900.0, f"1M energy_error took {elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# 8) 仅使用 Python 标准库
# ---------------------------------------------------------------------------

def test_core_uses_only_standard_library():
    core_path = Path(audioadt.__file__).parent / "core.py"
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    third_party = {"numpy", "scipy", "torch", "pandas", "librosa", "soundfile",
                   "numba", "cython"}
    assert not (imported & third_party), f"第三方依赖: {imported & third_party}"
    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is not None:
        assert imported <= set(stdlib), f"非标准库导入: {imported - set(stdlib)}"
