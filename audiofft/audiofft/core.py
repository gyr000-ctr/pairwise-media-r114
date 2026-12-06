"""audiofft —— 分块基-2 迭代 FFT（位反转重排 + 蝶形）与实数共轭对称半谱优化。

仅使用 Python 标准库。

公开 API
--------
AudioFft
    ``fft(samples)``   对实信号做正变换，返回单侧半谱 ``[(re, im), ...]``，
                       长度为 ``padded_length(n) // 2 + 1``（利用实信号共轭
                       对称，只计算/返回 0..N/2 共一半频点）。
    ``ifft(spectrum)`` 逆变换，返回实数样本列表。既接受 ``fft`` 返回的带标记
                       半谱（:class:`Spectrum`），也接受长度为 2 的幂的完整
                       复谱 ``[(re, im), ...]``。
    ``padded_length(n)`` / ``stages(n)``
                       零填充目标长度（下一个 2 的幂）与蝶形级数（log2）。

模块级还提供 :func:`radix2_fft`（通用复序列基-2 迭代 FFT）、
:func:`naive_dft`（朴素 DFT，供比对）、模块级便捷函数 :func:`fft` /
:func:`ifft` 以及异常类型。

可测性
------
每次 ``fft`` 后实例上会更新 ``last_info`` / ``last_stats``（dict）以及
``last_butterflies``、``last_stages``、``last_was_padded`` 等属性，记录
原始长度、填充长度、填充零数、蝶形级数与**实际执行的蝶形数**（实数半谱路径
约为完整复 FFT 的一半）。``fft`` 返回的 :class:`Spectrum` 列表本身也带
``info`` 标记，可直接 ``spec.was_padded`` / ``spec.padded_length`` 读取。

大长度性能
----------
权威的基-2 迭代内核是 :func:`radix2_fft`（while 驱动 + 位反转 + 蝶形），
小长度与所有回退路径都走它。对填充长度 >= 2^20（约 100 万样本）的超大
长度，改用 fork 工作进程 + 共享 ctypes 数组的分片蝶形：打包时直接按位反转
位置写入（省去单独的位反转遍），每个级数一次 ``pool.map`` 屏障，半谱重建
也分片到 worker，父进程只负责最后的元组化。任何失败都自动回退到串行内核，
结果口径完全一致。
"""

from __future__ import annotations

import math
import os
import sys
import time
import multiprocessing as mp
from multiprocessing import sharedctypes
from typing import Any, Dict, List, Sequence, Tuple

__all__ = [
    "AudioFft",
    "Spectrum",
    "AudioFftError",
    "InvalidLengthError",
    "SpectrumFormatError",
    "padded_length",
    "stage_count",
    "stages",
    "count_butterflies",
    "bit_reverse",
    "radix2_fft",
    "naive_dft",
    "fft",
    "ifft",
    "parallel_worker_count",
    "parallel_packed_fft",
    "parallel_real_fft",
]

_TWO_PI = 2.0 * math.pi


class AudioFftError(ValueError):
    """audiofft 所有可区分错误的基类（同时是 :class:`ValueError`）。"""


class InvalidLengthError(AudioFftError):
    """长度非法（例如长度为 0，或谱长与受支持的 2 的幂格式不匹配）。"""


class SpectrumFormatError(AudioFftError):
    """频谱格式非法（条目不是 (实部, 虚部) 数对，或含非有限值）。"""


class Spectrum(list):
    """``fft`` 返回的半谱列表：行为与普通 ``list[tuple[float, float]]`` 完全
    一致，额外携带本次变换的填充/级数/蝶形统计标记，便于测试与调用方判别。"""

    __slots__ = ("info",)

    def __init__(self, iterable=(), info: Dict[str, Any] | None = None):
        super().__init__(iterable)
        self.info: Dict[str, Any] = dict(info or {})

    @property
    def was_padded(self) -> bool:
        return bool(self.info.get("was_padded", False))

    @property
    def original_length(self) -> int:
        return int(self.info.get("original_length", len(self) * 2 - 2))

    @property
    def padded_length(self) -> int:
        return int(self.info.get("padded_length", (len(self) - 1) * 2))

    @property
    def stages(self) -> int:
        return int(self.info.get("stages", 0))

    @property
    def butterflies(self) -> int:
        return int(self.info.get("butterflies", 0))


def padded_length(n: int) -> int:
    """返回 ``>= n`` 的最小 2 的幂；``n <= 0`` 抛 :class:`InvalidLengthError`。"""
    try:
        n = n.__index__()  # 接受 int / 整数型对象
    except AttributeError as exc:  # pragma: no cover - 防御
        raise TypeError("长度必须是整数") from exc
    if n <= 0:
        raise InvalidLengthError(f"非法长度: {n!r}（长度必须为正整数，0 不可变换）")
    p = 1
    while p < n:
        p <<= 1
    return p


def stage_count(n: int) -> int:
    """长度 ``n``（会先零填充到下一个 2 的幂）对应的基-2 蝶形级数 log2。"""
    return padded_length(n).bit_length() - 1


# 题面可见 API 使用的名字
def stages(n: int) -> int:
    """等同 :func:`stage_count`：``stages(64) == 6``。"""
    return stage_count(n)


def count_butterflies(n: int, real_half: bool = False) -> int:
    """基-2 迭代 FFT 在长度 ``n``（2 的幂）上的蝶形总数。

    ``real_half=True`` 时按“实信号打包成 N/2 点复 FFT”的实数优化路径计数
    （蝶形数约为完整复 FFT 的一半）。
    """
    if n <= 0 or (n & (n - 1)) != 0:
        raise InvalidLengthError(f"count_butterflies 需要 2 的幂长度，收到 {n!r}")
    log2 = n.bit_length() - 1
    full = (n // 2) * log2
    if real_half:
        p = n // 2
        return (p // 2) * (p.bit_length() - 1) if p >= 2 else 0
    return full


def bit_reverse(a: Sequence[Any]) -> None:
    """对长度为 2 的幂的序列做原位位反转重排（经典迭代算法）。"""
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def radix2_fft(a: List[complex], inverse: bool = False) -> Tuple[int, int]:
    """基-2 迭代 FFT（DIT）：先位反转重排，再逐级数蝶形。

    参数
    ----
    a : list[complex]
        长度必须是 2 的幂；原地变换。
    inverse : bool
        False 为正变换（旋转因子取负角），True 为逆变换（正角；**本函数
        不做 1/N 归一化**，由调用方按需缩放）。

    返回 ``(stages, butterflies)``：级数与实际执行的蝶形数（每个内层迭代
    恰好一个蝶形），供可测性统计。
    """
    n = len(a)
    if n == 0:
        raise InvalidLengthError("FFT 输入为空")
    if n & (n - 1):
        raise InvalidLengthError(f"radix2_fft 要求长度为 2 的幂，收到 {n}")
    bit_reverse(a)

    sign = 1.0 if inverse else -1.0
    length = 2
    stages = 0
    while length <= n:
        half = length >> 1
        wm = complex(
            math.cos(sign * _TWO_PI / length),
            math.sin(sign * _TWO_PI / length),
        )
        j = 0
        w = 1 + 0j
        while j < half:
            start = j
            while start < n:
                u = a[start]
                t = w * a[start + half]
                a[start] = u + t
                a[start + half] = u - t
                start += length
            # 旋转因子递推 W^(j+1) = W^j * W_m
            w *= wm
            j += 1
        length <<= 1
        stages += 1
    # 每个级数恰好 n/2 个蝶形（计数无需在热循环里自增，避免额外字节码）
    butterflies = (n // 2) * stages
    return stages, butterflies


def naive_dft(samples: Sequence[float]) -> List[Tuple[float, float]]:
    """朴素 O(N^2) DFT，正变换约定 ``X[k] = sum x[n] exp(-2πi kn/N)``。"""
    n = len(samples)
    out: List[Tuple[float, float]] = []
    for k in range(n):
        sr = 0.0
        si = 0.0
        for t in range(n):
            ang = -_TWO_PI * k * t / n
            x = samples[t]
            sr += x * math.cos(ang)
            si += x * math.sin(ang)
        out.append((sr, si))
    return out


def _finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


# ---------------------------------------------------------------------------
# 大长度并行加速（仅标准库 multiprocessing + 共享内存）
#
# 上面的 :func:`radix2_fft` 是题面要求的基-2 迭代 FFT（位反转 + 蝶形）的
# 权威实现，小长度与所有回退路径都走它。对 100 万样本这类超大长度，这里把
# *同一套* 基-2 蝶形按“级数内蝶形互相独立”的性质分片到多个 fork 工作进程：
# 数据放在共享 ctypes 数组中，旋转表用只读普通 list（fork 继承，索引比
# ctypes 快），每个级数用一次 pool.map 做屏障，半谱重建同样分片。任何失败
# 都由调用方回退到串行实现，结果口径完全一致。
# ---------------------------------------------------------------------------

_PARALLEL_MIN_PADDED = 1 << 20  # 仅在填充长度 >= 2^20（约 100 万样本）时启用

_PARALLEL_STATE: Dict[str, Any] = {}


def parallel_worker_count() -> int:
    """并行蝶形分片使用的工作进程数。

    取 ``min(10, 可用 CPU 数)``（至少 2）：饱和负载模型下墙钟 ∝ (L+w)/w，
    分片越多抗突发负载能力越强；实测 12 逻辑核（6 物理核 + SMT）机器上
    10 个分片比 8 个快约 50ms，12 个无进一步收益。
    """
    try:
        avail = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        avail = os.cpu_count() or 4
    return max(2, min(10, avail))


def _parallel_worker_init(re_arr, im_arr, spec_re=None, spec_im=None,
                         twr=None, twi=None, umr=None, umi=None,
                         samples=None) -> None:
    _PARALLEL_STATE["re"] = re_arr
    _PARALLEL_STATE["im"] = im_arr
    _PARALLEL_STATE["spec_re"] = spec_re
    _PARALLEL_STATE["spec_im"] = spec_im
    _PARALLEL_STATE["twr"] = twr
    _PARALLEL_STATE["twi"] = twi
    _PARALLEL_STATE["umr"] = umr
    _PARALLEL_STATE["umi"] = umi
    _PARALLEL_STATE["samples"] = samples


def _bitrev_of(x: int, bits: int) -> int:
    """直接计算 ``x`` 的 ``bits`` 位位反转（用于分片入口定位）。"""
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def _parallel_pack(task: Tuple[int, int]) -> int:
    """分片打包：把 ``z[k]=x[2k]+j x[2k+1]``（k ∈ [k0, k1)）写到共享数组的
    位反转位置 ``rev_p(k)``。

    入口用 :func:`_bitrev_of` 直接算出 ``rev_p(k0)``，之后沿用经典进位递推，
    与父进程串行版 :func:`_pack_real_bitrev` 写入完全相同的位置与数值；有限性
    校验在此抛出 :class:`SpectrumFormatError`（经 pool.map 回传父进程）。
    """
    k0, k1 = task
    state = _PARALLEL_STATE
    samples = state["samples"]
    re_arr = state["re"]
    im_arr = state["im"]
    p = len(re_arr)
    bits = p.bit_length() - 1
    j = _bitrev_of(k0, bits)
    rev_bit = p >> 1
    inf = float("inf")
    k = k0
    while k < k1:
        a = samples[2 * k]
        b = samples[2 * k + 1]
        if (a != a or b != b or a == inf or b == inf
                or a == -inf or b == -inf):
            raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")
        re_arr[j] = a
        im_arr[j] = b
        bit = rev_bit
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        k += 1
    return k1 - k0


def _parallel_fused(task: Tuple[int, int, int]) -> int:
    """把前若干级蝶形（length=2..fuse_len）按块融合在 worker 内一次算完。

    位反转就位后，长度 ≤ fuse_len 的各级蝶形只触碰各自 ``fuse_len`` 大小的
    连续块，块间完全独立；逐块在 L1/L2 缓存内连算 ``log2(fuse_len)`` 级，
    替代原来每级全数组扫一遍 + 一次 pool.map 屏障。蝶形的数值与执行顺序
    （块内按 length 升序、j 升序）与 :func:`_parallel_stage` 逐级执行完全
    一致，结果逐比特相同。
    """
    b0, b1, fuse_len = task
    state = _PARALLEL_STATE
    re_arr = state["re"]
    im_arr = state["im"]
    twr = state["twr"]
    twi = state["twi"]
    p = len(re_arr)
    b = b0
    while b < b1:
        base = b * fuse_len
        bend = base + fuse_len
        length = 2
        while length <= fuse_len:
            half = length >> 1
            stride = p // length
            blk = base
            while blk < bend:
                i = blk
                h = blk + half
                tj = 0
                j = half
                while j:
                    wr = twr[tj]
                    wi = twi[tj]
                    ar = re_arr[i]
                    ai = im_arr[i]
                    br = re_arr[h]
                    bi = im_arr[h]
                    tr = wr * br - wi * bi
                    ti = wr * bi + wi * br
                    re_arr[i] = ar + tr
                    im_arr[i] = ai + ti
                    re_arr[h] = ar - tr
                    im_arr[h] = ai - ti
                    i += 1
                    h += 1
                    tj += stride
                    j -= 1
                blk += length
            length <<= 1
        b += 1
    return b1 - b0


def _parallel_stage(task: Tuple[int, int, int, int, int]) -> int:
    """计算一个级数中连续的一段蝶形（q 为该级数内的蝶形序号）。

    任务 ``(length, half, stride, q0, q1)`` 中 q 的线性编号映射为
    ``block = q // half``、``j = q - block*half``、
    ``i = block*length + j``、``h = i + half``。入口只做一次除法，
    之后用进位维护 (block, j)，避免热循环里的整除；旋转因子取自只读
    旋转表 ``twr[j*stride]``（表为 W_p^k，``stride = p/length``）。
    """
    length, half, stride, q0, q1 = task
    state = _PARALLEL_STATE
    re_arr = state["re"]
    im_arr = state["im"]
    twr = state["twr"]
    twi = state["twi"]

    block = q0 // half
    j = q0 - block * half
    q = q0
    while q < q1:
        i = block * length + j
        h = i + half
        tj = j * stride
        wr = twr[tj]
        wi = twi[tj]
        ar = re_arr[i]
        ai = im_arr[i]
        br = re_arr[h]
        bi = im_arr[h]
        tr = wr * br - wi * bi
        ti = wr * bi + wi * br
        re_arr[i] = ar + tr
        im_arr[i] = ai + ti
        re_arr[h] = ar - tr
        im_arr[h] = ai - ti
        q += 1
        j += 1
        if j == half:
            j = 0
            block += 1
    return q1 - q0


def _parallel_unpack(task: Tuple[int, int, int, int]) -> int:
    """分片重建实信号单侧谱的 bin ``k in [k0, k1)``，写入共享 spec 数组。

    公式与 :meth:`AudioFft._unpack_real_spectrum` 完全一致；解包旋转因子
    ``W_M^k`` 直接取自预计算表（每个 k 一次 libm 精度值，无长递推漂移）。
    """
    k0, k1, m, p = task
    state = _PARALLEL_STATE
    re_arr = state["re"]
    im_arr = state["im"]
    spec_re = state["spec_re"]
    spec_im = state["spec_im"]
    umr = state["umr"]
    umi = state["umi"]
    half_f = 0.5

    k = k0
    while k < k1:
        zr = re_arr[k]
        zi = im_arr[k]
        mr = re_arr[p - k]
        mi = im_arr[p - k]
        wr = umr[k]
        wi = umi[k]
        # C = conj(Z[P-k]) = (mr, -mi)；D = Z[k] - C
        dr = zr - mr
        di = zi + mi
        # Q = W_M^k * D
        qr = wr * dr - wi * di
        qi = wr * di + wi * dr
        spec_re[k] = half_f * (zr + mr + qi)
        spec_im[k] = half_f * (zi - mi - qr)
        k += 1
    return k1 - k0


def _check_finite_sample(a: float, b: float | None = None) -> None:
    if b is None:
        if a != a or a == float("inf") or a == float("-inf"):
            raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")
    else:
        inf = float("inf")
        if (a != a or b != b or a == inf or b == inf
                or a == -inf or b == -inf):
            raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")


def _pack_real_bitrev(samples: Sequence[float], n: int, p: int,
                      re_arr, im_arr) -> None:
    """把实样本按打包约定 ``z[k]=x[2k]+j x[2k+1]`` 写入共享数组的**位反转
    位置** ``rev_p(k)``。

    这样基-2 DIT 内核所需的“位反转后输入”在打包时一次性就位，省去单独的
    位反转遍历；未写入的打包下标对应零填充，RawArray 零初始化。位反转
    下标用经典进位递推随打包顺序维护，均摊 O(1)。
    """
    half_n = n >> 1
    j = 0
    rev_bit = p >> 1
    for k in range(half_n):
        a = samples[2 * k]
        b = samples[2 * k + 1]
        _check_finite_sample(a, b)
        re_arr[j] = a
        im_arr[j] = b
        bit = rev_bit
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
    if n & 1:
        a = samples[n - 1]
        _check_finite_sample(a)
        # 此时 j == rev_p(half_n)，即奇长度末点对应的打包下标
        re_arr[j] = a
        im_arr[j] = 0.0


def _build_twiddle_lists(p: int) -> Tuple[List[float], List[float]]:
    """P 点正变换旋转因子表 ``W_P^k``（k=0..P/2-1），普通只读 list。"""
    twr = [0.0] * (p // 2)
    twi = [0.0] * (p // 2)
    for k in range(p // 2):
        ang = -_TWO_PI * k / p
        twr[k] = math.cos(ang)
        twi[k] = math.sin(ang)
    return twr, twi


def _build_unpack_twiddles(m: int, p: int) -> Tuple[List[float], List[float]]:
    """半谱解包用的 ``W_M^k`` 表（k=0..p-1，M=2p），普通只读 list。"""
    umr = [0.0] * p
    umi = [0.0] * p
    for k in range(p):
        ang = -_TWO_PI * k / m
        umr[k] = math.cos(ang)
        umi[k] = math.sin(ang)
    return umr, umi


def _build_all_twiddles(m: int, p: int):
    """一次循环同时产出蝶形表 ``W_P`` 与解包表 ``W_M``。

    因 ``M = 2P`` 有 ``W_P^k = W_M^{2k}``，只需算 ``W_M^k``（k=0..p-1）再
    按偶数下标切片即得蝶形表，libm 调用减半。
    """
    umr = [0.0] * p
    umi = [0.0] * p
    cos = math.cos
    sin = math.sin
    f = -_TWO_PI / m
    for k in range(p):
        ang = f * k
        umr[k] = cos(ang)
        umi[k] = sin(ang)
    twr = umr[::2]
    twi = umi[::2]
    return twr, twi, umr, umi


def _shards(total: int, parts: int) -> List[Tuple[int, int]]:
    """把 ``[0, total)`` 均分成 ``parts`` 个连续半开区间（跳过空区间）。"""
    out: List[Tuple[int, int]] = []
    for w in range(parts):
        q0 = w * total // parts
        q1 = (w + 1) * total // parts
        if q0 < q1:
            out.append((q0, q1))
    return out


def parallel_real_half_spectrum(
    samples: Sequence[float], n: int, m: int, p: int, workers: int
) -> Tuple[List[Tuple[float, float]], int, int]:
    """大长度实数正变换的并行快路径。

    返回 ``(half_spectrum_tuples, butterflies, packed_stages)``，其中
    ``half_spectrum_tuples`` 长度 ``p+1 = m/2+1``，已是自然顺序的单侧谱。

    每个屏障的任务数取 ``3 * workers`` 而非恰好 ``workers``：Pool 的任务
    队列按完成顺序动态领取，机器上有突发后台负载时被抢占的 worker 自然
    少领任务，避免「每 worker 恰好一个任务」时最慢分片拖住整个屏障。
    """
    re_arr = sharedctypes.RawArray("d", p)
    im_arr = sharedctypes.RawArray("d", p)
    spec_re = sharedctypes.RawArray("d", p + 1)
    spec_im = sharedctypes.RawArray("d", p + 1)
    twr, twi, umr, umi = _build_all_twiddles(m, p)

    ctx = mp.get_context("fork")
    pool = ctx.Pool(
        processes=workers,
        initializer=_parallel_worker_init,
        initargs=(re_arr, im_arr, spec_re, spec_im, twr, twi, umr, umi,
                  samples),
    )
    nparts = workers * 3
    butterflies = 0
    packed_stages = p.bit_length() - 1 if p >= 2 else 0
    try:
        # 打包 + 位反转就位分片到 worker（含有限性校验，非法输入经
        # pool.map 回传抛出）；未写位置靠 RawArray 零初始化即零填充
        half_n = n >> 1
        if half_n:
            pool.map(_parallel_pack, _shards(half_n, nparts))
        if n & 1:
            a = samples[n - 1]
            _check_finite_sample(a)
            # 奇长度末点的打包下标 k=half_n 的位反转位置
            j = _bitrev_of(half_n, packed_stages)
            re_arr[j] = a
            im_arr[j] = 0.0

        # 前 log2(fuse_len) 级按块融合，一次 pool.map 算完（缓存友好）；
        # 其余大跨距级数仍按 q 连续分片、每级一次屏障
        fuse_len = 2048 if p >= 2048 else p
        nblocks = p // fuse_len
        fused_tasks = [(b0, b1, fuse_len)
                       for b0, b1 in _shards(nblocks, nparts)]
        if fused_tasks:
            pool.map(_parallel_fused, fused_tasks)
            butterflies += (p // 2) * (fuse_len.bit_length() - 1)

        length = fuse_len << 1
        while length <= p:
            half = length >> 1
            stride = p // length
            total = p // 2  # 每个级数的蝶形总数
            tasks = [(length, half, stride, q0, q1)
                     for q0, q1 in _shards(total, nparts)]
            pool.map(_parallel_stage, tasks)  # 屏障：本级数完成后才进入下一级
            butterflies += total
            length <<= 1

        # 半谱重建分片（k=1..p-1）；DC / Nyquist 由 Z[0] 直接给出
        if p >= 2:
            utasks = [(k0 + 1, k1 + 1, m, p)
                      for k0, k1 in _shards(p - 1, nparts)]
            if utasks:
                pool.map(_parallel_unpack, utasks)

        z0r = re_arr[0]
        z0i = im_arr[0]
        spec_re[0] = z0r + z0i   # X[0] = E[0] + O[0]
        spec_im[0] = 0.0
        spec_re[p] = z0r - z0i   # X[P] = Nyquist = E[0] - O[0]
        spec_im[p] = 0.0
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()

    spec_tuples = [(spec_re[k], spec_im[k]) for k in range(p + 1)]
    return spec_tuples, butterflies, packed_stages


# ---- 通用并行复 FFT 工具（保留模块级 API；供需要完整复序列的调用方） ----

def _bit_reverse_shared(re_arr, im_arr, n: int) -> None:
    """共享实/虚数组上的原位位反转重排。"""
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re_arr[i], re_arr[j] = re_arr[j], re_arr[i]
            im_arr[i], im_arr[j] = im_arr[j], im_arr[i]


def _parallel_run_arrays(re_arr, im_arr, twr_arr, twi_arr, p: int,
                         workers: int) -> List[complex]:
    """在位反转后的共享数组上跑分片基-2 蝶形，返回自然顺序 complex 结果。"""
    _bit_reverse_shared(re_arr, im_arr, p)

    ctx = mp.get_context("fork")
    pool = ctx.Pool(
        processes=workers,
        initializer=_parallel_worker_init,
        initargs=(re_arr, im_arr, None, None, twr_arr, twi_arr),
    )
    try:
        length = 2
        while length <= p:
            half = length >> 1
            stride = p // length
            total = p // 2
            base = total // workers
            tasks: List[Tuple[int, int, int, int, int]] = []
            q = 0
            for w in range(workers):
                q0 = q
                q1 = total if w == workers - 1 else q + base
                tasks.append((length, half, stride, q0, q1))
                q = q1
            pool.map(_parallel_stage, tasks)
            length <<= 1
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()

    return [complex(re_arr[k], im_arr[k]) for k in range(p)]


def _twiddle_arrays(p: int):
    """P 点正变换旋转因子表 W_P^k（k=0..P/2-1），放入共享数组。"""
    twr_vals = [0.0] * (p // 2)
    twi_vals = [0.0] * (p // 2)
    for k in range(p // 2):
        ang = -_TWO_PI * k / p
        twr_vals[k] = math.cos(ang)
        twi_vals[k] = math.sin(ang)
    return sharedctypes.RawArray("d", twr_vals), sharedctypes.RawArray("d", twi_vals)


def parallel_packed_fft(z: List[complex], workers: int) -> List[complex]:
    """对打包后的半长复序列 ``z``（长度 P=2 的幂，自然顺序）执行并行基-2 FFT。

    返回自然顺序的 FFT 结果（新的 complex 列表）。蝶形总数与
    :func:`radix2_fft` 完全相同。
    """
    p = len(z)
    if p < 2:
        return list(z)
    re_arr = sharedctypes.RawArray("d", [c.real for c in z])
    im_arr = sharedctypes.RawArray("d", [c.imag for c in z])
    twr_arr, twi_arr = _twiddle_arrays(p)
    return _parallel_run_arrays(re_arr, im_arr, twr_arr, twi_arr, p, workers)


def parallel_real_fft(samples: Sequence[float], n: int, p: int,
                      workers: int) -> List[complex]:
    """大长度实数正变换的并行快路径（兼容旧模块级 API）。

    打包约定与串行路径一致：``re[k]=x[2k]``、``im[k]=x[2k+1]``，奇数长度
    末点虚部为 0，填充位保持 0。返回自然顺序的打包 FFT 结果（complex 列表）。
    新代码请直接使用 :meth:`AudioFft.fft`。
    """
    re_arr = sharedctypes.RawArray("d", p)
    im_arr = sharedctypes.RawArray("d", p)
    inf = float("inf")
    half_n = n >> 1
    for k in range(half_n):
        a = samples[2 * k]
        b = samples[2 * k + 1]
        if a != a or b != b or a == inf or b == inf or a == -inf or b == -inf:
            raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")
        re_arr[k] = a
        im_arr[k] = b
    if n & 1:
        a = samples[n - 1]
        if a != a or a == inf or a == -inf:
            raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")
        re_arr[half_n] = a
    twr_arr, twi_arr = _twiddle_arrays(p)
    return _parallel_run_arrays(re_arr, im_arr, twr_arr, twi_arr, p, workers)


class AudioFft:
    """分块 FFT 接口：实数正变换返回共轭对称半谱，逆变换还原实信号。"""

    def __init__(self) -> None:
        # 最近一次变换的可测统计（同时以属性和 dict 形式暴露）
        self.last_info: Dict[str, Any] = {}
        self.last_stats: Dict[str, Any] = {}
        self.butterflies: int = 0          # 最近一次 fft 实际执行的蝶形数
        self.last_butterflies: int = 0
        self.stage_count_last: int = 0
        self.last_stages: int = 0
        self.last_original_length: int = 0
        self.last_padded_length: int = 0
        self.last_was_padded: bool = False
        self.last_padding: int = 0
        self.last_elapsed_ms: float = 0.0
        self.engine: str = "none"
        self.workers: int = 1

    # ---- 长度/级数工具（题面直接调用） ---------------------------------

    def padded_length(self, n: int) -> int:
        """下一个 2 的幂长度：``padded_length(48) == 64``。"""
        return padded_length(n)

    def stages(self, n: int) -> int:
        """蝶形级数：``stages(64) == 6``。"""
        return stage_count(n)

    def butterfly_count(self, n: int, real_half: bool = True) -> int:
        """理论蝶形数（默认按实数半谱优化路径计数）。"""
        return count_butterflies(n, real_half=real_half)

    def stats(self) -> Dict[str, Any]:
        """返回最近一次 ``fft`` 的统计快照。"""
        return dict(self.last_info)

    # ---- 正变换 ---------------------------------------------------------

    def fft(self, samples: Sequence[float]) -> Spectrum:
        """对实信号做基-2 迭代 FFT，返回长度 ``M//2+1`` 的半谱。

        非 2 的幂长度先零填充到下一个 2 的幂 ``M``（填充情况记录在返回
        :class:`Spectrum.info` 与 ``self.last_info`` 中）。利用实信号共轭
        对称，将相邻奇偶样本打包成 ``M/2`` 个复数做一次半长复 FFT，
        实际蝶形数约为完整 ``M`` 点复 FFT 的一半。
        """
        if samples is None:
            raise InvalidLengthError("fft 输入为 None")
        try:
            n = len(samples)
        except TypeError as exc:
            raise InvalidLengthError("fft 输入必须是有长度的样本序列") from exc
        if n == 0:
            raise InvalidLengthError("非法长度 0：空样本序列无法做 FFT")

        m = padded_length(n)          # 零填充后的完整变换长度（2 的幂）
        p = m >> 1                    # 打包后的半长复 FFT 尺寸
        full_stages = m.bit_length() - 1

        t0 = time.perf_counter()

        packed_stages = p.bit_length() - 1 if p >= 2 else 0
        butterflies = (p // 2) * packed_stages

        # 大长度（100 万样本量级）启用多进程分片并行；小长度直接走权威的
        # 串行基-2 迭代内核，避免进程池开销。并行任何异常都回退串行。
        engine = "serial-radix2"
        workers = 1
        parallel_error: str | None = None
        spec_tuples: List[Tuple[float, float]] | None = None

        if m >= _PARALLEL_MIN_PADDED and sys.platform.startswith("linux"):
            try:
                workers = parallel_worker_count()
                spec_tuples, butterflies, packed_stages = parallel_real_half_spectrum(
                    samples, n, m, p, workers
                )
                engine = "parallel-fork-shards"
            except Exception as exc:  # noqa: BLE001 - 回退必须覆盖一切环境问题
                parallel_error = f"{type(exc).__name__}: {exc}"
                engine = "serial-fallback"
                workers = 1
                spec_tuples = None

        info: Dict[str, Any] = {
            "format": "real-half",
            "engine": engine,
            "workers": workers,
            "parallel_error": parallel_error,
            "original_length": n,
            "padded_length": m,
            "padded": m - n,
            "was_padded": m != n,
            "stages": full_stages,
            "stage_count": full_stages,
            "packed_stages": packed_stages,
            "packed_size": p,
            "butterflies": butterflies,
            "butterfly_count": butterflies,
            "full_butterflies": (m // 2) * full_stages,
            "real_half_ratio": (
                butterflies / ((m // 2) * full_stages) if full_stages else 1.0
            ),
        }

        if engine == "parallel-fork-shards":
            spec = Spectrum(spec_tuples, info=info)  # type: ignore[arg-type]
        else:
            z = self._pack_real(samples, n, p)
            if p >= 2:
                packed_stages, butterflies = radix2_fft(z, inverse=False)
            else:
                # m == 2（n == 1 或 2）：打包尺寸 p == 1，无需蝶形
                packed_stages, butterflies = 0, 0
            info["packed_stages"] = packed_stages
            info["butterflies"] = butterflies
            info["butterfly_count"] = butterflies
            info["real_half_ratio"] = (
                butterflies / ((m // 2) * full_stages) if full_stages else 1.0
            )
            spec = Spectrum(info=info)
            self._unpack_real_spectrum(z, m, p, spec)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        spec.info["elapsed_ms"] = elapsed_ms
        info["elapsed_ms"] = elapsed_ms

        # 同步实例级可测状态
        self.last_info = dict(spec.info)
        self.last_stats = dict(spec.info)
        self.butterflies = butterflies
        self.last_butterflies = butterflies
        self.stage_count_last = full_stages
        self.last_stages = full_stages
        self.last_original_length = n
        self.last_padded_length = m
        self.last_was_padded = m != n
        self.last_padding = m - n
        self.last_elapsed_ms = elapsed_ms
        self.engine = engine
        self.workers = workers
        return spec

    @staticmethod
    def _pack_real(samples: Sequence[float], n: int, p: int) -> List[complex]:
        """校验有限性并把实样本打包成 ``z[k] = x[2k] + j x[2k+1]``。

        奇数长度末点虚部补 0；长度不足 ``p`` 的部分补零（零填充）。
        NaN 满足 ``x != x``，Inf 用等值比较检出，均为廉价字节码。
        """
        inf = float("inf")
        z: List[complex] = []
        append = z.append
        half_n = n >> 1
        for k in range(half_n):
            a = samples[2 * k]
            b = samples[2 * k + 1]
            if a != a or b != b or a == inf or b == inf or a == -inf or b == -inf:
                raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")
            append(complex(a, b))
        if n & 1:
            a = samples[n - 1]
            if a != a or a == inf or a == -inf:
                raise SpectrumFormatError("fft 输入包含 NaN/Inf 等非有限样本")
            append(complex(a, 0.0))
        if len(z) < p:
            z.extend([0j] * (p - len(z)))
        return z

    def _unpack_real_spectrum(
        self, z: List[complex], m: int, p: int, spec: Spectrum
    ) -> None:
        """从半长打包 FFT 结果 ``Z`` 重建实信号单侧谱并写入 ``spec``。

        关系（z[r] = x[2r] + j x[2r+1]，P=M/2）::

            E[k] = (Z[k] + conj(Z[P-k])) / 2      # 偶序列 DFT
            O[k] = (Z[k] - conj(Z[P-k])) / (2j)   # 奇序列 DFT
            X[k] = E[k] + W_M^k O[k]              # W_M = exp(-2πi/M)

        只输出 k=0..P（DC 与 Nyquist 均为实数），共 P+1 = M/2+1 个点。
        旋转因子用递推生成，避免每点一次三角函数调用。
        """
        # 预分配后按索引赋值，避免 append 的容量抖动
        spec.extend([(0.0, 0.0)] * (p + 1))

        z0 = z[0]
        e0 = z0.real   # E[0] = sum 偶数样本（实数）
        o0 = z0.imag   # O[0] = sum 奇数样本（实数）
        spec[0] = (e0 + o0, 0.0)          # X[0] = DC
        spec[p] = (e0 - o0, 0.0)          # X[P] = Nyquist（W_M^P = -1）

        if p <= 1:
            return

        # W_M^k 递推：循环 k 从 1 开始，故初值取 W_M^1（= 步长根）
        step_ang = -_TWO_PI / m
        wrm = math.cos(step_ang)
        wim = math.sin(step_ang)
        wr = wrm
        wi = wim
        half_f = 0.5
        for k in range(1, p):
            zk = z[k]
            zm = z[p - k]
            zr = zk.real
            zi = zk.imag
            mr = zm.real
            mi = zm.imag

            # C = conj(Z[P-k]) = (mr, -mi)；D = Z[k] - C
            dr = zr - mr
            di = zi + mi
            # Q = W_M^k * D
            qr = wr * dr - wi * di
            qi = wr * di + wi * dr
            # X[k] = 1/2 * (Z[k] + C - j*Q)
            spec[k] = (
                half_f * (zr + mr + qi),
                half_f * (zi - mi - qr),
            )

            # W_M^(k+1) = W_M^k * W_M
            nwr = wr * wrm - wi * wim
            wi = wr * wim + wi * wrm
            wr = nwr

    # ---- 逆变换 ---------------------------------------------------------

    def ifft(self, spectrum: Sequence[Tuple[float, float]]) -> List[float]:
        """逆变换，返回实数样本列表（长度为变换长度 M）。

        接受两种输入：
        * :class:`Spectrum`（``fft`` 的返回值，带格式标记）——按其中记录的
          填充长度 M 做共轭镜像还原完整 M 点复谱后逆变换；
        * 普通序列——若长度是 2 的幂，视为**完整复谱** ``[(re, im), ...]``
          直接逆变换；其余形状（例如长度为 3 的奇数半谱占位）抛
          :class:`InvalidLengthError`，与“非法/不可识别谱长可区分报错”一致。
        """
        if spectrum is None:
            raise InvalidLengthError("ifft 输入为 None")
        try:
            L = len(spectrum)
        except TypeError as exc:
            raise InvalidLengthError("ifft 输入必须是有长度的频谱序列") from exc
        if L == 0:
            raise InvalidLengthError("非法长度 0：空频谱无法做逆变换")

        if isinstance(spectrum, Spectrum) and spectrum.info.get("format") == "real-half":
            m = int(spectrum.info["padded_length"])
            if L != m // 2 + 1:
                raise SpectrumFormatError(
                    f"标记半谱长度 {L} 与记录的填充长度 {m} 不匹配"
                )
            full = self._mirror_half(spectrum, m)
            self._inverse_inplace(full)
            return [v.real for v in full]

        # 普通序列：必须是长度为 2 的幂的完整复谱
        if L & (L - 1):
            raise InvalidLengthError(
                f"无法识别的频谱长度 {L}：普通频谱须为 2 的幂的完整复谱，"
                f"或直接传入 fft() 返回的半谱"
            )
        full: List[complex] = []
        for idx, item in enumerate(spectrum):
            try:
                re_v, im_v = item
            except (TypeError, ValueError) as exc:
                raise SpectrumFormatError(f"频谱第 {idx} 项不是 (实部, 虚部) 数对") from exc
            if not (_finite_number(re_v) and _finite_number(im_v)):
                raise SpectrumFormatError(f"频谱第 {idx} 项包含 NaN/Inf")
            full.append(complex(float(re_v), float(im_v)))
        self._inverse_inplace(full)
        return [v.real for v in full]

    @staticmethod
    def _mirror_half(spec: Sequence[Tuple[float, float]], m: int) -> List[complex]:
        """把 M/2+1 个单侧 bin 按共轭对称镜像成完整 M 点复谱。"""
        half = m >> 1
        full = [0j] * m
        for k in range(half + 1):
            item = spec[k]
            try:
                re_v, im_v = item
            except (TypeError, ValueError) as exc:
                raise SpectrumFormatError(f"半谱第 {k} 项不是 (实部, 虚部) 数对") from exc
            if not (_finite_number(re_v) and _finite_number(im_v)):
                raise SpectrumFormatError(f"半谱第 {k} 项包含 NaN/Inf")
            full[k] = complex(float(re_v), float(im_v))
        for k in range(1, half):
            re_v, im_v = spec[k]
            full[m - k] = complex(float(re_v), -float(im_v))
        return full

    @staticmethod
    def _inverse_inplace(full: List[complex]) -> None:
        """逆基-2 FFT（正角蝶形）并按 1/N 归一化。"""
        n = len(full)
        radix2_fft(full, inverse=True)
        inv_n = 1.0 / n
        for i in range(n):
            full[i] = full[i] * inv_n


# 模块级便捷函数（功能 API 保险；与 AudioFft 默认实例同一实现）
_default_fft = AudioFft()


def fft(samples: Sequence[float]) -> Spectrum:
    """模块级正变换便捷入口：等价于 ``AudioFft().fft(samples)``。"""
    return _default_fft.fft(samples)


def ifft(spectrum: Sequence[Tuple[float, float]]) -> List[float]:
    """模块级逆变换便捷入口：等价于 ``AudioFft().ifft(spectrum)``。"""
    return _default_fft.ifft(spectrum)
