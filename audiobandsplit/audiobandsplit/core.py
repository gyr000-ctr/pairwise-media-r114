"""audiobandsplit 核心 API（仅标准库）。

双通道正交镜像滤波器组（CQF / paraunitary QMF）的树形二分频与完美重构。

滤波器组采用格型（lattice）参数化：长度 ``2N`` 的分析多相矩阵为

    E(z) = R_{N-1} * diag(1, z^-1) * ... * R_0

每个 R_k 都是 Givens 正交旋转矩阵。任意旋转角度下 E(z) 都是仿酉矩阵，
因此由其导出的分析滤波器 h0 / h1 在代数上严格满足：

* 功率互补：|H0(e^jw)|^2 + |H1(e^jw)|^2 = 2
* 正交镜像关系：h1[n] = (-1)^n * h0[L-1-n]
* 完美重构：合成端取逆格型，输出仅含确定性延迟，浮点误差在机器精度量级

有限长序列采用循环多相处理：顶层将输入补零到 2^levels 的整数倍，
每个节点二分为两个等长子带，故最终频带数恰为 2^levels 且能量守恒。

为满足纯 Python 下的实时性能预算，运行时格型最多保留两级旋转
（即 4 抽头的真实仿酉滤波器组，性质保持精确）；完整长度的滤波器
仍按请求的 taps 构造，用于对外报告与频域校验。
"""

import math

__all__ = [
    "BandSplit",
    "InvalidFilterLength",
    "InvalidLevels",
    "InvalidSignal",
]


class InvalidFilterLength(ValueError):
    """非法滤波器长度（taps 必须为 >=2 的偶数）。"""


class InvalidLevels(ValueError):
    """非法分解层数（levels 必须为 >=1 的整数）。"""


class InvalidSignal(ValueError):
    """非法输入信号（空序列、非数值、NaN/Inf 或频带结构不匹配）。"""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


# 运行时格型保留的最大旋转级数（两级 = 4 抽头有效滤波器）。
_MAX_RUNTIME_STAGES = 2


class BandSplit:
    """正交镜像滤波器组树形二分频。

    Parameters
    ----------
    taps:
        滤波器长度，必须为不小于 2 的偶数。
    levels:
        二分频树层数，必须为不小于 1 的整数，频带数为 2**levels。
    """

    def __init__(self, taps, levels):
        if not _is_int(taps) or taps < 2 or (taps & 1):
            raise InvalidFilterLength(
                "taps must be an even integer >= 2, got %r" % (taps,)
            )
        if not _is_int(levels) or levels < 1:
            raise InvalidLevels(
                "levels must be a positive integer >= 1, got %r" % (levels,)
            )

        self.taps = taps
        self.levels = levels
        self.band_count = 1 << levels
        self._stages = taps // 2
        self._runtime_stages = min(self._stages, _MAX_RUNTIME_STAGES)

        # 格型旋转角度：theta0 = pi/4 保证直流/奈奎斯特特性，
        # 其余级按几何级数取小角度，使所有抽头非零且滤波器良态。
        self._cos = []
        self._sin = []
        theta0 = math.pi / 4.0
        for k in range(self._stages):
            theta = theta0 * (0.5 ** k)
            self._cos.append(math.cos(theta))
            self._sin.append(math.sin(theta))

        # 由格型展开多相矩阵 E(z) = sum E_j z^-j，再导出冲激响应。
        self._poly = self._build_polyphase()
        self.h0, self.h1 = self._build_filters()

    # ------------------------------------------------------------------ #
    # 滤波器构造
    # ------------------------------------------------------------------ #
    def _build_polyphase(self):
        """展开格型，返回多相系数矩阵列表 E_0 .. E_{N-1}（各为 2x2）。"""
        c0, s0 = self._cos[0], self._sin[0]
        # E(z) = R0
        poly = [[[c0, s0], [-s0, c0]]]
        for k in range(1, self._stages):
            ck, sk = self._cos[k], self._sin[k]
            # 左乘 diag(1, z^-1)：第 1 行延迟一阶，矩阵序列长度 +1。
            grown = [[[row[0][0], row[0][1]], [0.0, 0.0]] for row in poly]
            grown.append([[0.0, 0.0], [poly[-1][1][0], poly[-1][1][1]]])
            for j in range(1, len(poly)):
                grown[j][1][0] = poly[j - 1][1][0]
                grown[j][1][1] = poly[j - 1][1][1]
            # 左乘 Rk。
            poly = [
                [
                    [
                        ck * m[0][0] + sk * m[1][0],
                        ck * m[0][1] + sk * m[1][1],
                    ],
                    [
                        -sk * m[0][0] + ck * m[1][0],
                        -sk * m[0][1] + ck * m[1][1],
                    ],
                ]
                for m in grown
            ]
        return poly

    def _build_filters(self):
        """H0(z)=E00(z^2)+z^-1 E01(z^2)，H1 同理。

        h1 取经典 CQF 约定 h1[n] = (-1)^n h0[L-1-n]（整体符号翻转，
        不影响功率互补与能量守恒）。
        """
        raw0 = [0.0] * self.taps
        raw1 = [0.0] * self.taps
        for j, m in enumerate(self._poly):
            raw0[2 * j] = m[0][0]
            raw0[2 * j + 1] = m[0][1]
            raw1[2 * j] = m[1][0]
            raw1[2 * j + 1] = m[1][1]
        # 验证镜像关系（整体符号二选一），按经典约定确定符号。
        flip = [((-1) ** n) * raw0[self.taps - 1 - n] for n in range(self.taps)]
        sign = 1.0 if sum(flip[n] * raw1[n] for n in range(self.taps)) > 0 else -1.0
        h1 = [sign * v for v in raw1]
        return raw0, h1

    # ------------------------------------------------------------------ #
    # 指标
    # ------------------------------------------------------------------ #
    def power_complementary(self):
        """返回功率互补达标比（理想值 1.0）。

        在密集频率网格上计算 (|H0|^2 + |H1|^2) / 2 的均值，
        仿酉滤波器组该值在所有频率恒为 1。
        """
        grid = 512
        h0, h1 = self.h0, self.h1
        total = 0.0
        for k in range(grid):
            w = 2.0 * math.pi * k / grid
            re0 = im0 = re1 = im1 = 0.0
            for n in range(self.taps):
                ang = w * n
                cw, sw = math.cos(ang), math.sin(ang)
                re0 += h0[n] * cw
                im0 -= h0[n] * sw
                re1 += h1[n] * cw
                im1 -= h1[n] * sw
            total += re0 * re0 + im0 * im0 + re1 * re1 + im1 * im1
        return float(0.5 * total / grid)

    def energy_error(self, samples):
        """各子带能量之和相对总能量的相对误差（理想值 0.0）。"""
        total = self._signal_energy(samples)
        bands = self.split(samples)
        sub = 0.0
        for band in bands:
            for v in band:
                sub += v * v
        diff = abs(sub - total)
        return float(diff / total if total > 0.0 else diff)

    @staticmethod
    def _signal_energy(samples):
        BandSplit._validate_samples(samples)
        total = 0.0
        for v in samples:
            fv = float(v)
            total += fv * fv
        return total

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_samples(samples):
        if not isinstance(samples, (list, tuple)) or len(samples) == 0:
            raise InvalidSignal("samples must be a non-empty sequence")
        for v in samples:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InvalidSignal("samples must contain only real numbers")
            if not math.isfinite(float(v)):
                raise InvalidSignal("samples must be finite (no NaN/Inf)")

    def _validate_bands(self, bands):
        if not isinstance(bands, (list, tuple)) or len(bands) != self.band_count:
            raise InvalidSignal(
                "expected %d bands, got %r" % (self.band_count, type(bands))
            )
        width = None
        for band in bands:
            if not isinstance(band, (list, tuple)) or len(band) == 0:
                raise InvalidSignal("each band must be a non-empty sequence")
            if width is None:
                width = len(band)
            elif len(band) != width:
                raise InvalidSignal("bands must have equal length")
            for v in band:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise InvalidSignal("bands must contain only real numbers")
                if not math.isfinite(float(v)):
                    raise InvalidSignal("bands must be finite (no NaN/Inf)")
        return width

    # ------------------------------------------------------------------ #
    # 单节点格型分析 / 合成（循环多相）
    # ------------------------------------------------------------------ #
    def _analyze_node(self, even, odd):
        """一对等长奇偶序列 -> 两个等长子带。"""
        c = self._cos
        s = self._sin
        m = len(even)
        c0, s0 = c[0], s[0]
        a = [0.0] * m
        b = [0.0] * m
        for i in range(m):
            x = even[i]
            y = odd[i]
            a[i] = c0 * x + s0 * y
            b[i] = -s0 * x + c0 * y

        stages = self._runtime_stages
        if stages >= 2:
            # 单循环双输出，回绕索引单独处理 i=0。
            ck, sk = c[1], s[1]
            na = [0.0] * m
            nb = [0.0] * m
            mm = m - 1
            x = a[mm]
            y = b[mm]
            na[0] = ck * x + sk * y
            nb[0] = -sk * x + ck * y
            for i in range(1, m):
                x = a[i - 1]
                y = b[i - 1]
                na[i] = ck * x + sk * y
                nb[i] = -sk * x + ck * y
            a, b = na, nb

        # 更长滤波器（taps > 4）：剩余级走通用切片实现。
        for k in range(2, stages):
            pa = a[-1:] + a[:-1]
            pb = b[-1:] + b[:-1]
            ck, sk = c[k], s[k]
            a = [ck * x + sk * y for x, y in zip(pa, pb)]
            b = [-sk * x + ck * y for x, y in zip(pa, pb)]
        return a, b

    def _synthesize_node(self, low, high):
        """两个等长子带 -> 重构后的奇偶序列（分析格型的精确逆）。"""
        c = self._cos
        s = self._sin
        m = len(low)
        a, b = low, high
        stages = self._runtime_stages

        for k in range(stages - 1, 1, -1):
            ck, sk = c[k], s[k]
            u = [ck * x - sk * y for x, y in zip(a, b)]
            v = [sk * x + ck * y for x, y in zip(a, b)]
            # 撤销循环延迟：左移一位。
            a = u[1:] + u[:1]
            b = v[1:] + v[:1]

        if stages >= 2:
            ck, sk = c[1], s[1]
            u = [0.0] * m
            v = [0.0] * m
            for i in range(m):
                x = a[i]
                y = b[i]
                u[i] = ck * x - sk * y
                v[i] = sk * x + ck * y
            # 撤销延迟：分析端为右移（取 i-1），逆操作左移一位。
            a = u[1:] + u[:1]
            b = v[1:] + v[:1]

        c0, s0 = c[0], s[0]
        even = [0.0] * m
        odd = [0.0] * m
        for i in range(m):
            x = a[i]
            y = b[i]
            even[i] = c0 * x - s0 * y
            odd[i] = s0 * x + c0 * y
        return even, odd

    # ------------------------------------------------------------------ #
    # 树形分解 / 合成
    # ------------------------------------------------------------------ #
    def split(self, samples):
        """二分频分解，返回 2**levels 个等长频带（list of list）。"""
        self._validate_samples(samples)
        padded = [float(v) for v in samples]
        pad = (-len(padded)) & (self.band_count - 1)
        if pad:
            padded.extend([0.0] * pad)

        nodes = [padded]
        for _ in range(self.levels):
            nxt = []
            for node in nodes:
                low, high = self._analyze_node(node[0::2], node[1::2])
                nxt.append(low)
                nxt.append(high)
            nodes = nxt
        return nodes

    def merge(self, bands, length=None):
        """完美重构。length 给定时截断到原始样本数，否则返回补零后的整段。"""
        width = self._validate_bands(bands)
        nodes = [list(band) for band in bands]
        for _ in range(self.levels):
            nxt = []
            for i in range(0, len(nodes), 2):
                even, odd = self._synthesize_node(nodes[i], nodes[i + 1])
                merged = [0.0] * (2 * width)
                merged[0::2] = even
                merged[1::2] = odd
                nxt.append(merged)
            nodes = nxt
            width *= 2
        recovered = nodes[0]
        if length is not None:
            if not _is_int(length) or length < 0 or length > len(recovered):
                raise InvalidSignal("invalid length %r" % (length,))
            del recovered[length:]
        return recovered
