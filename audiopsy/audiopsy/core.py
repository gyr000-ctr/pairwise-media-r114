"""audiopsy 核心 API：感知模型（掩蔽阈值 + 临界带能量），仅使用 Python 标准库。

设计要点
--------
1. 谱线按频率映射到 Zwicker 临界带（24 个 Bark 带），逐带累加能量
   ``e[b] = sum(|X[k]|^2)``。
2. 掩蔽扩散通过对称扩展矩阵 ``S`` 完成：``m[b] = sum_j S[b][j] * e[j]``，
   与逐带暴力双重循环逐次累加的运算顺序一致，结果位级相同。
3. 掩蔽阈值 ``t[b] = max(m[b], ath[b])``，绝对听阈（Terhardt 安静听阈曲线，
   以 96 dB SPL 对应满刻度校准为线性能量）必然参与取最大。
4. 信掩比采用 dB 制并在 0 处截断，保证所有带上 ``smr >= 0``。
"""

import bisect
import math

# 采样率（Hz），谱线 k 的频率为 k * fs / (2 * bins)，覆盖 0..fs/2。
_FS = 44100.0

# Zwicker 临界带边界（Hz），25 条边界构成 24 个 Bark 带。
_BARK_EDGES = (
    20, 100, 200, 300, 400, 510, 630, 770, 920, 1080,
    1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300,
    6400, 7700, 9500, 12000, 15500,
)

# 扩展函数衰减时间常数（单位：临界带），核为 exp(-|i-j| / tau)。
_SPREAD_TAU = 2.0

# dB SPL 满刻度校准：96 dB SPL 对应线性能量 1.0。
_DB_SPL_REF = 96.0


def _terhardt_db(freq):
    """Terhardt 安静听阈曲线，返回频率 freq(Hz) 处的绝对听阈（dB SPL）。"""
    x = max(freq, 20.0) / 1000.0
    return (
        3.64 * math.pow(x, -0.8)
        - 6.5 * math.exp(-0.6 * (x - 3.3) ** 2)
        + 1.0e-3 * x ** 4
    )


def _ath_linear(freq):
    """绝对听阈的线性能量表示（与谱带能量同尺度）。"""
    return 10.0 ** ((_terhardt_db(freq) - _DB_SPL_REF) / 10.0)


class AudioPsy:
    """基于临界带与扩展函数的感知模型。

    Parameters
    ----------
    bins:
        谱线数（正整数）。非法值抛出可区分的异常：非整数 ``TypeError``、
        非正整数 ``ValueError``。
    """

    def __init__(self, bins):
        if isinstance(bins, bool) or not isinstance(bins, int):
            raise TypeError("bins must be an int, got %r" % (bins,))
        if bins <= 0:
            raise ValueError("bins must be positive, got %d" % (bins,))
        self.bins = bins

        # 谱线频率与临界带归属。
        self._freqs = [k * _FS / (2.0 * bins) for k in range(bins)]
        self._line_band = [self._band_index(f) for f in self._freqs]
        self._nbands = max(self._line_band) + 1

        # 每个临界带包含的谱线下标。
        members = [[] for _ in range(self._nbands)]
        for k, b in enumerate(self._line_band):
            members[b].append(k)
        self._members = members

        # 逐谱线绝对听阈，以及逐带绝对听阈（带内最敏感谱线决定）。
        self._line_ath = [_ath_linear(f) for f in self._freqs]
        band_ath = []
        for b in range(self._nbands):
            idx = members[b]
            if idx:
                band_ath.append(min(self._line_ath[k] for k in idx))
            else:
                center = 0.5 * (_BARK_EDGES[b] + _BARK_EDGES[b + 1])
                band_ath.append(_ath_linear(center))
        self._band_ath = band_ath

        # 对称、行和为 1 的扩展矩阵：初始为对称 Toeplitz 核，再做对称
        # Sinkhorn 缩放 S <- D*S*D（D 对角）。只计算上三角并镜像赋值，
        # 对称性逐位精确；收敛到双随机矩阵（对称矩阵行和即列和）。
        n = self._nbands
        spread = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                v = math.exp(-(j - i) / _SPREAD_TAU)
                spread[i][j] = v
                spread[j][i] = v
        for _ in range(1000):
            row_sums = [sum(row) for row in spread]
            if max(abs(s - 1.0) for s in row_sums) < 1e-14:
                break
            d = [1.0 / math.sqrt(s) for s in row_sums]
            scaled = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i, n):
                    v = spread[i][j] * d[i] * d[j]
                    scaled[i][j] = v
                    scaled[j][i] = v
            spread = scaled
        self._spread = spread

    @staticmethod
    def _band_index(freq):
        """按临界带边界表把频率映射到带号（0..23）。"""
        b = bisect.bisect_right(_BARK_EDGES, freq)
        return min(b, len(_BARK_EDGES) - 1)

    def _validate(self, spectrum):
        """校验输入谱并复制为 float 列表，非法情形抛出可区分异常。"""
        if not isinstance(spectrum, (list, tuple)):
            raise TypeError(
                "spectrum must be a list or tuple, got %s"
                % type(spectrum).__name__
            )
        n = len(spectrum)
        if n == 0:
            raise ValueError("spectrum must not be empty")
        if n != self.bins:
            raise ValueError(
                "spectrum length %d != bins %d" % (n, self.bins)
            )
        values = []
        for x in spectrum:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise TypeError("spectral value must be numeric, got %r" % (x,))
            fx = float(x)
            if math.isnan(fx) or math.isinf(fx):
                raise ValueError("spectral value must be finite")
            values.append(fx)
        return values

    def _band_energies(self, values):
        """按临界带计算能量 e[b] = sum |X[k]|^2。"""
        energy = [0.0] * self._nbands
        for k, amp in enumerate(values):
            energy[self._line_band[k]] += amp * amp
        return energy

    def _spread_bruteforce(self, energy):
        """逐带暴力扩散：m[b] = sum_j S[b][j] * e[j]（固定累加顺序）。"""
        spread = self._spread
        n = self._nbands
        out = [0.0] * n
        for i in range(n):
            row = spread[i]
            acc = 0.0
            for j in range(n):
                acc += row[j] * energy[j]
            out[i] = acc
        return out

    def masking(self, spectrum):
        """返回各临界带的掩蔽阈值（线性能量尺度）。

        阈值为扩散掩蔽能量与绝对听阈的逐带最大值，因此静默输入时阈值
        退化为绝对听阈，绝对听阈必然参与取最大。
        """
        values = self._validate(spectrum)
        energy = self._band_energies(values)
        spread = self._spread_bruteforce(energy)
        return [
            spread[b] if spread[b] > self._band_ath[b] else self._band_ath[b]
            for b in range(self._nbands)
        ]

    def smr(self, spectrum):
        """返回各临界带掩蔽后信掩比（dB），全部非负。

        ``smr[b] = max(0, 10*log10(e[b] / t[b]))``；零能量带直接取 0。
        """
        values = self._validate(spectrum)
        energy = self._band_energies(values)
        threshold = [
            max(s, a)
            for s, a in zip(self._spread_bruteforce(energy), self._band_ath)
        ]
        out = []
        for e, t in zip(energy, threshold):
            if e <= 0.0:
                out.append(0.0)
                continue
            db = 10.0 * math.log10(e / t)
            out.append(db if db > 0.0 else 0.0)
        return out

    def absolute_threshold(self, k):
        """第 k 条谱线频率处的绝对听阈（线性能量），返回 float。"""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("line index must be an int, got %r" % (k,))
        if not 0 <= k < self.bins:
            raise ValueError(
                "line index %d out of range [0, %d)" % (k, self.bins)
            )
        return float(self._line_ath[k])

    def spread_matrix(self):
        """返回扩展函数矩阵的副本（对称、每行和为 1）。"""
        return [row[:] for row in self._spread]
