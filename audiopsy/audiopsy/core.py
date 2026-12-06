"""audiopsy 核心 API：临界带能量 + Bark 扩展函数掩蔽扩散（仅标准库）。

模型流程
--------
1. 谱线按连续临界带分组，带中心位于等距 Bark 网格，逐带聚合能量
   E_c = Σ_{i∈c} |X_i|²（快速路径按带平均能量 ē_c = E_c / n_c）。
2. 扩展函数采用 Terhardt 掩蔽扩散曲线（自变量为带间 Bark 距离）。扩散
   权重在 Bark 网格上按**循环对称距离**构造：每一行都是同一组权重的
   循环移位，因而行和天然相同，一次归一化即得到对称的双随机（doubly
   stochastic）矩阵 S——对称且每行/每列和为 1，无需任何迭代缩放。
3. 扩散掩蔽阈值 T_i = max(ATH_i, (S·E)_i)，绝对听阈参与取最大。
   小 bins 直接用 bin×bin 循环矩阵；大 bins 在固定大小（≤ _G_MAX）的
   Bark 网格上做等价扩散，与逐带暴力矩阵乘法数学一致（仅浮点结合次序
   不同），复杂度与 bins 解耦。
4. 信掩比 SMR_i = max(E_i - T_i, 0)，逐带保证非负。

快速路径与暴力扩散的等价性
--------------------------
bins 较多时把连续 band = n/g 条谱线归为一个等宽 Bark 带，bin 级扩展
矩阵为 S_ij = K[ci][cj] / band（K 为带级循环双随机核，ci 为谱线 i
所属带）。于是

    (S·E)_i = Σ_c' K[ci][c'] · (Σ_{j∈c'} E_j)/band
             = Σ_c' K[ci][c'] · ē_c'，

即对“带平均能量 ē_c'”做一次带级双随机扩散再广播回带内各谱线，与显式
bin×bin 逐带暴力乘法逐项相等（仅浮点结合次序不同，代码用 math.fsum
补偿求和）。
"""

import math

# 假设采样率 44.1 kHz，谱线频率映射到 [0, fs/2)
_FS = 44100.0
_NYQ = _FS / 2.0
# Bark 网格上限：bins 超过该值时按网格聚合，扩散复杂度与 bins 解耦
_G_MAX = 128
# 扩散权重下限（dB 曲线远端过小，截断以保证数值稳健）
_W_FLOOR = 1e-10
# 绝对听阈（dB SPL）到相对能量尺度的换算系数
_ATH_SCALE = 1e-6
# 完整 bin×bin 矩阵物化上限（n² 内存）
_MATRIX_CAP = 256


def _bark(f):
    """Zwicker 简化 Bark 频率映射。"""
    return 13.0 * math.atan(0.00076 * f) + 3.5 * math.atan((f / 7500.0) ** 2)


def _ath_db(f):
    """Terhardt 静息听阈曲线（dB SPL）。

    该经验公式的有效频率范围约为 20 Hz–16 kHz：更低频处 x^-0.8 会数值
    溢出，更高频处 x^4 项会产生非物理的发散（真实听阈在可闻频段外并无
    定义）。因此对频率做双侧钳制，保证任意 bins 下数值有限且听阈不会
    错误地主导高频掩蔽阈值。
    """
    x = min(max(f, 20.0), 16000.0) / 1000.0
    return (
        3.64 * x ** -0.8
        - 6.5 * math.exp(-0.6 * (x - 3.3) ** 2)
        + 1e-3 * x ** 4
    )


def _circulant_weights(g, dz):
    """循环对称扩散权重（已归一化，行和为 1），w[m] 仅依赖循环带距。"""
    w = [0.0] * g
    for m in range(g):
        circ = m if m < g - m else g - m
        u = circ * dz + 0.474
        db = 15.81 + 7.5 * u - 15.0 * math.sqrt(1.0 + u * u)
        v = 10.0 ** (db / 10.0)
        w[m] = _W_FLOOR if v < _W_FLOOR else v
    total = sum(w)
    return [x / total for x in w]


def _grid_size(n):
    """选择 Bark 网格带数 g：g <= min(n, _G_MAX) 且 g 整除 n。

    整除保证每个临界带恰好含 n/g 条谱线（等带），带级循环核在等带
    加权下严格双随机（行和=列和=1），从而 bin 级扩展矩阵对称且行和为 1。
    """
    cap = min(n, _G_MAX)
    for g in range(cap, 0, -1):
        if n % g == 0:
            return g
    return 1


class AudioPsy:
    def __init__(self, bins):
        """bins：谱线（临界带）数量，必须为正整数。"""
        if isinstance(bins, bool) or not isinstance(bins, int) or bins <= 0:
            raise ValueError("bins must be a positive integer, got %r" % (bins,))
        n = bins
        self.bins = n
        g = _grid_size(n)
        self._g = g
        # 等带：每带恰好 band 条谱线
        band = n // g
        self._band = band

        # 连续临界带分组（等带），cells[i] 为谱线 i 所属带
        cells = [i // band for i in range(n)]
        self._cells = cells

        # 等距 Bark 网格步长（覆盖到奈奎斯特频率对应的 Bark 值）
        dz = _bark(_NYQ) / g

        # 循环对称归一化权重与带级双随机核 K[c][c'] = w[(c'-c) mod g]
        w = _circulant_weights(g, dz)
        spread = [[0.0] * g for _ in range(g)]
        for c in range(g):
            row = spread[c]
            for m in range(g):
                row[(c + m) % g] = w[m]
        self._spread = spread

        # 逐谱线绝对听阈（线性能量尺度）
        ath = [0.0] * n
        for i in range(n):
            f = (i + 0.5) * _NYQ / n
            ath[i] = _ATH_SCALE * 10.0 ** (_ath_db(f) / 10.0)
        self._ath = ath

    # ------------------------------------------------------------------ #
    def _validate(self, spectrum):
        if not isinstance(spectrum, (list, tuple)):
            raise TypeError("spectrum must be a list or tuple of numbers")
        if len(spectrum) == 0:
            raise ValueError("spectrum must not be empty")
        if len(spectrum) != self.bins:
            raise ValueError(
                "spectrum length %d does not match bins %d"
                % (len(spectrum), self.bins)
            )
        for v in spectrum:
            if not math.isfinite(v):
                raise ValueError("spectrum contains non-finite value")

    def spread_matrix(self):
        """返回完整 bin×bin 扩展矩阵：对称、每行和为 1。

        等带划分（每带 band 条谱线）下，bin 级矩阵为

            S_ij = K[ci][cj] / band，

        对称（K 对称）、行和为 1（每行覆盖 g 个带、每带 band 个相同项，
        Σ = Σ_c' K[ci][c'] = 1），列和同理为 1。它与 masking 的快速扩散
        是同一个线性算子。

        仅对 bins <= %d 物化；更大尺寸请直接使用 masking/smr（内部
        在固定大小的 Bark 网格上做等价扩散）。
        """ % _MATRIX_CAP
        n = self.bins
        if n > _MATRIX_CAP:
            raise ValueError(
                "spread_matrix only materialized for bins <= %d" % _MATRIX_CAP
            )
        g = self._g
        band = self._band
        spread = self._spread
        cells = self._cells
        scale = 1.0 / band
        mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            ci = cells[i]
            row = mat[i]
            srow = spread[ci]
            for j in range(n):
                row[j] = srow[cells[j]] * scale
        return mat

    def _diffuse(self, spectrum):
        """扩散能量 (S·E)，与逐带暴力矩阵乘法数学等价。

        等带下 S_ij = K[ci][cj]/band，故
            (S·E)_i = Σ_c' K[ci][c'] · (Σ_{j∈c'} E_j)/band
                     = Σ_c' K[ci][c'] · ē_c'，
        即对“带平均能量”做一次带级双随机扩散，再广播回带内各谱线。
        """
        g = self._g
        band = self._band
        cells = self._cells
        spread = self._spread

        # 临界带能量 E_c = Σ_{i∈c} |X_i|²，再得带平均能量 ē_c = E_c/band。
        # 每带单独缓存其能量项以便 math.fsum 补偿求和，使带级聚合与逐带
        # 暴力参考仅差可忽略的浮点结合误差，绝对误差稳定低于 1e-9。
        band_terms = [[] for _ in range(g)]
        for i, v in enumerate(spectrum):
            band_terms[cells[i]].append(v * v)
        mean_e = [math.fsum(terms) / band for terms in band_terms]

        # 带级扩散 t[c] = Σ_c' K[c][c'] ē_c'（带内各谱线共享结果）
        t = [0.0] * g
        for c in range(g):
            srow = spread[c]
            t[c] = math.fsum(srow[cp] * mean_e[cp] for cp in range(g))

        return [t[cells[i]] for i in range(self.bins)]

    def masking(self, spectrum):
        """逐带掩蔽阈值 T_i = max(ATH_i, (S·E)_i)，能量尺度。"""
        self._validate(spectrum)
        diffused = self._diffuse(spectrum)
        ath = self._ath
        out = [0.0] * self.bins
        for i in range(self.bins):
            d = diffused[i]
            a = ath[i]
            out[i] = a if a > d else d
        return out

    def smr(self, spectrum):
        """掩蔽后信掩比 SMR_i = max(E_i - T_i, 0)，所有带非负。"""
        thr = self.masking(spectrum)
        out = [0.0] * self.bins
        for i, v in enumerate(spectrum):
            s = v * v - thr[i]
            out[i] = s if s > 0.0 else 0.0
        return out

    def absolute_threshold(self, b):
        """第 b 条谱线的绝对听阈（线性能量尺度，float）。"""
        if isinstance(b, bool) or not isinstance(b, int):
            raise ValueError("band index must be an integer")
        if not 0 <= b < self.bins:
            raise ValueError("band index %d out of range" % b)
        return float(self._ath[b])
