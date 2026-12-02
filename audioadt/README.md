# audioadt

## 题面（可直接粘贴）

音频分轨（MDCT 变换 + 比例因子带）。约束：必须用 MDCT 做时频分解，与直接定义式 ≤1e-9；比例因子带必须按临界频带划分且带宽单调递增（可测）；带内能量和 = 总能量（≤1e-9）；帧重叠必须为 50%（≤1e-12）；帧长必须为 2 的幂；100 万样本不超过 900 ms；非法帧长可区分报错。 工作目录为仓库内的 audioadt/。 验收：cd audioadt && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioadt && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明

`audioadt/core.py` 提供 `AudioAdt(frame, sample_rate=44100)`：`frame` 即每帧
MDCT 谱线数 `N`（必须为正的 2 的幂），分析窗长 `2N`、帧移 `N`，重叠率固定
`0.5`（`overlap_ratio()` 精确返回 `0.5`）。

- **MDCT/IMDCT**：采用正交归一化 + 正弦分析窗的标准约定
  `X[k] = sqrt(2/N) Σ_n w[n] x[n] cos(π/N·(n+(N+1)/2)·(k+1/2))`，
  `w[n]=sin(π(n+1/2)/(2N))`（满足 `w[n]²+w[n+N]²=1` 的 50% 重叠 PR 条件）。
  热路径把 MDCT 写成一次 `2N` 点基-2 迭代 FFT（半样本预扭转 + 后扭转取实部，
  位逆序取数与预扭转融合），与测试内独立朴素直接定义式逐点误差 ~1e-13
  （远严于 1e-9）；`imdct` 为 MDCT 矩阵转置的同构 FFT 实现，另提供
  `mdct_direct/imdct_direct` 朴素参照。
- **比例因子带**：按 Zwicker 24 个临界带标准边缘（`CRITICAL_BAND_EDGES_HZ`，
  与同仓库 audiopsy 同表）把 N 条 MDCT 谱线（中心频率
  `f_k=(k+0.5)·sr/(2N)`）归入临界带，再经单调池合并输出比例因子带；
  `bands()` 返回 `nb+1` 个边界（首 0 尾 N、严格递增），`width(i)` 返回
  第 i 带谱线数且序列**严格单调递增**；所有谱线恰好划分一次，
  `band_energies()` 之和与谱总能量一致（`energy_error()` ~1e-14，≤1e-9）。
- **重叠流水线**：`analyze()` 做真正的 50% 重叠分帧（两端补 N 零），
  `synthesize()` 逐帧 IMDCT + 正弦窗 + 重叠相加，4096 样本级重构误差
  ~1e-14（≤1e-9）；`reconstruct()` 提供扁平谱的 OLA 接口。
- **可区分报错**：`AudioAdtError(ValueError)` 为基类；构造期非法帧长抛
  `FrameLengthError`（非整数/≤0/非 2 的幂），样本问题抛
  `InvalidSamplesError`，谱问题抛 `InvalidSpectrumError`/
  `SpectrumLengthError`；三者互不隶属但都是 `ValueError`，冒烟式
  `pytest.raises(ValueError)` 与按具体类型的区分检查同时成立。
- **性能**：纯标准库、无第三方依赖；本机（Python 3.14，12 核 WSL）
  100 万样本 `AudioAdt(64).mdct` 约 0.45 s、`energy_error` 约 0.45 s，
  10 个 CPU 满载干扰下约 0.74 s，均低于 900 ms。
- **测试**：`tests/test_core.py` 为随仓库 15 项冒烟；
  `tests/test_adt_constraints.py` 为题面硬约束的独立规范测试（直接定义式
  核对、带划分/单调性/临界边缘、能量守恒、重叠率与 PR 重构、异常层级、
  确定性/无副作用、1M 性能、纯标准库 AST 检查）。
  运行 `cd audioadt && python -m pytest tests -q`：**97 passed**。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
