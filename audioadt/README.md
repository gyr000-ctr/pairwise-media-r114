# audioadt

## 题面（可直接粘贴）

音频分轨（MDCT 变换 + 比例因子带）。约束：必须用 MDCT 做时频分解，与直接定义式 ≤1e-9；比例因子带必须按临界频带划分且带宽单调递增（可测）；带内能量和 = 总能量（≤1e-9）；帧重叠必须为 50%（≤1e-12）；帧长必须为 2 的幂；100 万样本不超过 900 ms；非法帧长可区分报错。 工作目录为仓库内的 audioadt/。 验收：cd audioadt && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioadt && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
