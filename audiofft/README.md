# audiofft

## 题面（可直接粘贴）

分块 FFT（位反转 + 蝶形 + 实数优化）。约束：必须实现基 2 迭代 FFT（位反转重排 + 蝶形），与朴素 DFT 逐点差 ≤1e-9；必须利用实信号共轭对称只算一半（计算的蝶形级数可测）；非 2 的幂长度必须按零填充到下一个 2 的幂并标记（可测）；逆变换往返 ≤1e-9；100 万样本不超过 900 ms；非法长度（0）可区分报错。 工作目录为仓库内的 audiofft/。 验收：cd audiofft && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiofft && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
