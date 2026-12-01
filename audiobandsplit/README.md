# audiobandsplit

## 题面（可直接粘贴）

频带分解重构（正交镜像滤波 + 完美重构）。约束：必须用正交镜像滤波器组做二分频，分解再合成后与输入逐样本一致（≤1e-9，完美重构）；滤波器组必须满足功率互补（≤1e-9）；各带能量之和等于总能量（≤1e-9）；层数增加时频带数为 2^层数（≤1e-12）；100 万样本不超过 900 ms；非法层数与非法滤波器长度可区分报错。 工作目录为仓库内的 audiobandsplit/。 验收：cd audiobandsplit && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiobandsplit && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
