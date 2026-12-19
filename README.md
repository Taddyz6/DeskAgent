# DeskAgent

**一个研究桌面智能体如何根据画面选择动作、再根据新画面判断任务是否完成的 Python 项目。**

[运行示例](#快速开始) · [系统架构](docs/architecture.md) · [数据协议](docs/interfaces.md) · [实验结果](docs/evaluation.md) · [技术文档](docs/README.md)

例如，助手要关闭两个窗口中的一个。系统发出点击后，另一个窗口来到前台。仅凭前台变化，无法判断目标窗口是关闭了、最小化了，还是失去了焦点。DeskAgent 会保留点击回执，停止继续输入，再根据获准读取的证据判断任务是否完成。

当前版本面向 **Intel macOS 和 Python 3.11**。命令行支持离线预演、合成画面多步回放和目标定位。真实模型在五类桌面任务上的端到端表现仍待验证。

## 快速开始

在源码根目录执行。安装依赖需要可用的 Python 包源。下面的演示无需 API 密钥、屏幕录制或辅助功能权限。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-dev.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m deskagent run demo --replay
```

终端会打印两次模拟点击的验证结果，不会弹出窗口。内存中的方块从蓝色变成橙色，再变成绿色。第一次检查动作效果，第二次检查任务目标，最终状态为 `SUCCESS`。可以再试下面两条命令。

```sh
.venv/bin/python -m deskagent run demo
.venv/bin/python -m deskagent grounding "blue square"
```

| 命令 | 观察结果 | 验证的能力 |
| --- | --- | --- |
| `run demo` | `DRY_RUN`，随后 `PAUSED` | 生成并校验一个候选动作，不投递输入 |
| `run demo --replay` | 两步后 `SUCCESS` | 从新画面验证动作效果和任务目标 |
| `grounding "blue square"` | 原图像素点 (32, 32) | 在 64 × 64 合成图上解析并回投坐标 |

三个例子都使用固定的离线输入。当前 CLI 拒绝启用真实 API 或桌面执行。更多命令和故障排查见[复现指南](docs/reproduction.md)。

## 一轮动作如何完成

```mermaid
flowchart LR
    A[采集画面] --> B[生成单个候选动作]
    B --> C{校验帧和授权}
    C -->|通过| D[执行或预演]
    C -->|拒绝| G[停止或等待确认]
    D -->|已执行| E[重新观察]
    D -->|预演或结果不明| G
    E --> F{验证结果}
    F -->|动作达到预期| A
    F -->|任务目标满足| H[成功]
    F -->|证据不足或失败| G
```

[循环](src/deskagent/agent/core.py)决定何时进入下一步。[执行器](src/deskagent/control/executor.py)在投递前复查授权和焦点。[独立评估器](benchmarks/evaluators/v1/checks.py)在循环结束后检查应用状态，评分结果不参与模型决策。图中展示普通输入路径，结束请求和人工确认见[协议说明](docs/interfaces.md)。

## 实验概览

| 实验 | 结果 | 适用范围 |
| --- | --- | --- |
| 静态目标定位 | 180 次预测中 174 次命中 | 历史实测，7 张固定 macOS 画面，60 个目标各测 3 次 |
| 五类基础任务 | 25 轮合成回放中 20 轮通过、5 轮暂停 | 每类 5 轮，关闭窗口后证据不足的轮次保留在分母中 |
| 组件联合预演 | 5 个场景各通过 1 次 | 固定回复、内存设备和额外的可见窗口列表，单独统计 |

三组实验分别衡量定位、任务完成和组件协作。请参阅[逐项结果与局限](docs/evaluation.md)，尤其是关窗任务为何出现两种结果。

## 工程目录

```text
DeskAgent/
├── src/deskagent/     Python 包，包含 CLI、感知、模型、循环、控制和验证
├── tests/             单元、契约、集成测试和合成素材
├── benchmarks/        任务场景、独立评分和组件联调
├── experiments/       定位实验、评分方法及样本定义
├── scripts/           环境诊断和模型协议检查
├── configs/           实验配置快照
├── docs/              技术文档入口
├── .github/workflows/ 自动检查流程
├── pyproject.toml     打包、测试和静态检查配置
├── requirements.txt   平台相关的运行依赖
└── requirements-dev.txt  离线开发与测试依赖
```

[查看模块依赖与代码入口](docs/architecture.md) · [运行测试与质量检查](docs/reproduction.md#测试与质量检查)
