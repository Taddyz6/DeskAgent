# 离线复现指南

[技术文档](README.md) · [结果与限制](evaluation.md)

在 Intel macOS 上使用 x86_64 CPython 3.11。命令从含 `pyproject.toml` 的源码根目录运行。安装后，以下演示和默认测试均可离线执行。无需配置 API 密钥或启动真实应用。

## 准备环境

```sh
python3.11 --version
python3.11 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-dev.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pip check
```

[开发依赖](../requirements-dev.txt)含测试框架、打包工具、图像库和 CLI 依赖。第二条安装命令把源码以可编辑方式注册到虚拟环境。`benchmarks` 和 `experiments` 都从源码运行，单独安装发行包无法获得全部实验文件。

[平台依赖](../requirements.txt)供额外的运行环境使用。离线示例无需原生输入后端或 AgentScope。可选的 AgentScope 适配器有独立的版本要求，见[上下文实现](../src/deskagent/agent/prompts.py)。

## 从预测到验证

```sh
.venv/bin/python -m deskagent grounding "blue square"
.venv/bin/python -m deskagent run demo
.venv/bin/python -m deskagent run demo --replay
```

1. 定位命令将合成图中心转换为原图像素点 (32, 32)。
2. 默认演示只产生单步预览。输出 `DRY_RUN`、`PAUSED` 和零次真实输入，属于预期行为。
3. 回放模式先报告 `action PASS`，再报告 `task PASS`。两次模拟点击后输出 `SUCCESS`。

缩短步数限制可以观察失败路径。下面的命令应报告 `step_limit`，以退出码 1 结束。

```sh
.venv/bin/python -m deskagent run demo --replay --max-steps 1
```

## 重现实验

```sh
.venv/bin/python -m benchmarks.evaluators.v1.batch
.venv/bin/python -m benchmarks.preflight.smoke
.venv/bin/python -m benchmarks.preflight.probes
```

| 命令末段 | 应检查的字段 | 解读 |
| --- | --- | --- |
| `batch` | `runs`、`outcomes`、`errors`、`api_calls` | 最后一行是 25 轮汇总。5 轮换窗暂停计入分母 |
| `smoke` | `status`、`verdict`、`released` | 逐场景核对循环、独立外检和会话释放。请求计数只含本地替身 |
| `probes` | `query`、`enter`、`read`、`draft` | 生成固定合成材料并输出内容指纹，不发送预测请求 |

要单独检查定位评分器，运行以下两条命令。检查 `(overall.hits, overall.total)`，开发集应为 `(5, 11)`，测试集应为 `(3, 5)`。输入来自[合成样本清单](../experiments/grounding/baseline/manifest.json)和手工构造的预测点，其中包含刻意设置的失败样本。

```sh
.venv/bin/python -m experiments.grounding.baseline score --split dev
.venv/bin/python -m experiments.grounding.baseline score --split test
```

## 测试与质量检查

```sh
.venv/bin/python -m pytest -q tests/contracts
.venv/bin/python -m pytest -q -rs
.venv/bin/python -m ruff format --check src scripts tests benchmarks experiments
.venv/bin/python -m ruff check src scripts tests benchmarks experiments
.venv/bin/python -m mypy src scripts
.venv/bin/python scripts/test_api.py
```

默认 pytest 设置排除 `live_gui`、`live_api` 和 `benchmark` 标记。缺少独立 SDK 环境时，相关测试会跳过，`-rs` 会给出原因。API 检查脚本在默认模式中使用固定回复。持续集成配置见[离线检查工作流](../.github/workflows/checks.yml)。

## 可选的本机诊断

```sh
.venv/bin/python -m deskagent doctor
.venv/bin/python scripts/check_environment.py --check-baseline-imports
```

Doctor 读取环境信息并在 macOS 上查询权限状态。退出码 0 只说明生成了报告。诊断可能包含机器信息，分享前请先脱敏。没有屏幕录制或辅助功能权限时，仍可运行上述离线任务。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到 `deskagent` | 确认执行的是当前虚拟环境中的 Python，并重新执行可编辑安装 |
| 找不到 `benchmarks` 或 `experiments` | 回到完整源码根目录，检查是否只复制了 `src` |
| 未得到任务成功，只有一次预演 | 核对命令是否包含 `--replay`，并使用 `demo` 或 `点亮方块` |
| 输入真实执行选项时被拒绝 | 当前 CLI 只装配离线入口。无需为了运行示例修改系统权限 |
| 同一批次耗时发生变化 | 时间由本地计时器测量。先比较结果分类和尝试次数，再比较同条件下的时间分布 |
