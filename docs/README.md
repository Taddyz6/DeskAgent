# 技术文档

从[项目首页](../README.md)运行两步回放后，可以沿着一条动作记录阅读实现。

| 想回答的问题 | 从哪里开始 | 可以核对的代码 |
| --- | --- | --- |
| 如何在本机复现实验？ | [环境、命令和预期输出](reproduction.md) | [命令注册](../src/deskagent/cli.py) |
| 谁能请求模型，谁能发出输入？ | [系统架构](architecture.md) | [端口定义](../src/deskagent/ports.py) |
| 怎样确认动作属于当前画面？ | [字段、坐标与状态约束](interfaces.md) | [契约测试](../tests/contracts/test_protocol.py) |
| 任务结束后如何判断成功？ | [实验设计与结果](evaluation.md) | [独立评分](../benchmarks/evaluators/v1/checks.py) |

## 跟踪一次关窗操作

1. [任务定义](../benchmarks/tasks/v1/catalog.py)要求关闭指定窗口，同时保留对照窗口和应用进程。
2. [控制策略](../benchmarks/tasks/v1/replay.py)核对目标、当前帧和允许的控件。执行器只处理本轮获准的一条动作。
3. [循环](../src/deskagent/agent/core.py)检查新帧。默认遇到前台窗口变化就暂停。对照实验在输入前绑定一个只读的终态验证器。
4. [联调宿主](../benchmarks/preflight/host.py)在同一预约内读取新窗口的可见列表。独立评估器稍后核对窗口清单和步骤记录。
5. [换窗回归测试](../tests/integration/test_p3_terminal.py)和[宿主测试](../tests/integration/test_p3_preflight.py)覆盖失焦、最小化、窗口替换、撤权等反例。

阅读结果时，请先区分静态图片上的定位预测、内存中的模拟动作和真实设备上的输入。三者使用不同的证据和分母。
