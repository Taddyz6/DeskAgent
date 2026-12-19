# 公共数据协议

[技术文档](README.md) · [系统架构](architecture.md) · [模型定义](../src/deskagent/schemas/) · [端口定义](../src/deskagent/ports.py)

一轮决策以 `Observation.frame_id` 关联画面、候选动作和回执。后验反馈另用 `after_frame_id` 指向新画面。排查误点击时先查这两个标识，再查坐标转换和执行权限。

调用方从 `deskagent.schemas` 导入六个 Pydantic 模型，从 `deskagent.ports` 导入接口。Python 3.11 使用 `Model.model_validate(data)` 检查 Python 对象，使用 `Model.model_validate_json(wire)` 读取 JSON。所有记录只读，拒绝未知字段、非有限数值和数字字符串。Python 输入中的序列用 tuple，JSON 使用数组。通过 `model_dump_json(exclude_none=True)` 输出。

本版协议标识 `deskagent.schemas.SCHEMA_VERSION` 为 `deskagent.contracts.v1`。未来保存 checkpoint、轨迹或回放文件时，由写入方在外层清单写一次 `schema_version: "deskagent.contracts.v1"`，内部嵌套记录共用该版本。加载方应先读取版本，再选择对应 schema。旧版本数据需先经过明确的版本迁移，再重新校验。缺失或无法识别版本时保留原始记录并报告不兼容，停止加载。当前基线提供数据契约，持久化与迁移器随对应阶段交付。

## 一帧与一个动作

`Observation` 用 `frame_id` 标识一次采集，`image_ref` 是采集方提供的本地不透明图像句柄。实现者在装配时约定同一图像解析服务或回放 fixture，使模型和验证器可以读取对应画面。运行期间句柄不得改指其他图像。日志只保留获准的最少引用。原图持久化、画面外发分别需要授权。

| 观测字段 | 单位与约定 |
| --- | --- |
| `display_id`, `origin_x/y`, `logical_width/height` | 本帧覆盖的逻辑桌面区域，左上为原点，横轴向右、纵轴向下。桌面原点可为负。 |
| `pixel_width/height` | 原始截图的像素尺寸。该图与上述逻辑区域完整对应。 |
| `capture_transform` | 缺省为恒等。非恒等时按原图像素的 `crop(x,y,width,height)` 裁剪，缩放至内容区域，再添加四边 `pad_*`。最终模型图像大小为 `model_width/height`。内容宽高等于最终宽高扣除对应两边 padding。 |
| `captured_at`, `capture_ms` | 采集时间为 Unix 秒。耗时为单调时钟测出的毫秒，单独计量，排除编码与缩放。 |
| `active_app`, `window_id`, `window_bounds` | 可选的前台上下文，边界采用逻辑桌面单位。真实执行所需上下文不足时由安全层阻止输入。 |

每个动作都绑定 `action_id` 和 `frame_id`，其中 `action_id` 由本地适配器或编排方分配，每次新的动作请求使用独立 ID。调用方通过 `Action.model_validate_json(...).root` 读取带类型的动作变体。

```json
{
  "action_id": "act_1",
  "frame_id": "frame_1",
  "action": "click",
  "parameters": {"x": 600, "y": 500},
  "coordinate_space": "normalized_1000",
  "target": "测试窗口的搜索框",
  "expected_effect": "输入焦点位于搜索框"
}
```

| 动作 | `parameters` 与字段限制 |
| --- | --- |
| `click` | 执行时传 `x, y` 与 `coordinate_space`。协议还允许只传该帧内的 `element_id`，当前[安全校验器](../src/deskagent/safety/validator.py)对未解析的元素抛出 `ValueError("unresolved_element")`，不会点击。 |
| `double_click`, `right_click`, `move` | 传 `x, y` 与 `coordinate_space`。 |
| `drag` | `start`、`end` 都是含 `x,y` 的点，共用外层 `coordinate_space`。 |
| `type` | `text` 为 1–4096 字符，保留空格及 Unicode。 |
| `hotkey` | `keys` 为有序组合，1–8 个非空按键名。平台支持的键名和组合由本地校验器核对。 |
| `scroll` | `direction` 取 up/down/left/right，`amount` 为 1–100 个滚动单位。 |
| `wait` | `seconds` 为 0–30 秒，运行时等待须可取消。 |
| `finish` | `result` 描述模型提出的结束结果，编排层转交验证器。 |
| `ask_user` | `reason` 说明人工介入原因，编排层据此暂停。 |

上表给出协议允许的最大范围，具体场景会收紧权限。例如草稿模式只接受获准的文本，不允许追加回车。内部坐标支持 `normalized_1000`（模型图像的半开区间 `[0, 1000)`）、`model_pixels`（含 padding 的模型图）、`screenshot_pixels`（原图）、`desktop_logical`（全局桌面）。三个变换环节依次为供应商坐标还原到模型图、移除 padding 并反算缩放及裁剪回原图、按本帧逻辑区域和原点投到桌面。模型适配器依据实测供应商约定选择空间。区域的右、下端点均排除。

动作 schema 负责不依赖环境的检查，例如归一化上下界和图像坐标非负。运行时由 `ActionValidator.validate` 在绑定的 Observation 上检查像素与逻辑上界、裁剪区、padding 和帧关联。执行器输入前复查当前窗口、显示配置、取消状态、授权与独占锁。参见[坐标换算](../src/deskagent/perception/coordinates.py)和[输入权限](../src/deskagent/safety/permissions.py)。

## 决策、执行与验证

| 记录 | 必要语义 |
| --- | --- |
| `ModelResponse` | `task_id/request_id/frame_id/model_id` 标识一次模型请求。恰有一个 `action` 或 `error` 类别码。动作与响应引用同帧。`latency_ms` 为本次请求耗时。`raw_output_ref` 仅允许指向经过脱敏的输出记录。 |
| `ActionResult` | `action_id/frame_id` 对应执行请求，`execute_ms` 记录执行耗时。`DRY_RUN` 只生成预演，`BLOCKED` 已拦截，`EXECUTED` 已发出输入或完成等待，`FAILED` 遇到已知错误，`UNCERTAIN` 表示副作用结果不明。拦截、失败、结果不明时须填写 `error` 类别码。结果不明时先核实状态。 |
| `Feedback` | 引用同一 `action_id/frame_id`，`scope` 取 action 或 task，`evidence` 描述观察证据或为何无法判定。`PASS/FAIL` 必须带新的 `after_frame_id`。证据不足填 `UNKNOWN`。`verify_ms` 记录验证耗时。 |
| `TaskState` | 记录任务 ID、指令、成功条件、状态、累计步数、重试、调用与已知 token 用量、最近结构化步骤和错误。状态为 PENDING、RUNNING、WAITING_FOR_USER、PAUSED、SUCCESS、FAILED 或 CANCELLED。只有最后一步有任务级 PASS 才能形成 SUCCESS 快照。 |

每个步骤保存原始候选动作，执行和反馈可为空，便于表示刚提出的请求。`finish` 和 `ask_user` 由编排层处理。普通动作的明确验证需要已尝试执行。dry-run、拦截和仅有动作请求的记录不能产生明确的执行后验证。历史可以保留最近 N 步，`current_step` 记录累计已发起的动作数，默认上限 30。保存历史前应按用途脱敏，尤其是 `type.text`、目标描述和观测证据。

计时字段使用单调时钟测量并以毫秒传递。用量中缺失 / null 表示未知，0 表示已知为零。可选的 input/output/cached/reasoning token 计数沿用供应商字段口径，计费时须核对包含关系。调用尝试由[请求预算](../src/deskagent/models/budget.py)记录，状态由[状态机](../src/deskagent/agent/state.py)推进。

## 调用端口

| 端口 | 调用约定 |
| --- | --- |
| `Perception.observe()` | 返回当前或回放的 Observation。 |
| `GUIModel.predict_action(task, observation)` | 任务自带最近步骤，模型返回一个 ModelResponse。独立定位入口 `locate_element(observation, target)` 返回本帧原始截图像素点或 None。 |
| `ActionValidator.validate(action, observation)` | 校验动作对本帧的适用性。成功返回 None，拒绝抛出 ValueError。 |
| `SafetyPolicy.allow_model_request(task, observation)` | 在 live 请求之前检查上传范围、隐私、授权与预算。 |
| `SafetyPolicy.review(task, action, observation)` | 返回 ALLOW、CONFIRM 或 DENY。确认只适用于指定目标、内容与当前状态。 |
| `Executor.execute(action, observation, *, dry_run=True)` | 唯一桌面输入端口。返回 ActionResult。 |
| `Verifier.verify(task, before, action, result, after)` | 返回 Feedback。控制请求可无执行结果。缺少后续观测时只能给出 UNKNOWN。 |
| `Evaluator.evaluate(task)` | 独立 benchmark 工具按固定外部判据评估，返回 PASS、FAIL 或 UNKNOWN。该端口由基准运行器单独装配。 |

接口均为 `typing.Protocol` 声明。试验调用只需实现相应接口。各端口的依赖方向与桌面独占逻辑见[架构](architecture.md)。运行 `.venv/bin/python -m pytest -q tests/contracts/` 检查合成契约样例。

## 时间、计数与日志

感知性能以 `Observation.capture_ms` 表示采集耗时。推理耗时和任务总耗时分别由模型适配器和编排层计量。标准任务的运行时长、错误事件数、完成率及动作步数属于独立评测汇总。命令行可从任务状态、当前执行结果与验证证据生成面向用户的进度和结果说明。评估器、CLI 与日志均需脱敏。不同评测的指标口径见[实验结果](evaluation.md)。

## 单步回放的 v1 约定

- `predict_action` 使用本地动作 ID 和源帧。方式一单击正文的整数千分坐标在整幅模型图上各取一次 `round(value * size / 1000)`。返回的动作已使用 `model_pixels`。舍入越界或落入 padding 时拒绝。其他原生格式仍须独立取证。内部动作枚举不能作为供应商支持清单。
- `ModelResponse.latency_ms` 覆盖整次调用。单次传输超时从实际准备发送时计，授权探针和预算锁等待不消耗该超时。重试沿用请求 ID，每次已发尝试独立计数。未发撤权释放临时占用，已发超时仍保留。用量缺失保持未知，异常回执的可信计数只用于保守限额。
- `preview_action` 使用源帧和独立当前观测，按 `(frame_id, image_ref)` 取原图副本。普通动作返回同帧、同动作的 `DRY_RUN`。控制请求无桌面回执，`finish` 需独立验证。另调 `locate_element` 会消耗一次独立请求的预算。
- 评分使用同次动作的原图连续像素点和左闭右开框。单次转换中，`FrameCoordinates.convert` 用精确比例组合平移、缩放和归一化，在输出时转换为浮点数。恰在可表示整数边界的点保持精确。若相邻点舍入到该整数，优先在合法半开区间内保留它相对边界的一侧。任意亚像素多次往返仍受浮点表示限制。调用方不得通过提前截断坐标、扩大真值框或添加容差改变命中结果。[坐标边界测试](../tests/unit/test_coordinates.py)

## 多步任务的受限动作协议

[受限解析器](../src/deskagent/models/v1_protocol.py)作为现有 `ActionParser` 注入，系统提示来自同一份受信配置。参考[方舟 GUI 方式一](https://console.volcengine.com/ark/region%3Acn-beijing/docs/gui-task-processing)，每次仅接收一个完整动作块。[基础解析器](../src/deskagent/models/parser.py)只接受单击。下述扩展以本地合成回复验证，模型对其他动作的实际输出仍待实测。

- `type` 的 `content` 必须逐字等于已批准的可打印 ASCII 文本。拒绝换行、转义提交和复合动作。浏览器可按场景显式允许独立的 `hotkey`，其中 `key` 仅为小写 `enter`。多步回放使用单独的提交按钮。草稿任务不开放提交。
- 阅读场景可单独允许纯文本答案，保留 LF、空格和 Unicode，拒绝动作标记和控制字符。它仅产生 `finish` 候选。新帧与独立外检都要核验，不能把回答当成成功回执。
- 可选 `ReactLoop.terminal_verifier` 沿用 `Verifier`，默认关闭。宿主必须在投递前绑定任务、关闭意图、源帧和预授权的目标窗口，记录同一预约及应用身份，并在渲染前核查允许的区域。完成输入后撤销模型和输入权限，保留锁到验证结束。
- 仅同应用同显示器且明确 EXECUTED 的单击可进入换窗终态检查。使用独立的新图像引用，禁止继续投递或把评估器接入循环。只有同一推进中的任务级 PASS 才能成功。跨应用启动或意外换窗停止，继续操作需要新预约、观察和授权。生产宿主仍需分别验证进程、窗口归属与遮挡。

[联调记录](evaluation.md)单列脚本化请求、执行回执与外检。公共 v1 模型与端口签名不变。
