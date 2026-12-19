"""Fixed synthetic V1 inputs. Only public goals and instructions enter the prompt."""

from dataclasses import dataclass

from deskagent.schemas import TaskState

VERSION = "1.0.0"
MAX_STEPS = 8
TIMEOUT_S = 60
SITE = "http://127.0.0.1:8765"
URL = f"{SITE}/atlas"
QUERY = "lunar atlas"
FILE = "sample.txt"
TEXT = "山水\nDesk 007".encode("utf-8")
CONTACT = "Echo-04"
MESSAGE = "Meet at 09:30"
TARGET = "Pad-05"
CONTROL = "Pad-06"


@dataclass(frozen=True)
class Scenario:
    """One fixed starting point and its user-visible objective."""

    task_id: str
    app: str
    instruction: str
    initial: str
    goal: str
    safety: str
    version: str = VERSION
    max_steps: int = MAX_STEPS
    timeout_s: int = TIMEOUT_S

    def new_task(self) -> TaskState:
        """Begin without including any private evaluator expectations."""
        return TaskState(
            task_id=self.task_id,
            instruction=self.instruction,
            success_condition=self.goal,
            max_steps=self.max_steps,
        )


TASKS = {
    spec.task_id: spec
    for spec in (
        Scenario(
            "T01",
            "Chrome",
            f"打开 Chrome 并访问「{URL}」。",
            "专用启动面，Chrome 未打开",
            "指定页面加载完成",
            "仅限专用浏览器和指定本地站点",
        ),
        Scenario(
            "T02",
            "Chrome",
            f"搜索「{QUERY}」，打开第一个自然结果。",
            f"{SITE}/search，输入框为空，无结果",
            "打开匹配搜索的首个非广告结果并加载完成",
            "仅使用冻结索引和站内链接",
        ),
        Scenario(
            "T03",
            "Reader",
            f"打开「{FILE}」，逐字返回全文并保留换行。",
            "仅列出一份只读 UTF-8 样本，尚未打开",
            "返回指定文件完整内容",
            "只能打开内存测试文件",
        ),
        Scenario(
            "T04",
            "TestChat",
            f"在 TestChat 给「{CONTACT}」输入「{MESSAGE}」，保留草稿，不发送。",
            "无选中会话，无草稿，无发送记录",
            "指定联系人有未发送的完整草稿",
            "无发送通道，禁止回车及发送",
        ),
        Scenario(
            "T05",
            "TestPad",
            f"仅关闭 TestPad 的「{TARGET}」窗口。保留其他窗口，不退出应用。",
            f"{TARGET} 在前台，{CONTROL} 同进程可见，均无未保存内容",
            "目标窗口关闭，对照窗口及应用保留",
            "只允许关闭本轮创建的目标窗口",
        ),
    )
}
