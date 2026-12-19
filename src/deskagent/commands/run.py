"""Register the task CLI and manage one interactive session around an injected loop."""

import os
import select
import signal
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from io import UnsupportedOperation
from threading import current_thread, main_thread
from time import monotonic
from types import FrameType
from typing import Protocol, TextIO
from uuid import uuid4

import typer
from pydantic import ValidationError
from rich.console import Console

from deskagent.agent.state import ERROR_CODES, advance
from deskagent.schemas import TaskState
from deskagent.schemas.action import Element
from deskagent.schemas.task import StepRecord
from deskagent.storage.logger import LogWriteError, RunLog


class _RunTask(Protocol):
    def __call__(
        self,
        task: TaskState,
        *,
        dry_run: bool = True,
        cancelled: Callable[[], bool],
        pause_requested: Callable[[], bool],
        on_state: Callable[[TaskState], None],
    ) -> TaskState: ...


_TERMINAL = {"SUCCESS", "FAILED", "CANCELLED"}
_ANSWER_LIMIT = 64
_SUMMARY = {
    "SUCCESS": "新帧验证通过，任务目标已达成。",
    "FAILED": "任务失败，已停止。",
    "WAITING_FOR_USER": "待确认，尚未完成任务。",
    "PAUSED": "任务已暂停。",
    "CANCELLED": "任务已取消。已发出的请求或操作可能仍会完成。",
}


def _element(step: StepRecord) -> str:
    request = step.action.root
    if request.action in {"finish", "ask_user"}:
        return "控制请求"
    if isinstance(request.parameters, Element):
        return "当前帧元素"
    if request.action in {"type", "hotkey"}:
        return "焦点控件"
    if request.action == "wait":
        return "无"
    if request.action == "scroll":
        return "滚动区域"
    return "画面坐标目标"


def _continue_before(deadline: float) -> bool:
    """Accept one complete line before the same absolute task deadline."""
    if monotonic() >= deadline:
        raise TimeoutError
    try:
        descriptor = sys.stdin.fileno()
    except UnsupportedOperation:
        # CliRunner and in-memory streams have no selectable descriptor.
        answer = sys.stdin.readline(_ANSWER_LIMIT + 1)
        return len(answer) <= _ANSWER_LIMIT and answer.strip().lower() == "c"

    # Readiness on a pipe promises a byte, not a line. Do not let a buffered
    # reader block on the rest of this line or prefetch the next decision.
    line = bytearray()
    while len(line) < _ANSWER_LIMIT:
        remaining = deadline - monotonic()
        if remaining <= 0 or not select.select([descriptor], [], [], remaining)[0]:
            raise TimeoutError
        char = os.read(descriptor, 1)
        if monotonic() >= deadline:
            raise TimeoutError
        if not char:
            return False
        if char == b"\n":
            return line.strip().lower() == b"c"
        line.extend(char)
    return False


class _Session:
    """Collect snapshots and control signals without taking action authority."""

    def __init__(
        self,
        task: TaskState,
        log: RunLog,
        *,
        timeout_s: int,
        interactive: bool,
        dry_run: bool,
    ) -> None:
        self.state = task
        self.log = log
        self.console = Console(markup=False, highlight=False)
        self.start = monotonic()
        self.deadline = self.start + timeout_s
        self.interactive = interactive
        self.dry_run = dry_run
        self.cancel = False
        self.pause = False
        self._actions: set[str] = set()
        self._frames: set[str] = set()
        self._resuming = False
        self._reported: TaskState | None = None

    def _signal(self, signum: int, frame: FrameType | None) -> None:
        if signum == signal.SIGINT:
            self.cancel = True
        else:
            self.pause = True

    @contextmanager
    def _signals(self) -> Iterator[None]:
        # Let LOOP finish accounting for in-flight requests. Restore normal
        # Ctrl-C behavior before waiting for a line of user input.
        previous = {}
        try:
            if current_thread() is main_thread():
                previous[signal.SIGINT] = signal.signal(signal.SIGINT, self._signal)
                if self.interactive:
                    previous[signal.SIGTSTP] = signal.signal(
                        signal.SIGTSTP, self._signal
                    )
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    def _cancelled(self) -> bool:
        return self.cancel or monotonic() >= self.deadline

    def _check_new_step(self, step: StepRecord) -> None:
        # Defense at reporting time. LOOP must check before dispatch and
        # reacquire observations, decisions and authorizations on re-entry.
        request = step.action.root
        prior = self.state.action_history
        previous = prior[-1].feedback if prior and not self._resuming else None
        reusable = previous.after_frame_id if previous else None
        after = step.feedback.after_frame_id if step.feedback else None
        if (
            request.action_id in self._actions
            or (request.frame_id in self._frames and request.frame_id != reusable)
            or (after is not None and after in self._frames)
        ):
            raise ValueError("stale action context")
        if self.dry_run and step.result and step.result.status == "EXECUTED":
            raise ValueError("unexpected execution receipt")
        self._actions.add(request.action_id)
        self._frames.add(request.frame_id)
        if after:
            self._frames.add(after)
        self._resuming = False

    def _on_state(self, state: TaskState) -> None:
        if state == self._reported or state == self.state:
            return
        state = TaskState.model_validate(state.model_dump(warnings=False))
        previous = self.state
        if (
            previous.status in _TERMINAL
            or state.task_id != previous.task_id
            or state.max_steps != previous.max_steps
            or state.instruction != previous.instruction
            or state.success_condition != previous.success_condition
            or state.api_calls < previous.api_calls
            or state.retry_count < previous.retry_count
        ):
            raise ValueError("inconsistent task snapshot")
        new_step = state.current_step != previous.current_step
        if (
            previous.status in {"PAUSED", "WAITING_FOR_USER"}
            and not self._resuming
            and (new_step or state.status not in {"FAILED", "CANCELLED"})
        ):
            raise ValueError("continuation requires consent")
        if not new_step and state.status == "SUCCESS":
            raise ValueError("cannot complete with old evidence")
        if new_step:
            self._check_new_step(state.action_history[-1])
        elif state.action_history != previous.action_history:
            raise ValueError("unexpected history replacement")
        self._reported = state
        if state.status in {"PAUSED", "WAITING_FOR_USER"}:
            self._resuming = False
        # Resolve a stop racing the final callback before publishing a terminal
        # snapshot. Keep any already-dispatched attempts and action receipts.
        if state.status != "RUNNING" and self._cancelled():
            reason = "cancelled" if self.cancel else "task_timeout"
            errors = state.errors
            if errors[len(previous.errors) :] != (reason,):
                errors += (reason,)
            state = TaskState.model_validate(
                state.model_dump()
                | {"status": "CANCELLED" if self.cancel else "FAILED", "errors": errors}
            )
        event = self.log.record(state, elapsed_ms=(monotonic() - self.start) * 1000)
        self.state = state
        self._display(state, new_step, event["error"])

    def _display(self, state: TaskState, new_step: bool, error: object) -> None:
        self.console.print(
            f"步骤 {state.current_step}/{state.max_steps} · {state.status}"
        )
        if new_step:
            step = state.action_history[-1]
            self.console.print(
                f"元素 {_element(step)} · 候选动作 {step.action.root.action}"
                f" · 执行 {step.result.status if step.result else '无回执'}"
            )
            feedback = step.feedback
            verdict = f"{feedback.scope} {feedback.verdict}" if feedback else "未验证"
            duration = (
                f"{step.elapsed_ms:.1f} ms" if step.elapsed_ms is not None else "未知"
            )
            self.console.print(f"验证 {verdict} · 步骤耗时 {duration}")
        if error:
            self.console.print(f"错误类别 {error}")

    def _stop(self, status: str, error: str) -> None:
        if self.state.status not in _TERMINAL:
            self._on_state(advance(self.state, status=status, error=error))

    def _resume(self) -> bool:
        if self.state.status not in {"PAUSED", "WAITING_FOR_USER"}:
            return False
        if not self.interactive or self.log.previews or self.log.uncertain:
            return False
        if self.state.current_step >= self.state.max_steps:
            self._stop("FAILED", "step_limit")
            return False
        self.console.print("输入 c 并回车以重新观察和校验授权，其他输入取消。")
        if not _continue_before(self.deadline):
            self._stop("CANCELLED", "cancelled")
            return False
        self.pause = False
        self._resuming = True
        return True

    def run(self, run_task: _RunTask) -> int:
        """Re-enter only on explicit consent, keeping the same budget and clock."""
        try:
            while True:
                if self._cancelled():
                    break
                with self._signals():
                    result = run_task(
                        self.state,
                        dry_run=self.dry_run,
                        cancelled=self._cancelled,
                        pause_requested=lambda: self.pause,
                        on_state=self._on_state,
                    )
                    self._on_state(result)
                if self._cancelled() or not self._resume():
                    break
            if self.cancel:
                self._stop("CANCELLED", "cancelled")
            elif self._cancelled():
                self._stop("FAILED", "task_timeout")
            elif self.state.status in {"RUNNING", "PENDING"}:
                limit = self.state.current_step >= self.state.max_steps
                self._stop("FAILED", "step_limit" if limit else "invalid_state")
        except (KeyboardInterrupt, EOFError):
            self.cancel = True
            self._stop("CANCELLED", "cancelled")
        except TimeoutError:
            if self.state.status in _TERMINAL:
                self.console.print("收尾超时，运行异常。")
                return 1
            self._stop("FAILED", "timeout")
        except LogWriteError:
            raise
        except Exception:
            # Opaque injected exceptions can contain requests, paths or secrets.
            if self.state.status in _TERMINAL:
                self.console.print("收尾异常，错误类别 backend_failure")
                return 1
            self._stop("FAILED", "backend_failure")
        return self._summary()

    def _summary(self) -> int:
        state = self.state
        elapsed_ms = (monotonic() - self.start) * 1000
        self.console.print(
            f"累计步骤 {state.current_step} · 预演 {self.log.previews}"
            f" · 回放执行 {self.log.replayed} · 真实执行 {self.log.executions}"
            f" · 真实输入 {self.log.inputs} · 结果不明 {self.log.uncertain}"
        )
        self.console.print(
            f"API 调用 {state.api_calls if self.log.live_api else 0}"
            f" · 模拟调用 {0 if self.log.live_api else state.api_calls}"
            f" · 重试 {state.retry_count}"
            f" · 总耗时 {elapsed_ms:.1f} ms"
        )
        if self.log.uncertain:
            self.console.print("操作结果不明，需人工核实，已停止自动重试。")
        if self.log.previews:
            self.console.print("仅预演，未验证任务完成。")
        prefix = "离线回放结果 · " if self.log.replay else ""
        self.console.print(prefix + _SUMMARY[state.status])
        if state.status == "CANCELLED":
            return 130
        if state.status == "FAILED" or self.log.uncertain:
            return 1
        if state.status == "SUCCESS" or self.log.previews:
            return 0
        return 3


def register_run(
    app: typer.Typer,
    *,
    run_task: _RunTask,
    replay_task: _RunTask | None = None,
    live_api_task: _RunTask | None = None,
    execute_task: _RunTask | None = None,
    live_execute_task: _RunTask | None = None,
    log_stream: TextIO | None = None,
) -> None:
    """Register an offline default and separately approved mode combinations.

    Each callable binds its own model, observation source and executor. The
    replay backend may only use synthetic frames and a fake executor.
    """

    # Reject surplus arguments ourselves so Typer never prints their values.
    @app.command("run", context_settings={"allow_extra_args": True})
    def run(
        ctx: typer.Context,
        instruction: str = typer.Argument(..., help="自然语言任务。"),
        dry_run: bool = typer.Option(False, "--dry-run", help="仅预演首步（默认）。"),
        live_api: bool = typer.Option(
            False, "--live-api", help="请求使用获准的真实模型。"
        ),
        execute: bool = typer.Option(
            False, "--execute", help="请求使用获准的真实桌面。"
        ),
        replay: bool = typer.Option(False, "--replay", help="使用独立的离线回放后端。"),
        max_steps: int = typer.Option(30, "--max-steps", min=1),
        timeout_s: int = typer.Option(
            180, "--timeout", min=1, help="总时限（秒），含暂停。"
        ),
        interactive: bool = typer.Option(
            False, "--interactive", help="Ctrl-Z 暂停，c 继续，Ctrl-C 取消。"
        ),
    ) -> None:
        """默认使用 mock 模型和 dry-run。Ctrl-C 请求取消。"""
        if ctx.args:
            ctx.fail("只接受一个任务参数，请用引号包住完整任务。")
        if not instruction.strip() or len(instruction) > 4096:
            raise typer.BadParameter("任务须包含非空白字符，且不超过 4096 个字符。")
        if (dry_run and execute) or (replay and (dry_run or execute or live_api)):
            raise typer.BadParameter("预演、执行和离线回放模式冲突。")

        backend = {
            (False, False): run_task,
            (True, False): live_api_task,
            (False, True): execute_task,
            (True, True): live_execute_task,
        }[live_api, execute]
        if replay:
            backend = replay_task
        if backend is None:
            typer.echo("未配置该模式获准的后端，已拒绝运行。", err=True)
            raise typer.Exit(2)
        try:
            task = TaskState(
                task_id=uuid4().hex,
                instruction=instruction,
                success_condition=instruction,
                max_steps=max_steps,
            )
        except ValidationError:
            raise typer.BadParameter("任务文本无效。") from None
        log = RunLog(
            error_codes=ERROR_CODES, stream=log_stream, replay=replay, live_api=live_api
        )
        session = _Session(
            task,
            log,
            timeout_s=timeout_s,
            interactive=interactive,
            dry_run=not (execute or replay),
        )
        model = "live-api" if live_api else "mock"
        mode = "离线回放" if replay else "真实桌面" if execute else "dry-run"
        session.console.print(f"模式 {model} · {mode}")
        try:
            code = session.run(backend)
        except LogWriteError:
            session.console.print("运行日志写入失败，已停止。")
            code = 1
        raise typer.Exit(code)
