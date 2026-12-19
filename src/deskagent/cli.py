"""DeskAgent command-line entry points."""

import json
from collections.abc import Callable
from contextvars import ContextVar

import typer

from deskagent.agent.core import ReactLoop
from deskagent.agent.state import advance
from deskagent.commands.grounding import register_grounding
from deskagent.commands.run import register_run
from deskagent.diagnostics import collect_environment
from deskagent.schemas import TaskState
from deskagent.schemas.action import Point

app = typer.Typer(add_completion=False, no_args_is_help=True)


_loop: ContextVar[ReactLoop | None] = ContextVar("offline_loop", default=None)


@app.callback()
def deskagent(ctx: typer.Context) -> None:
    """Inspect the environment or exercise a synthetic desktop offline."""
    # Resume in the same invocation only. Never share state between CLI runs.
    if ctx.invoked_subcommand == "run":
        token = _loop.set(None)
        ctx.call_on_close(lambda: _loop.reset(token))


def _offline_run(
    task: TaskState,
    *,
    dry_run: bool = True,
    cancelled: Callable[[], bool],
    pause_requested: Callable[[], bool],
    on_state: Callable[[TaskState], None],
) -> TaskState:
    loop = _loop.get()
    if loop is None:
        if not dry_run and task.instruction.strip().casefold() not in {
            "demo",
            "点亮方块",
        }:
            typer.echo("离线回放仅支持 run demo --replay。")
            return advance(task, status="FAILED", error="invalid_request")
        typer.echo("固定合成方块演示，仅使用内存画面和模拟点击。")
        try:
            from deskagent.commands.offline import square_loop
        except ImportError:
            return advance(task, status="FAILED", error="dependency_unavailable")
        loop = square_loop(task.instruction, replay=not dry_run)
        _loop.set(loop)
    return loop.run_task(
        task,
        dry_run=dry_run,
        cancelled=cancelled,
        pause_requested=pause_requested,
        on_state=on_state,
    )


def _locate(target: str) -> Point | None:
    from deskagent.commands.offline import locate_square

    typer.echo("固定合成画面，仅支持蓝色方块。")
    return locate_square(target)


register_run(app, run_task=_offline_run, replay_task=_offline_run)
register_grounding(app, locate=_locate)


@app.command()
def doctor(
    check_input_monitoring: bool = typer.Option(
        False,
        "--check-input-monitoring",
        help="Include the read-only input permission preflight.",
    ),
    check_baseline_imports: bool = typer.Option(
        False,
        "--check-baseline-imports",
        help="Probe imports for the verified baseline package versions.",
    ),
) -> None:
    """Print a JSON report with independent permission and dependency statuses."""
    report = collect_environment(
        check_input_monitoring=check_input_monitoring,
        check_baseline_imports=check_baseline_imports,
    )
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
