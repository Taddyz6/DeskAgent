"""Register a single read-only localization request on a host-approved frame."""

from collections.abc import Callable
from time import monotonic

import typer
from rich.console import Console

from deskagent.schemas.action import Point


def register_grounding(
    app: typer.Typer,
    *,
    locate: Callable[[str], Point | None],
    live_locate: Callable[[str], Point | None] | None = None,
) -> None:
    """Bind mock and optional authorized model lookups without an executor.

    The host binds each model's locate_element to a permitted replay frame
    and checks the screenshot bounds before returning a point.
    """

    # Reject surplus arguments ourselves so Typer never prints their values.
    @app.command("grounding", context_settings={"allow_extra_args": True})
    def grounding(
        ctx: typer.Context,
        target: str = typer.Argument(..., help="要定位的元素描述。"),
        live_api: bool = typer.Option(
            False, "--live-api", help="仅使用另行获准的真实模型后端。"
        ),
    ) -> None:
        """在获准的回放帧上定位一次。默认 mock，仅预演，不操作桌面。"""
        if ctx.args:
            ctx.fail("只接受一个目标参数，请用引号包住完整描述。")
        console = Console()
        if not target.strip() or len(target) > 4096:
            console.print("目标描述须包含非空白字符，且不超过 4096 个字符。")
            raise typer.Exit(2)
        try:
            target.encode("utf-8")
        except UnicodeEncodeError:
            raise typer.BadParameter("目标文本无效。") from None
        lookup = live_locate if live_api else locate
        if lookup is None:
            console.print("未配置获准的真实模型后端，已拒绝 --live-api。")
            raise typer.Exit(2)

        mode = "live-api" if live_api else "mock"
        console.print(f"定位预演 · {mode} · dry-run")
        start = monotonic()
        try:
            candidate = lookup(target)
            if not isinstance(candidate, Point):
                raise ValueError("missing point")
            point = Point.model_validate(dict(candidate))
            if point.x < 0 or point.y < 0:
                raise ValueError("negative coordinate")
        except KeyboardInterrupt:
            console.print("定位已取消。已发出的请求可能仍会完成。")
            raise typer.Exit(130) from None
        except TimeoutError:
            console.print("定位超时，已停止。")
            raise typer.Exit(1) from None
        except Exception:
            # The injected lookup may include private data in arbitrary errors.
            console.print("定位失败，未获得有效的原图像素点。")
            raise typer.Exit(1) from None

        elapsed_ms = (monotonic() - start) * 1000
        console.print(f"原图像素点 ({point.x}, {point.y}) · 耗时 {elapsed_ms:.1f} ms")
