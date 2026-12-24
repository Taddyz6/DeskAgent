"""DeskAgent 基础工具检查。使用锁定依赖与合成数据，不读 .env 或桌面。"""

import os
import platform
import subprocess
import sys
from importlib import metadata
from io import BytesIO, StringIO
from pathlib import Path


def require(condition: bool) -> None:
    """在普通模式和优化模式中执行相同的检查。"""
    if not condition:
        raise ValueError("unexpected test result")


def dependencies() -> str:
    """检查实际安装版本和依赖关系。"""
    folder = Path(__file__).resolve().parent / "locks"
    pins: dict[str, str] = {}
    for filename in ("requirements-dev.txt", "requirements.txt"):
        for line in (folder / filename).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                name, version = line.split("==")
                require(pins.setdefault(name, version) == version)
                require(metadata.version(name) == version)
    require(bool(pins))
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "pip",
            "--disable-pip-version-check",
            "check",
        ],
        capture_output=True,
        timeout=60,
        check=False,
    )
    require(result.returncode == 0)
    return f"{len(pins)} pinned versions matched | pip check OK"


def pixels() -> str:
    """从合成 BGRA 字节构造一帧，再做 PNG 往返。"""
    from mss.screenshot import ScreenShot
    from PIL import Image

    data = bytearray([255, 0, 0, 255] * 6)
    frame = ScreenShot.from_size(data, 3, 2)
    require(frame.pixel(1, 1) == (0, 0, 255))
    picture = Image.frombytes("RGB", (3, 2), frame.rgb)
    buffer = BytesIO()
    picture.save(buffer, "PNG")
    buffer.seek(0)
    with Image.open(buffer) as result:
        require(result.size == (3, 2) and result.tobytes() == picture.tobytes())
    return "3x2 synthetic BGRA -> RGB -> PNG | pixel (0, 0, 255)"


def vision() -> str:
    """对非空图案验证灰度、阈值和几何定位。"""
    import cv2
    import numpy as np

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[24:40, 24:40] = (255, 0, 0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    require(gray.shape == (64, 64) and gray.dtype == np.uint8)
    require(gray[0, 0] == 0 and gray[32, 32] == 29)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    box = cv2.boundingRect(mask)
    require(box == (24, 24, 16, 16) and cv2.countNonZero(mask) == 256)
    return f"64x64 BGR -> gray | box {box} | 256 px"


def config() -> str:
    """仅从字符串读取配置，并验证错误类型会被拒绝。"""
    import yaml
    from dotenv import dotenv_values
    from pydantic import TypeAdapter, ValidationError

    sample = dotenv_values(stream=StringIO("MODE=offline"), interpolate=False)
    require(sample.get("MODE") == "offline")
    adapter = TypeAdapter(dict[str, int])
    require(adapter.validate_python(yaml.safe_load("steps: 3")) == {"steps": 3})
    try:
        adapter.validate_python({"steps": "bad"})
    except ValidationError:
        return "dotenv + YAML + Pydantic | invalid integer rejected"
    raise ValueError("validation missing")


def sdk() -> str:
    """用 OpenAI 兼容 SDK 在本地解析构造的响应，不创建客户端。"""
    from openai.types.chat import ChatCompletion

    reply = ChatCompletion.model_validate(
        {
            "id": "local",
            "created": 0,
            "model": "offline",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "OK"},
                }
            ],
        }
    )
    require(reply.choices[0].message.content == "OK")
    return "synthetic ChatCompletion parsed | no API request"


def cli() -> str:
    """在内存中调用 CLI 并检查格式化输出。"""
    import pytest
    import typer
    from rich.console import Console
    from typer.testing import CliRunner

    app = typer.Typer()

    @app.command()
    def echo() -> None:
        Console(color_system=None).print("[bold]offline[/bold]")

    result = CliRunner().invoke(app, [])
    require(result.exit_code == 0 and result.stdout.strip() == "offline")
    require(0.1 + 0.2 == pytest.approx(0.3))
    return "Typer + Rich + pytest | output and comparison OK"


def dummy() -> str:
    """仅核对模拟驱动。禁止启动监听器或输入控制器。"""
    os.environ["PYNPUT_BACKEND"] = "dummy"
    for device in ("KEYBOARD", "MOUSE"):
        os.environ["PYNPUT_BACKEND_" + device] = "dummy"
    import pynput

    require(pynput is not None)
    for device in ("keyboard", "mouse"):
        require(f"pynput.{device}._dummy" in sys.modules)
        require(f"pynput.{device}._darwin" not in sys.modules)
    return "keyboard + mouse: dummy | no listener or input"


def main() -> int:
    """执行独立测试项，任一失败即返回非零。"""
    print(
        f"Python {platform.python_version()} | {platform.system()} "
        f"{platform.mac_ver()[0]} | {platform.machine()}"
    )
    cases = [
        ("Lock files", dependencies),
        ("MSS / Pillow", pixels),
        ("NumPy / OpenCV", vision),
        ("Config", config),
        ("OpenAI SDK", sdk),
        ("CLI", cli),
        ("pynput", dummy),
    ]
    failed = 0
    for name, check in cases:
        try:
            info = check()
        except (
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            AttributeError,
            ValueError,
            KeyError,
            subprocess.SubprocessError,
            metadata.PackageNotFoundError,
        ) as error:
            print(f"FAIL  {name:<16} {type(error).__name__}")
            failed += 1
        else:
            print(f"PASS  {name:<16} {info}")
    print(f"Checks: {len(cases) - failed} passed, {failed} failed")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
