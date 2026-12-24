"""在独立的 PyAutoGUI 环境核对依赖。默认不加载桌面后端。"""

import argparse
import importlib.metadata as metadata
import re
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """区分包一致性检查和可选的 macOS 原生后端导入。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--import-backend",
        action="store_true",
        help="需先获准读取本机显示几何。只导入原生后端，不采屏或操作键鼠。",
    )
    args = parser.parse_args()
    lock = (
        Path(__file__).resolve().parent / "locks" / "pyautogui-0.9.54-constraints.txt"
    )
    count = 0
    for row in lock.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        match = re.fullmatch(r"([\w.-]+)==([\d.]+) --hash=sha256:[0-9a-f]{64}", row)
        if not match or metadata.version(match[1]) != match[2]:
            raise ValueError("lock or installed version mismatch")
        count += 1
    if count != 13:
        raise ValueError("wrong package count")
    print(f"PASS  Versions        {count} installed distributions match the lock")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "pip",
            "--disable-pip-version-check",
            "check",
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    print("PASS  Dependencies    pip check | exit 0")
    dist = metadata.distribution("pyautogui")
    adapter = dist.locate_file("pyautogui/_pyautogui_osx.py")
    if not adapter.is_file():
        raise FileNotFoundError("no macOS backend")
    print(f"PASS  PyAutoGUI       {dist.version} | macOS backend file present")
    if args.import_backend:
        if sys.platform != "darwin":
            raise ValueError("macOS only")
        import pyautogui

        module = pyautogui.platformModule
        if (
            module.__name__ != "pyautogui._pyautogui_osx"
            or not Path(module.__file__)
            .resolve()
            .is_relative_to(Path(sys.prefix).resolve())
            or module.Quartz is not sys.modules["Quartz"]
        ):
            raise ValueError("unexpected native module")
        print("PASS  Native import   PyAutoGUI + Quartz | import only")
    else:
        print("SKIP  Native import   not requested | metadata and files only")
    print("SKIP  Desktop I/O     no capture, keyboard, or mouse actions")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        metadata.PackageNotFoundError,
        subprocess.SubprocessError,
    ) as error:
        print("FAIL  Native environment:", type(error).__name__)
        sys.exit(1)
