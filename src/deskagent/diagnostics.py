"""Read-only host, Python, distribution and macOS permission diagnostics."""

import ctypes
import os
import platform
import re
import shutil
import site
import struct
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import TypedDict


_PACKAGES = (
    "mss",
    "Pillow",
    "pyautogui",
    "pynput",
    "openai",
    "python-dotenv",
    "pydantic",
    "PyYAML",
    "pytest",
    "typer",
    "rich",
    "numpy",
    "opencv-python",
    "agentscope",
)
# Exact releases with verified non-interactive imports in the P0 Intel baseline.
_BASELINE_IMPORTS = {"pydantic": "2.14.4", "pytest": "9.2.0"}
_OPENCV_DISTRIBUTIONS = (
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
)
_FRAMEWORKS = "/System/Library/Frameworks"


class _CondaInventory(TypedDict):
    registry: str
    environments: list[dict[str, object]]


class EnvironmentReport(TypedDict):
    """Sections of the serializable Doctor report returned by collect_environment."""

    target_status: str
    host: dict[str, object]
    python: dict[str, object]
    conda: _CondaInventory
    packages: dict[str, dict[str, object]]
    agentscope_smoke: dict[str, str]
    permissions: dict[str, str]
    permission_guidance: str


def _sysctl(key: str) -> str | None:
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", key],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            check=True,
        )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _number(value: str | None) -> int | None:
    return int(value) if value and value.isascii() and value.isdecimal() else None


def _conda_version(prefix: Path, package: str) -> str | None:
    """Read the version encoded in installed conda-meta record filenames."""
    matches = list((prefix / "conda-meta").glob(f"{package}-[0-9]*-*.json"))
    if len(matches) == 1:
        return _public_version(matches[0].name.split("-")[1])
    return None


def _conda_inventory() -> _CondaInventory:
    # 'conda env list' can prune stale registry entries. Read the registry directly.
    registry = Path.home() / ".conda/environments.txt"
    prefixes: set[Path] = set()
    try:
        prefixes.update(
            Path(line)
            for line in registry.read_text().splitlines()
            if Path(line).is_absolute()
        )
        registry_status = "READ"
    except FileNotFoundError:
        registry_status = "MISSING"
    except (OSError, UnicodeError):
        registry_status = "UNKNOWN"

    active = os.environ.get("CONDA_PREFIX")
    executable = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if active and Path(active).is_absolute():
        prefixes.add(Path(active))
    if executable and Path(executable).is_absolute():
        prefixes.add(Path(executable).parent.parent)
    prefixes.add(Path(sys.base_prefix))
    environments: list[dict[str, object]] = []
    for prefix in sorted(prefixes):
        try:
            if (prefix / "conda-meta/history").is_file():
                environments.append(
                    {
                        "id": len(environments) + 1,
                        "shell_active": str(prefix) == active,
                        "python_version": _conda_version(prefix, "python"),
                        "conda_version": _conda_version(prefix, "conda"),
                    }
                )
        except OSError:
            registry_status = "UNKNOWN"
    return {"registry": registry_status, "environments": environments}


def _public_version(value: str | None) -> str | None:
    # Drop local build identifiers, paths and malformed metadata.
    release = (value or "").partition("+")[0]
    pattern = r"(?:\d+!)?\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
    if len(release) <= 64 and re.fullmatch(pattern, release, re.ASCII):
        return release
    return None


def _installed_versions() -> dict[str, str | None] | None:
    """Read distribution metadata from interpreter site directories only."""
    try:
        paths = site.getsitepackages()
    except OSError:
        return None

    versions: dict[str, str | None] = {}
    for name in set(_PACKAGES).union(_OPENCV_DISTRIBUTIONS):
        try:
            dist = next(iter(metadata.distributions(name=name, path=paths)), None)
            if dist is not None:
                versions[name] = dist.version
        except (OSError, UnicodeError):
            versions[name] = None
    return versions


def _import_status(module: str) -> str:
    # Bound the runtime and suppress arbitrary module output from the public report.
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import importlib, sys; importlib.import_module(sys.argv[1])",
                module,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={"PATH": os.defpath},
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "UNKNOWN"
    return "PASS" if result.returncode == 0 else "FAIL"


def _package_check(
    name: str, versions: dict[str, str | None] | None, *, check_baseline_imports: bool
) -> dict[str, object]:
    if versions is None:
        return {"distribution": name, "version": None, "import_status": "UNKNOWN"}
    candidates = _OPENCV_DISTRIBUTIONS if name == "opencv-python" else (name,)
    installed = {key: versions[key] for key in candidates if key in versions}
    if not installed:
        return {"distribution": name, "version": None, "import_status": "MISSING"}
    if len(installed) > 1:
        # All four wheels provide cv2; a single import cannot identify the owner.
        return {
            "candidates": {
                key: _public_version(value) for key, value in installed.items()
            },
            "version": None,
            "import_status": "AMBIGUOUS",
        }
    distribution, version = installed.popitem()
    status = "NOT RUN"
    if (
        check_baseline_imports
        and version is not None
        and _BASELINE_IMPORTS.get(distribution) == version
    ):
        status = _import_status(distribution)
    return {
        "distribution": distribution,
        "version": _public_version(version),
        "import_status": status,
    }


def _preflight(framework: str, symbol: str) -> str:
    try:
        library = ctypes.CDLL(f"{_FRAMEWORKS}/{framework}.framework/{framework}")
        check = getattr(library, symbol)
        check.argtypes = []
        check.restype = (
            ctypes.c_ubyte if symbol == "AXIsProcessTrusted" else ctypes.c_bool
        )
        value = check()
    except (OSError, AttributeError, ctypes.ArgumentError):
        return "UNKNOWN"
    return {0: "BLOCKED", 1: "GRANTED"}.get(value, "UNKNOWN")


def _permissions(system: str, check_input_monitoring: bool) -> dict[str, str]:
    checks = {
        "screen_recording": ("CoreGraphics", "CGPreflightScreenCaptureAccess"),
        "accessibility": ("ApplicationServices", "AXIsProcessTrusted"),
    }
    if check_input_monitoring:
        checks["input_monitoring"] = ("CoreGraphics", "CGPreflightListenEventAccess")
    result = {
        name: _preflight(*args) if system == "Darwin" else "UNKNOWN"
        for name, args in checks.items()
    }
    result.setdefault("input_monitoring", "NOT RUN")
    return result


def _target_status(system: str, mac: dict[str, str | None], target_python: bool) -> str:
    # uname may report x86_64 on Apple Silicon for a Rosetta-translated process.
    translated = mac.get("sysctl.proc_translated") == "1"
    if system != "Darwin" or not target_python or translated:
        return "FAIL"
    cpu = mac.get("machdep.cpu.brand_string")
    if cpu is None:
        return "UNKNOWN"
    return "PASS" if "Intel" in cpu else "FAIL"


def _agentscope_mock() -> dict[str, str]:
    """Send a synthetic user message to a local echo stand-in for an agent."""

    def echo(message: dict[str, str]) -> dict[str, str]:
        return {
            "name": "echo",
            "role": "assistant",
            "content": f"{message['name']}: {message['content']}",
        }

    request = {"name": "fixture", "role": "user", "content": "ping"}
    reply = echo(request)
    passed = reply == {"name": "echo", "role": "assistant", "content": "fixture: ping"}
    return {
        "evidence": "offline_mock",
        "reference": "AgentScope 1.0.16 Msg (name, role, content)",
        "status": "PASS" if passed else "FAIL",
    }


def _executable_label() -> str:
    executable = Path(sys.executable)
    if executable.parent != Path(sys.prefix) / "bin":
        return "<interpreter>"
    if not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", executable.name):
        return "<interpreter>"
    prefix = "<venv>" if sys.prefix != sys.base_prefix else "<prefix>"
    return f"{prefix}/bin/{executable.name}"


def collect_environment(
    *, check_input_monitoring: bool = False, check_baseline_imports: bool = False
) -> EnvironmentReport:
    """Report the current interpreter and read-only preflights for its host process.

    Enable input monitoring preflight only for a planned global listener.
    Package checks use metadata alone unless exact baseline imports are requested.
    Missing probe values are null. Permission states apply to this launch context.
    """
    system = platform.system()
    machine = platform.machine()
    implementation = platform.python_implementation()
    version = platform.python_version()
    pointer_bits = struct.calcsize("P") * 8
    target_python = (
        implementation == "CPython"
        and version.startswith("3.11.")
        and machine == "x86_64"
        and pointer_bits == 64
    )
    mac = {}
    if system == "Darwin":
        keys = (
            "kern.osversion",
            "hw.model",
            "machdep.cpu.brand_string",
            "hw.machine",
            "hw.memsize",
            "hw.logicalcpu",
            "sysctl.proc_translated",
        )
        mac = {key: _sysctl(key) for key in keys}
    versions = _installed_versions()
    return {
        "target_status": _target_status(system, mac, target_python),
        "host": {
            "system": system,
            "kernel_release": platform.release(),
            "macos_version": platform.mac_ver()[0] or None,
            "os_build": mac.get("kern.osversion"),
            "model": mac.get("hw.model"),
            "cpu": mac.get("machdep.cpu.brand_string"),
            "machine": mac.get("hw.machine"),
            "memory_bytes": _number(mac.get("hw.memsize")),
            "logical_cpus": _number(mac.get("hw.logicalcpu")),
        },
        "python": {
            "executable": _executable_label(),
            "implementation": implementation,
            "version": version,
            "machine": machine,
            "pointer_bits": pointer_bits,
        },
        "conda": _conda_inventory(),
        "packages": {
            name: _package_check(
                name, versions, check_baseline_imports=check_baseline_imports
            )
            for name in _PACKAGES
        },
        "agentscope_smoke": _agentscope_mock(),
        "permissions": _permissions(system, check_input_monitoring),
        "permission_guidance": (
            "在「系统设置 → 隐私与安全性」按启动 Python 的宿主应用核对屏幕录制、"
            "辅助功能。需要全局键盘监听时再核对输入监控。更换宿主后请重新预检。"
        ),
    }
