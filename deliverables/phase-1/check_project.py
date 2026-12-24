"""在 DeskAgent 根目录调用阶段一诊断、模拟回执和既定的三个测试文件。"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


TESTS = (
    "tests/contracts/test_protocol.py",
    "tests/unit/test_environment.py",
    "tests/unit/test_api_smoke.py",
)


def run() -> int:
    """读取项目离线结果。权限状态仅作预检，未授权时不请求权限。"""
    project = Path.cwd()
    for path in (
        "scripts/test_api.py",
        "scripts/check_environment.py",
        "src/deskagent/diagnostics.py",
        *TESTS,
    ):
        if not (project / path).is_file():
            print("FAIL  Run from the trusted DeskAgent project root.")
            return 1
    with tempfile.TemporaryDirectory() as home:
        env = {
            "HOME": home,
            "TMPDIR": home,
            "PATH": os.defpath,
            "PYTHONPATH": str(project / "src"),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONUTF8": "1",
        }

        def invoke(*args: str) -> str:
            result = subprocess.run(
                [sys.executable, "-B", "-s", *args],
                cwd=project,
                timeout=150,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            return result.stdout

        report = json.loads(
            invoke("scripts/check_environment.py", "--check-baseline-imports")
        )
        for key in ("pydantic", "pytest"):
            if report["packages"][key]["import_status"] != "PASS":
                raise ValueError("baseline imports")
        print("PASS  Doctor          Pydantic and pytest imported")
        options = {"PASS", "BLOCKED", "NOT RUN", "GRANTED", "UNKNOWN", "FAIL"}
        state = report["target_status"]
        permissions = report["permissions"]
        values = [state] + [
            permissions[k]
            for k in ("screen_recording", "accessibility", "input_monitoring")
        ]
        if not all(item in options for item in values):
            raise ValueError("unexpected diagnostic field")
        print(f"INFO  Preflight       target={state} | screen={values[1]}")
        print(
            f"INFO  Permissions     accessibility={values[2]} | monitoring={values[3]}"
        )
        mock = report["agentscope_smoke"]
        if mock["status"] != "PASS" or mock["evidence"] != "offline_mock":
            raise ValueError("message mock")
        print("PASS  AgentScope      message echo | offline mock only")
        receipts = [
            json.loads(line) for line in invoke("scripts/test_api.py").splitlines()
        ]
        if [r["case"] for r in receipts] != ["text", "image", "gui"]:
            raise ValueError("unexpected replay count")
        for item in receipts:
            if item["mode"] != "replay" or item["status"] != "OFFLINE_PASS":
                raise ValueError("offline replay")
            name = item["case"]
            result = item["result"]
            if name == "gui":
                if result != {
                    "action": "click",
                    "coordinate_space": "normalized_1000",
                    "x": 500,
                    "y": 500,
                }:
                    raise ValueError("GUI parser")
                xy = tuple(round(result[k] * 64 / 1000) for k in ("x", "y"))
                print(f"PASS  GUI replay      (500, 500) -> {xy} | no click")
            elif result.get("answer_matched") is True:
                print(f"PASS  {name.title() + ' replay':<16}expected response matched")
            else:
                raise ValueError("response mismatch")
        print("INFO  Offline pytest  contracts + environment + API")
        out = invoke("-m", "pytest", "-p", "no:cacheprovider", "-q", *TESTS)
        match = re.search(r"^(\d+) passed(?:, \d+ warnings?)? in [0-9.]+s", out, re.M)
        if not match:
            raise ValueError("unexpected pytest result")
        print(f"PASS  pytest          {match.group(1)} passed | exit 0")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (
        KeyError,
        IndexError,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        subprocess.SubprocessError,
    ) as error:
        print("FAIL  Project checks:", type(error).__name__)
        sys.exit(1)
