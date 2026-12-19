"""Exercise the environment report with synthetic host and permission evidence."""

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deskagent import diagnostics


@pytest.fixture
def installed_packages(monkeypatch: pytest.MonkeyPatch) -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "numpy": "1.2.3",
        "opencv-python": "4.8.1.78",
        "pyautogui": "0.9.54",
        "pynput": "1.7.6",
        "pydantic": "2.10.0",
    }

    monkeypatch.setattr(diagnostics, "_installed_versions", lambda: versions)
    return versions


@pytest.fixture
def intel_mac(
    monkeypatch: pytest.MonkeyPatch, installed_packages: dict[str, str | None]
) -> SimpleNamespace:
    """Provide an Intel host and read-only framework stubs without touching TCC."""
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "python_version", lambda: "3.11.4")
    monkeypatch.setattr(platform, "python_implementation", lambda: "CPython")
    host = {
        "machdep.cpu.brand_string": "Intel Core i5",
        "hw.machine": "x86_64",
        "hw.model": "MacBookPro16,2",
        "hw.memsize": "17179869184",
        "hw.logicalcpu": "8",
        "sysctl.proc_translated": "0",
        "hw.optional.arm64": "0",
    }
    monkeypatch.setattr(diagnostics, "_sysctl", host.get)
    monkeypatch.setattr(diagnostics, "_conda_inventory", lambda: {})

    def safe_import(module: str) -> str:
        if module in {"pyautogui", "pynput"}:
            pytest.fail(f"unexpected GUI import: {module}")
        return "PASS"

    monkeypatch.setattr(diagnostics, "_import_status", safe_import)
    framework = SimpleNamespace(
        CGPreflightScreenCaptureAccess=Mock(return_value=False),
        AXIsProcessTrusted=Mock(return_value=True),
        CGPreflightListenEventAccess=Mock(return_value=True),
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda path: framework)
    return framework


@pytest.mark.parametrize(
    ("architecture", "target_status"), [("x86_64", "PASS"), ("arm64", "FAIL")]
)
def test_target_requires_x86_python(
    intel_mac: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    target_status: str,
) -> None:
    monkeypatch.setattr(platform, "machine", lambda: architecture)
    report = diagnostics.collect_environment()
    assert report["target_status"] == target_status


@pytest.mark.parametrize(
    ("cpu_brand", "translated", "expected"),
    [("Intel Core i5", "1", "FAIL"), (None, "0", "UNKNOWN")],
)
def test_intel_target_requires_evidence_of_native_cpu(
    intel_mac: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    cpu_brand: str | None,
    translated: str,
    expected: str,
) -> None:
    host = {
        "hw.machine": "x86_64",
        "sysctl.proc_translated": translated,
        "machdep.cpu.brand_string": cpu_brand,
    }
    monkeypatch.setattr(diagnostics, "_sysctl", host.get)
    assert diagnostics.collect_environment()["target_status"] == expected


@pytest.mark.parametrize(
    ("module", "expected"), [("math", "PASS"), ("deskagent_absent_fixture", "FAIL")]
)
def test_import_checker_reports_child_process_outcome(
    module: str, expected: str
) -> None:
    assert diagnostics._import_status(module) == expected


def test_distribution_probe_ignores_pythonpath_only_metadata(tmp_path: Path) -> None:
    injected_path = tmp_path / "injected"
    dist_info = injected_path / "agentscope-9.9.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: agentscope\nVersion: 9.9\n"
    )
    source = Path(diagnostics.__file__).resolve().parents[1]
    code = (
        "from importlib.metadata import version\n"
        "from deskagent import diagnostics\n"
        "assert version('agentscope') == '9.9'\n"
        "versions = diagnostics._installed_versions()\n"
        "assert versions is not None\n"
        "assert versions.get('agentscope') != '9.9'\n"
    )
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": os.pathsep.join((str(injected_path), str(source))),
        },
        timeout=15,
        check=True,
    )


def test_unavailable_version_probe_reports_unknown(
    intel_mac: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(diagnostics, "_installed_versions", lambda: None)
    report = diagnostics.collect_environment()
    assert report["packages"]["numpy"]["import_status"] == "UNKNOWN"
    assert report["permissions"]["accessibility"] == "GRANTED"


def test_missing_package_preserves_other_results(
    intel_mac: SimpleNamespace,
) -> None:
    report = diagnostics.collect_environment()
    packages = report["packages"]
    assert packages["agentscope"]["import_status"] == "MISSING"
    assert packages["numpy"]["version"] == "1.2.3"
    assert packages["opencv-python"]["import_status"] == "NOT RUN"
    assert packages["pyautogui"]["import_status"] == "NOT RUN"
    assert packages["pynput"]["import_status"] == "NOT RUN"
    assert report["agentscope_smoke"]["evidence"] == "offline_mock"
    assert report["agentscope_smoke"]["status"] == "PASS"


def test_default_reads_metadata_without_importing_any_package(
    intel_mac: SimpleNamespace,
    installed_packages: dict[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed_packages.update(
        {
            "pydantic": "2.14.4",
            "pytest": "9.2.0",
            "mss": None,
            "openai": "1.0",
            "agentscope": "1.0.16",
            "Pillow": "11.0",
        }
    )
    probe = Mock(side_effect=AssertionError("default doctor started an import"))
    monkeypatch.setattr(diagnostics, "_import_status", probe)
    packages = diagnostics.collect_environment()["packages"]
    for name in installed_packages:
        assert packages[name]["import_status"] == "NOT RUN"
    assert packages["mss"]["version"] is None
    probe.assert_not_called()


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        (None, "NOT RUN"),
        ("2.14.3", "NOT RUN"),
        ("2.14.4+private", "NOT RUN"),
        ("2.14.4", "FAIL"),
    ],
)
def test_opt_in_checks_only_exact_baseline_versions(
    intel_mac: SimpleNamespace,
    installed_packages: dict[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
    version: str | None,
    expected: str,
) -> None:
    installed_packages.update({"pydantic": version, "pytest": "9.2.0", "mss": "10.2"})
    probe = Mock(side_effect=lambda name: "PASS" if name == "pytest" else "FAIL")
    monkeypatch.setattr(diagnostics, "_import_status", probe)
    packages = diagnostics.collect_environment(check_baseline_imports=True)["packages"]
    assert packages["pytest"]["import_status"] == "PASS"
    assert packages["pydantic"]["import_status"] == expected
    assert packages["mss"]["import_status"] == "NOT RUN"
    assert "+private" not in json.dumps(packages)
    assert [call.args[0] for call in probe.call_args_list] == (
        ["pydantic", "pytest"] if expected == "FAIL" else ["pytest"]
    )


def test_opencv_reports_installed_headless_distribution(
    intel_mac: SimpleNamespace, installed_packages: dict[str, str | None]
) -> None:
    del installed_packages["opencv-python"]
    installed_packages["opencv-python-headless"] = "4.10.0.84"
    row = diagnostics.collect_environment()["packages"]["opencv-python"]
    assert row["distribution"] == "opencv-python-headless"
    assert row["version"] == "4.10.0.84"
    assert row["import_status"] == "NOT RUN"


def test_opencv_shared_module_is_ambiguous_with_two_distributions(
    intel_mac: SimpleNamespace, installed_packages: dict[str, str | None]
) -> None:
    installed_packages["opencv-python-headless"] = "4.10.0.84"
    row = diagnostics.collect_environment()["packages"]["opencv-python"]
    assert row["import_status"] == "AMBIGUOUS"


def test_permission_preflights_distinguish_denial_and_opt_in(
    intel_mac: SimpleNamespace,
) -> None:
    permissions = diagnostics.collect_environment()["permissions"]
    assert permissions["screen_recording"] == "BLOCKED"
    assert permissions["accessibility"] == "GRANTED"
    assert permissions["input_monitoring"] == "NOT RUN"
    intel_mac.CGPreflightListenEventAccess.assert_not_called()

    permissions = diagnostics.collect_environment(check_input_monitoring=True)[
        "permissions"
    ]
    assert permissions["input_monitoring"] == "GRANTED"


def test_unavailable_framework_preserves_package_report(
    intel_mac: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_framework(path: str) -> None:
        raise OSError("framework unavailable")

    monkeypatch.setattr(ctypes, "CDLL", missing_framework)
    report = diagnostics.collect_environment(check_input_monitoring=True)
    assert report["permissions"] == {
        "screen_recording": "UNKNOWN",
        "accessibility": "UNKNOWN",
        "input_monitoring": "UNKNOWN",
    }
    assert report["packages"]["numpy"]["import_status"] == "NOT RUN"


def test_unavailable_preflight_preserves_other_permissions(
    intel_mac: SimpleNamespace,
) -> None:
    del intel_mac.CGPreflightScreenCaptureAccess
    report = diagnostics.collect_environment()
    assert report["permissions"]["screen_recording"] == "UNKNOWN"
    assert report["permissions"]["accessibility"] == "GRANTED"


def test_conda_inventory_reads_versions_and_omits_private_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "private-environment-name"
    meta_dir = prefix / "conda-meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "history").touch()
    for name, version in [("python", "3.11.11"), ("conda", "24.9.1")]:
        (meta_dir / f"{name}-{version}-0.json").write_text(
            json.dumps({"name": name, "version": version, "build": "0"})
        )
    registry = tmp_path / ".conda" / "environments.txt"
    registry.parent.mkdir()
    original = f"{prefix}\n{tmp_path / 'stale-entry'}\n"
    registry.write_text(original)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "base"))
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    monkeypatch.delenv("CONDA_EXE", raising=False)
    monkeypatch.setattr(shutil, "which", lambda command: None)

    inventory = diagnostics._conda_inventory()
    (environment,) = inventory["environments"]
    assert environment["python_version"] == "3.11.11"
    assert environment["conda_version"] == "24.9.1"
    assert environment["shell_active"] is True
    public = json.dumps(inventory)
    assert prefix.name not in public and str(tmp_path) not in public
    assert registry.read_text() == original
