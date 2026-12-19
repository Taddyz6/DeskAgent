"""Exercise the single-use Ark guard only against a private synthetic checkout."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ark_guard as guard

KEY = "synthetic-canary"
ENV = (
    f"ARK_API_KEY={KEY}\n"
    "ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3\n"
    "ARK_MODEL=doubao-seed-2-1-lite-260915\n"
)
SEAL = Path(".git/deskagent-ark-p2-live/batch.jsonl")
RECEIPT = {
    "index": 0,
    "sent": True,
    "status": "ok",
    "latency_ms": 12,
    "input_tokens": 10,
    "output_tokens": 1,
    "cached_tokens": None,
    "reasoning_tokens": None,
    "http_status": 200,
    "estimated_microfen": 1070,
    "model_verified": True,
}


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "_main_root", lambda: tmp_path)
    (tmp_path / ".git").mkdir(mode=0o700)
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/main\n")
    config = tmp_path / ".env"
    config.write_text(ENV)
    config.chmod(0o600)
    return tmp_path


def test_foreign_workspace_denied_before_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(guard, "_credentials", lambda *a: pytest.fail("read config"))
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("unexpected authorization")


@pytest.mark.parametrize("head", ["ref: refs/heads/other\n", "a" * 40 + "\n"])
def test_wrong_branch_denied_before_credentials(checkout, monkeypatch, head):
    (checkout / ".git/HEAD").write_text(head)
    monkeypatch.setattr(guard, "_credentials", lambda *a: pytest.fail("read config"))
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("unexpected authorization")
    assert not (checkout / SEAL).exists()


@pytest.mark.parametrize(
    "text",
    [
        ENV.replace(KEY, ""),
        ENV.replace(KEY, "$(false)"),
        ENV.replace(KEY, "$ARK_API_KEY"),
        ENV.replace(KEY, "unsafe header"),
        ENV.replace("https://", "http://"),
        ENV.replace("260915", "other"),
        ENV + "EXTRA=1\n",
        ENV + "ARK_MODEL=other\n",
        ENV.replace("ARK_API_KEY=", "export ARK_API_KEY="),
        ENV.replace(f"ARK_API_KEY={KEY}\n", ""),
        ENV + "x" * 5000,
        ENV + "\x00",
    ],
)
def test_only_three_literal_values_are_accepted(checkout, monkeypatch, text):
    monkeypatch.setattr(os, "environ", {"ARK_API_KEY": "fake-substitution"})
    (checkout / ".env").write_text(text)
    with pytest.raises(ValueError) as failure, guard.open_batch():
        pytest.fail("unexpected authorization")
    assert KEY not in str(failure.value)
    assert not (checkout / SEAL).exists()


@pytest.mark.parametrize("unsafe", ["permissions", "symlink", "hardlink", "fifo"])
def test_unsafe_config_is_rejected_without_spending(checkout, unsafe):
    config = checkout / ".env"
    other = checkout / "other"
    if unsafe == "permissions":
        config.chmod(0o640)
    elif unsafe == "hardlink":
        other.hardlink_to(config)
    else:
        config.rename(other)
        if unsafe == "symlink":
            config.symlink_to(other)
        else:
            os.mkfifo(config, 0o600)
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("unexpected authorization")
    assert not (checkout / SEAL).exists()


def test_config_must_belong_to_the_operator(checkout, monkeypatch):
    original = os.fstat
    config = (checkout / ".env").stat()

    def foreign_owner(fd):
        info = original(fd)
        if os.path.samestat(info, config):
            fields = list(info)
            fields[stat.ST_UID] = info.st_uid + 1
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(os, "fstat", foreign_owner)
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("unexpected authorization")
    assert not (checkout / SEAL).exists()


def test_seal_is_exclusive_across_processes_and_survives_exit(checkout):
    seal = checkout / SEAL
    with guard.open_batch() as batch:
        assert batch.authorized()
        assert seal.stat().st_mode & 0o777 == 0o600
        assert seal.parent.stat().st_mode & 0o777 == 0o700
        assert KEY not in repr(batch)
        assert batch.reserve(0) == KEY
        assert KEY not in seal.read_text()
        assert json.loads(seal.read_text().splitlines()[-1])["attempt"] == 0
        original = seal.read_bytes()
        code = """
from pathlib import Path
import sys
from scripts import ark_guard as guard
guard._main_root = lambda: Path(sys.argv[1])
try:
    with guard.open_batch():
        raise SystemExit(1)
except ValueError:
    raise SystemExit(0)
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code, str(checkout)],
            env={"PYTHONPATH": "src"},
            check=True,
            timeout=10,
        )
    assert not batch.authorized()
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("restarted batch")
    assert seal.read_bytes() == original


@pytest.mark.parametrize("index", [False, -1, 1, 14, 0.0])
def test_out_of_order_reservations_never_release_the_key(checkout, index):
    with guard.open_batch() as batch, pytest.raises(ValueError):
        batch.reserve(index)


@pytest.mark.parametrize(
    "change", ["new_env", "new_head", "new_seal", "overwrite", "permissions", "link"]
)
def test_revoked_grant_never_resumes(checkout, change):
    with guard.open_batch() as batch:
        config = checkout / ".env"
        seal = checkout / SEAL
        if change == "new_env":
            config.rename(checkout / "old")
            config.write_text(ENV)
            config.chmod(0o600)
        elif change == "new_head":
            (checkout / ".git/HEAD").write_text("ref: refs/heads/other\n")
        elif change == "new_seal":
            seal.rename(checkout / "old")
            seal.write_bytes((checkout / "old").read_bytes())
            seal.chmod(0o600)
        elif change == "permissions":
            seal.chmod(0o400)
        elif change == "link":
            (checkout / "extra").hardlink_to(seal)
        else:
            seal.write_bytes(b"x" * seal.stat().st_size)
        assert not batch.authorized()
        with pytest.raises(ValueError):
            batch.reserve(0)


def test_failed_persistence_blocks_key_and_restart(checkout, monkeypatch):
    with guard.open_batch() as batch:

        def fail(fd):
            raise OSError("synthetic-canary")

        monkeypatch.setattr(os, "fsync", fail)
        with pytest.raises(ValueError) as failure:
            batch.reserve(0)
        assert KEY not in str(failure.value)
        assert not batch.authorized()
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("restarted batch")


def test_each_manifest_item_is_reserved_exactly_once_in_order(checkout):
    with guard.open_batch() as batch:
        for index in range(guard.MAX_ATTEMPTS):
            assert batch.reserve(index) == KEY
            assert batch.reserved_count == index + 1
            assert batch.authorized()
            batch.record(RECEIPT | {"index": index})
        with pytest.raises(ValueError):
            batch.reserve(guard.MAX_ATTEMPTS)
    log = (checkout / SEAL).read_text()
    assert KEY not in log
    records = [json.loads(line) for line in log.splitlines()]
    assert len(records) == 1 + 2 * guard.MAX_ATTEMPTS
    for index in range(guard.MAX_ATTEMPTS):
        assert records[2 * index + 1] == {
            "attempt": index,
            "reserved_microfen": 465920 * (index + 1),
        }
        assert records[2 * index + 2]["receipt"] == RECEIPT | {"index": index}


def test_pending_attempt_prevents_next_dispatch(checkout):
    with guard.open_batch() as batch:
        assert batch.reserve(0) == KEY
        with pytest.raises(ValueError):
            batch.reserve(1)


def test_record_is_available_after_withdrawal_without_reauthorizing(checkout):
    receipt = RECEIPT | {
        "sent": False,
        "status": "not_authorized",
        "input_tokens": None,
        "output_tokens": None,
        "estimated_microfen": None,
        "model_verified": False,
    }
    with guard.open_batch() as batch:
        assert batch.reserve(0) == KEY
        (checkout / ".env").chmod(0o644)
        assert not batch.authorized()
        batch.record(receipt)
        with pytest.raises(ValueError):
            batch.reserve(1)
    assert (
        json.loads((checkout / SEAL).read_text().splitlines()[-1])["receipt"] == receipt
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"index": 1},
        {"raw": KEY},
        {"input_tokens": KEY},
        {"cached_tokens": -1},
        {"reasoning_tokens": False},
        {"http_status": "403"},
        {"http_status": 600},
        {"sent": 1},
        {"status": KEY},
        {"latency_ms": False},
        {"model_verified": "yes"},
    ],
)
def test_receipt_only_persists_approved_fields(checkout, patch):
    with guard.open_batch() as batch:
        batch.reserve(0)
        with pytest.raises(ValueError):
            batch.record(RECEIPT | patch)
        assert not batch.authorized()
    assert KEY not in (checkout / SEAL).read_text()


def test_revocation_while_fsyncing_prevents_release(checkout, monkeypatch):
    sync = os.fsync

    def revoke(fd):
        sync(fd)
        (checkout / ".env").chmod(0o644)

    with guard.open_batch() as batch:
        monkeypatch.setattr(os, "fsync", revoke)
        with pytest.raises(ValueError):
            batch.reserve(0)
        assert not batch.authorized()
        assert batch.reserved_count == 1
        batch.record(RECEIPT | {"status": "not_authorized", "sent": False})


def test_existing_empty_state_is_not_an_implicit_reset(checkout):
    (checkout / SEAL).parent.mkdir(mode=0o700)
    with pytest.raises(ValueError), guard.open_batch():
        pytest.fail("restarted batch")
    assert not (checkout / SEAL).exists()


def test_failed_receipt_disables_the_next_reservation(checkout):
    with guard.open_batch() as batch:
        batch.reserve(0)
        batch.record(RECEIPT | {"status": "invalid_response"})
        with pytest.raises(ValueError):
            batch.reserve(1)
