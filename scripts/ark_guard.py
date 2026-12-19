"""Single-use local authorization for the approved Ark verification batch."""

import json
import os
import pwd
import re
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from threading import current_thread
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # The repository mypy command treats scripts/ as a source root.
    from ark_inputs import BATCH_SIZE, MODEL, OUTPUT_BOUND
else:
    from scripts.ark_inputs import BATCH_SIZE, MODEL, OUTPUT_BOUND

MAX_ATTEMPTS = BATCH_SIZE
INPUT_BOUND = 4096
INPUT_RATE = 80
CACHED_RATE = 16
OUTPUT_RATE = 270
COST_MICROFEN = INPUT_BOUND * INPUT_RATE + OUTPUT_BOUND * OUTPUT_RATE
SUCCESS = {"ok", "hit", "miss"}
_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
_STATE = "deskagent-ark-p2-live"
_SEAL = "batch.jsonl"
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_COUNTS = {
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "estimated_microfen",
}
_FIELDS = _COUNTS | {
    "index",
    "sent",
    "status",
    "latency_ms",
    "model_verified",
    "http_status",
}


def _main_root() -> Path:
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    root = home / "Desktop" / "DeskAgent"
    if Path.cwd() != root or Path(__file__).resolve() != root / "scripts/ark_guard.py":
        raise ValueError("main checkout required")
    return root


def _private_file(info: os.stat_result, *, secret: bool = True) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o022
        or (secret and stat.S_IMODE(info.st_mode) not in (0o400, 0o600))
    ):
        raise ValueError("unsafe file")


def _read(directory: int, name: str) -> tuple[os.stat_result, bytes]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(name, flags, dir_fd=directory)
    try:
        before = os.fstat(fd)
        _private_file(before, secret=name == ".env")
        data = os.read(fd, 4097)
        after = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if (
            not os.path.samestat(before, after)
            or before.st_ctime_ns != after.st_ctime_ns
            or len(data) != before.st_size
            or len(data) > 4096
            or not data.isascii()
        ):
            raise ValueError("invalid local file")
        return before, data
    finally:
        os.close(fd)


def _credentials(root: int) -> tuple[bytes, str]:
    info, data = _read(root, ".env")
    entries: dict[str, str] = {}
    for line in data.decode("ascii").replace("\r\n", "\n").split("\n"):
        if not line:
            continue
        name, _, value = line.partition("=")
        if name in entries or not value:
            raise ValueError("invalid configuration")
        entries[name] = value
    key = entries.get("ARK_API_KEY", "")
    if (
        set(entries) != {"ARK_API_KEY", "ARK_BASE_URL", "ARK_MODEL"}
        or entries["ARK_BASE_URL"] != _BASE_URL
        or entries["ARK_MODEL"] != MODEL
        or not re.fullmatch(r"[A-Za-z0-9._~+/-]+={0,2}", key)
    ):
        raise ValueError("invalid configuration")
    # Replacing the file, even with identical contents, revokes this batch.
    identity = f"{info.st_dev}:{info.st_ino}:{info.st_ctime_ns}:".encode()
    return sha256(identity + data).digest(), key


def _check_main(root: int, git: int) -> None:
    if (
        not os.path.samestat(os.fstat(root), _main_root().lstat())
        or not os.path.samestat(
            os.fstat(git), os.stat(".git", dir_fd=root, follow_symlinks=False)
        )
        or _read(git, "HEAD")[1] != b"ref: refs/heads/main\n"
    ):
        raise ValueError("main checkout required")


class Batch:
    """A sequential lease owned by the process and thread that opened it."""

    def __init__(
        self, root: int, git: int, directory: int, seal: int, fingerprint: bytes
    ) -> None:
        self._root = root
        self._git = git
        self._directory = directory
        self._seal = seal
        self._fingerprint = fingerprint
        self._owner = (os.getpid(), current_thread())
        self._journal = b""
        self._next = 0
        self._pending = False
        self._active = True

    @property
    def reserved_count(self) -> int:
        """Count durable attempts, even if authorization expired during sync."""
        return self._next

    def _check_seal(self) -> None:
        if self._owner != (os.getpid(), current_thread()):
            raise ValueError("wrong batch owner")
        directory = os.fstat(self._directory)
        seal = os.fstat(self._seal)
        _private_file(seal)
        if (
            stat.S_IMODE(seal.st_mode) != 0o600
            or stat.S_IMODE(directory.st_mode) != 0o700
            or directory.st_uid != os.getuid()
            or not os.path.samestat(
                directory, os.stat(_STATE, dir_fd=self._git, follow_symlinks=False)
            )
            or not os.path.samestat(
                seal, os.stat(_SEAL, dir_fd=self._directory, follow_symlinks=False)
            )
            or os.pread(self._seal, len(self._journal) + 1, 0) != self._journal
        ):
            raise ValueError("batch seal changed")

    def _key(self) -> str:
        if not self._active:
            raise ValueError("inactive batch")
        _check_main(self._root, self._git)
        self._check_seal()
        fingerprint, key = _credentials(self._root)
        if fingerprint != self._fingerprint:
            raise ValueError("authorization changed")
        return key

    def authorized(self) -> bool:
        """Check for withdrawal, checkout changes and interference with the seal."""
        try:
            self._key()
        except (OSError, ValueError, KeyError):
            self._active = False
        return self._active

    def _append(self, entry: dict[str, Any]) -> None:
        data = (json.dumps(entry, allow_nan=False) + "\n").encode("ascii")
        self._check_seal()
        if os.write(self._seal, data) != len(data):
            raise ValueError("incomplete journal entry")
        os.fsync(self._seal)
        self._journal += data

    def reserve(self, index: int) -> str:
        """Persist one non-refundable attempt before releasing the credential."""
        reserved = (self._next + 1) * COST_MICROFEN
        if (
            type(index) is not int
            or index != self._next
            or self._pending
            or index >= MAX_ATTEMPTS
            or not self.authorized()
        ):
            self._active = False
            raise ValueError("attempt denied")
        try:
            self._append({"attempt": index, "reserved_microfen": reserved})
            self._next += 1
            self._pending = True
            return self._key()
        except (OSError, ValueError, KeyError):
            self._active = False
            raise ValueError("attempt not authorized") from None

    def record(self, receipt: dict[str, Any]) -> None:
        """Persist the caller's redacted outcome before admitting another request."""
        if (
            not self._pending
            or type(receipt) is not dict
            or receipt.keys() != _FIELDS
            or type(receipt["index"]) is not int
            or receipt["index"] != self._next - 1
            or type(receipt["sent"]) is not bool
            or type(receipt["model_verified"]) is not bool
            or type(receipt["latency_ms"]) is not int
            or (
                receipt["http_status"] is not None
                and (
                    type(receipt["http_status"]) is not int
                    or not 100 <= receipt["http_status"] <= 599
                )
            )
            or type(receipt["status"]) is not str
            or not re.fullmatch(r"[a-z_]{1,64}", receipt["status"])
            or any(
                receipt[k] is not None
                and (type(receipt[k]) is not int or receipt[k] < 0)
                for k in _COUNTS
            )
        ):
            self._active = False
            raise ValueError("receipt denied")
        self._pending = False
        try:
            self._append({"receipt": receipt})
            if not receipt["sent"] or receipt["status"] not in SUCCESS:
                self._active = False
        except (OSError, ValueError, TypeError):
            self._active = False
            raise ValueError("receipt unavailable") from None


@contextmanager
def open_batch() -> Iterator[Batch]:
    """Claim the single batch permanently. Existing state always denies restart."""
    with ExitStack() as stack:
        try:
            root = os.open(_main_root(), _DIRECTORY)
            stack.callback(os.close, root)
            git = os.open(".git", _DIRECTORY, dir_fd=root)
            stack.callback(os.close, git)
            for fd in (root, git):
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or info.st_mode & 0o022:
                    raise ValueError("unsafe checkout")
            _check_main(root, git)
            fingerprint = _credentials(root)[0]
            # Refuse even an empty directory left by a crash during creation.
            os.mkdir(_STATE, 0o700, dir_fd=git)
            os.fsync(git)
            directory = os.open(_STATE, _DIRECTORY, dir_fd=git)
            stack.callback(os.close, directory)
            flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_APPEND | os.O_RDWR
            seal = os.open(_SEAL, flags, 0o600, dir_fd=directory)
            stack.callback(os.close, seal)
            batch = Batch(root, git, directory, seal, fingerprint)
            batch._append({"model": MODEL, "max_attempts": MAX_ATTEMPTS})
            os.fsync(directory)
        except (OSError, ValueError, KeyError):
            raise ValueError("batch unavailable") from None
        try:
            yield batch
        finally:
            batch._active = False
            batch._pending = False
