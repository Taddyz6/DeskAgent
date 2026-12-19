"""Exclusive POSIX desktop access, held from first capture through verification."""

import fcntl
import io
import os
import pwd
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock, RLock, Thread, current_thread, local
from types import TracebackType
from weakref import WeakSet

from deskagent.schemas import Observation


class DesktopSessionError(ValueError):
    """Desktop ownership or the observation binding could not be established."""


class DesktopSessionBusyError(DesktopSessionError):
    """Another observation or dispatch is using this acquisition."""


class _ContextEntries(local):
    def __init__(self) -> None:
        self.generations: list[int] = []


_sessions: WeakSet["DesktopSession"] = WeakSet()
_fork_lock = Lock()
_fork_hooks_installed = False
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _after_fork_child() -> None:
    # Closing the child's copy preserves the parent's flock. LOCK_UN would
    # release it for both processes since fork shares the open file description.
    try:
        for session in _sessions:
            session._reset_in_child()
    finally:
        _fork_lock.release()


def _register(session: "DesktopSession") -> None:
    global _fork_hooks_installed
    with _fork_lock:
        if not _fork_hooks_installed:
            os.register_at_fork(
                before=_fork_lock.acquire,
                after_in_parent=_fork_lock.release,
                after_in_child=_after_fork_child,
            )
            _fork_hooks_installed = True
        _sessions.add(session)


def _check_lock_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_nlink != 1
    ):
        raise DesktopSessionError("unsafe desktop lock file")


def _check_directory(fd: int) -> int:
    info = os.fstat(fd)
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise DesktopSessionError("unsafe desktop lock directory")
    return stat.S_IMODE(info.st_mode)


def _lock_file(path: Path | None) -> io.FileIO:
    directories: tuple[str, ...]
    if path is None:
        base = Path(pwd.getpwuid(os.getuid()).pw_dir)
        directories = ("Library", "Application Support", "DeskAgent", "locks")
        name = "desktop.lock"
    else:
        # Explicit paths are reserved for isolated, injected drivers.
        if not path.is_absolute() or ".." in path.parts or not path.parent.name:
            raise DesktopSessionError("invalid desktop lock location")
        base = path.parent.parent
        directories = (path.parent.name,)
        name = path.name

    # Pin each directory during traversal, including the parent of the flock
    # inode. A symlink cannot redirect the final open between check and use.
    with ExitStack() as stack:
        directory = os.open(base, _DIRECTORY_FLAGS)
        stack.callback(os.close, directory)
        if path is None:
            _check_directory(directory)
        for part in directories:
            try:
                os.mkdir(part, mode=0o700, dir_fd=directory)
            except FileExistsError:
                pass
            directory = os.open(part, _DIRECTORY_FLAGS, dir_fd=directory)
            stack.callback(os.close, directory)
            mode = _check_directory(directory)
        if mode != 0o700:
            raise DesktopSessionError("unsafe desktop lock directory")

        try:
            _check_lock_file(os.stat(name, dir_fd=directory, follow_symlinks=False))
        except FileNotFoundError:
            pass

        def open_lock(entry: str, flags: int) -> int:
            flags |= os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            return os.open(entry, flags, 0o600, dir_fd=directory)

        file = io.FileIO(name, mode="r+", opener=open_lock)
        try:
            fd = file.fileno()
            _check_lock_file(os.fstat(fd))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise DesktopSessionError("desktop lock busy") from exc
            entry = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if not os.path.samestat(os.fstat(fd), entry):
                raise DesktopSessionError("desktop lock changed")
            return file
        except BaseException:
            file.close()
            raise


class DesktopSession:
    """Own a complete observe/act/verify cycle, with a fresh frame after resume.

    With no path, resolve the login user's lock independently of HOME and cwd.
    Supply an absolute path only for a synthetic session. Use the context manager
    or release explicitly before yielding the desktop for confirmation or takeover.
    A thread exits the contexts it entered. Any thread can revoke the active lease.
    """

    def __init__(
        self, path: Path | None = None, *, wall_time: Callable[[], float] = time.time
    ) -> None:
        self._path = path
        self._wall_time = wall_time
        self._mutex = RLock()
        self._file: io.FileIO | None = None
        self._active = False
        self._generation = 0
        self._contexts = _ContextEntries()
        self._operation: tuple[str, Thread] | None = None
        self._frame: Observation | None = None
        self._last_frame_id: str | None = None
        _register(self)

    @property
    def uses_user_lock(self) -> bool:
        """Whether the session uses the login user's production lock location."""
        return self._path is None

    @property
    def held(self) -> bool:
        """Whether this process currently owns and may use the desktop session."""
        with self._mutex:
            return self._active

    @property
    def guarded(self) -> bool:
        """Whether this thread retains the physical lock for dispatch or cleanup."""
        with self._mutex:
            return self._operation == ("guard", current_thread())

    @property
    def generation(self) -> int | None:
        """Return the active acquisition's ID, or None when already revoked."""
        with self._mutex:
            return self._generation if self._active else None

    def acquire(self) -> None:
        """Open and acquire the persistent inode, raising on contention or error."""
        with self._mutex, _fork_lock:
            if self._file is not None:
                raise DesktopSessionError("desktop session already acquired")
            try:
                self._file = _lock_file(self._path)
            except (OSError, KeyError) as exc:
                raise DesktopSessionError("desktop lock unavailable") from exc
            self._generation += 1
            self._active = True

    def release(self) -> None:
        """Revoke immediately. An in-flight callback retains the fd for cleanup."""
        with self._mutex:
            self._active = False
            self._frame = None
            if self._operation is None:
                self._close()

    def release_if_current(self, generation: int | None) -> None:
        """Revoke only the named acquisition if it is still active."""
        with self._mutex:
            if self._active and self._generation == generation:
                self.release()

    def _close(self) -> None:
        with _fork_lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def _reset_in_child(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self._active = False
        self._frame = None
        self._operation = None
        self._mutex = RLock()

    @contextmanager
    def _during_lock(self, operation: str) -> Iterator[int]:
        with self._mutex:
            if not self._active:
                raise DesktopSessionError("desktop session required")
            if self._operation is not None:
                raise DesktopSessionBusyError("desktop operation in progress")
            owner_pid = os.getpid()
            generation = self._generation
            self._operation = operation, current_thread()
            if operation == "capture":
                self._frame = None

        # The descriptor stays pinned by _operation. Leave the state mutex free
        # while platform code or a permission/capture callback might block.
        try:
            yield generation
        finally:
            if owner_pid == os.getpid():
                with self._mutex:
                    self._operation = None
                    if not self._active:
                        self._close()

    def observe(self, capture: Callable[[], Observation]) -> Observation:
        """Bind a fresh capture taken during this call, releasing on failure.

        The capture provider and wall_time must use the same Unix wall clock.
        """
        with self._during_lock("capture") as generation:
            try:
                start = self._wall_time()
                if self.generation != generation:
                    raise DesktopSessionError("desktop session required")
                frame = capture()
                end = self._wall_time()
                with self._mutex:
                    if (
                        self.generation != generation
                        or not isinstance(frame, Observation)
                        or frame.frame_id == self._last_frame_id
                        or not start <= frame.captured_at <= end
                    ):
                        raise DesktopSessionError("fresh desktop observation required")
                    self._frame = frame
                    self._last_frame_id = frame.frame_id
                    return frame
            except BaseException:
                self.release_if_current(generation)
                raise

    def accepts(self, observation: Observation) -> bool:
        """Check whether this exact record was last captured under this lock."""
        with self._mutex:
            return (
                self._active and self._frame is not None and self._frame is observation
            )

    @contextmanager
    def guard(self, observation: Observation) -> Iterator[None]:
        """Pin ownership and the current observation across a checked driver call."""
        with self._during_lock("guard"):
            if not self.accepts(observation):
                raise DesktopSessionError("fresh desktop observation required")
            yield

    def __enter__(self) -> "DesktopSession":
        """Start the exclusive desktop cycle."""
        with self._mutex:
            self.acquire()
            self._contexts.generations.append(self._generation)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release this context's acquisition on normal completion or an exception."""
        if not self._contexts.generations:
            raise DesktopSessionError("desktop session context ownership required")
        self.release_if_current(self._contexts.generations.pop())
