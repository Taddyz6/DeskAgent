"""Offline desktop lock tests. All lock files live under pytest's temp directory."""

import multiprocessing
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from deskagent.control.desktop_session import DesktopSession
from deskagent.schemas import Observation


def _frame(name: str, captured_at: float | None = None) -> Observation:
    return Observation(
        frame_id=name,
        display_id="synthetic",
        image_ref=f"mem-{name}",
        pixel_width=80,
        pixel_height=60,
        logical_width=80,
        logical_height=60,
        origin_x=0,
        origin_y=0,
        captured_at=time.time() if captured_at is None else captured_at,
        capture_ms=1,
    )


def test_requires_fresh_observation_after_release(tmp_path):
    session = DesktopSession(tmp_path / "locks" / "desktop.lock")
    assert not session.uses_user_lock
    with pytest.raises(ValueError):
        session.observe(lambda: pytest.fail("observed without exclusive access"))
    with session:
        first = session.observe(lambda: _frame("first"))
        assert session.accepts(first)
        assert not session.accepts(first.model_copy())
        after = session.observe(lambda: _frame("after"))
        assert not session.accepts(first)
        assert session.accepts(after)
    assert not session.held
    assert not session.accepts(after)
    with session:
        with pytest.raises(ValueError), session.guard(after):
            pytest.fail("acted on a frame from a released session")
        with pytest.raises(ValueError):
            session.observe(lambda: after.model_copy())
        assert not session.held
        session.acquire()
        new = session.observe(lambda: _frame("resumed"))
        with session.guard(new):
            assert session.held
    session.release()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_failed_capture_invalidates_previous_frame_and_releases_lock(tmp_path, error):
    def fail_capture():
        raise error("synthetic capture failure")

    with DesktopSession(tmp_path / "locks" / "desktop.lock") as session:
        first = session.observe(lambda: _frame("first"))
        with pytest.raises(error):
            session.observe(fail_capture)
        assert not session.accepts(first)
        assert not session.held
        with DesktopSession(tmp_path / "locks" / "desktop.lock"):
            pass


@pytest.mark.parametrize("captured_at", [9, 11])
def test_rejects_capture_outside_observation_call_window(tmp_path, captured_at):
    session = DesktopSession(tmp_path / "locks" / "desktop.lock", wall_time=lambda: 10)
    with session:
        with pytest.raises(ValueError):
            session.observe(lambda: _frame("cached-or-future", captured_at))
        assert not session.held


def test_cannot_change_frame_during_guarded_input(tmp_path):
    with DesktopSession(tmp_path / "locks" / "desktop.lock") as owner:
        current = owner.observe(lambda: _frame("current"))
        with owner.guard(current):
            with pytest.raises(ValueError):
                owner.observe(lambda: pytest.fail("captured inside guarded input"))
            assert owner.accepts(current)


def test_nested_dispatch_rejected_before_second_input(tmp_path):
    with DesktopSession(tmp_path / "locks" / "desktop.lock") as owner:
        current = owner.observe(lambda: _frame("current"))
        with owner.guard(current):
            with pytest.raises(ValueError), owner.guard(current):
                pytest.fail("recursive action entered another driver's dispatch")
            assert owner.accepts(current)


def _hold_user_lock(home, checkout, conn):
    os.chdir(checkout)
    os.environ["HOME"] = str(checkout)
    with patch("pwd.getpwuid", return_value=SimpleNamespace(pw_dir=str(home))):
        with DesktopSession() as owner:
            assert owner.uses_user_lock
            path = home / "Library/Application Support/DeskAgent/locks/desktop.lock"
            frame = owner.observe(lambda: _frame("other-owner"))
            conn.send(((path.stat().st_dev, path.stat().st_ino), frame))
            conn.recv()


def test_checkouts_contend_on_same_inode_and_crash_releases_it(tmp_path, monkeypatch):
    home = tmp_path / "login_home"
    checkouts = [tmp_path / "one", tmp_path / "two"]
    for directory in (home, *checkouts):
        directory.mkdir()
    monkeypatch.chdir(checkouts[0])
    monkeypatch.setenv("HOME", str(checkouts[0]))
    monkeypatch.setattr("pwd.getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))
    path = home / "Library/Application Support/DeskAgent/locks/desktop.lock"
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_hold_user_lock, args=(home, checkouts[1], child))
    with parent, child:
        proc.start()
        try:
            assert parent.poll(10)
            identity, old_frame = parent.recv()
            session = DesktopSession()
            with pytest.raises(ValueError, match="busy"):
                session.acquire()
            with pytest.raises(ValueError):
                session.observe(lambda: pytest.fail("busy process captured"))
            with pytest.raises(ValueError), session.guard(_frame("busy")):
                pytest.fail("busy process issued input")
        finally:
            proc.kill()
            proc.join(10)
    assert proc.exitcode is not None and proc.exitcode < 0
    with session:
        assert (path.stat().st_dev, path.stat().st_ino) == identity
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        with pytest.raises(ValueError), session.guard(old_frame):
            pytest.fail("old owner's frame used for input")
        with pytest.raises(ValueError):
            session.observe(lambda: old_frame)
    with session:
        current = session.observe(lambda: _frame("after-crash"))
        with session.guard(current):
            assert session.accepts(current)
    assert path.stat().st_ino == identity[1]


def _wait_in_fork(session, observation, conn):
    conn.send((session.held, session.accepts(observation)))
    conn.recv()


def test_forked_child_neither_unlocks_nor_retains_parent_descriptor(tmp_path):
    path = tmp_path / "locks" / "desktop.lock"
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()
    with DesktopSession(path) as owner, parent, child:
        before = owner.observe(lambda: _frame("before-fork"))
        proc = ctx.Process(target=_wait_in_fork, args=(owner, before, child))
        proc.start()
        try:
            assert parent.poll(10)
            assert parent.recv() == (False, False)
            challenger = DesktopSession(path)
            with pytest.raises(ValueError, match="busy"):
                challenger.acquire()
            owner.release()
            with challenger:
                assert proc.is_alive()
        finally:
            parent.send("exit")
            proc.join(10)
            if proc.is_alive():
                proc.kill()
                proc.join(10)
    assert proc.exitcode == 0


@pytest.mark.parametrize("unsafe", ["permissions", "symlink", "fifo", "hardlink"])
def test_rejects_unsafe_existing_file_without_replacing_it(tmp_path, unsafe):
    directory = tmp_path / "locks"
    directory.mkdir(mode=0o700)
    path = directory / "desktop.lock"
    if unsafe == "permissions":
        path.touch(mode=0o644)
        path.chmod(0o644)
    elif unsafe == "fifo":
        os.mkfifo(path, mode=0o600)
    else:
        target = tmp_path / "target"
        target.touch(mode=0o600)
        if unsafe == "symlink":
            path.symlink_to(target)
        else:
            os.link(target, path)
    before = path.lstat()
    with pytest.raises(ValueError), DesktopSession(path):
        pytest.fail("opened unsafe lock")
    assert path.lstat().st_ino == before.st_ino
    assert path.lstat().st_mode == before.st_mode


@pytest.mark.parametrize("unsafe", ["permissions", "symlink", "wrong_owner"])
def test_rejects_unsafe_lock_directory(tmp_path, monkeypatch, unsafe):
    directory = tmp_path / "locks"
    if unsafe == "symlink":
        target = tmp_path / "target"
        target.mkdir(mode=0o700)
        directory.symlink_to(target, target_is_directory=True)
    else:
        directory.mkdir(mode=0o700)
        if unsafe == "permissions":
            directory.chmod(0o755)
        else:
            other_uid = os.getuid() + 1
            monkeypatch.setattr(os, "getuid", lambda: other_uid)
    with pytest.raises(ValueError), DesktopSession(directory / "desktop.lock"):
        pytest.fail("opened lock in unsafe directory")
    assert not (directory / "desktop.lock").exists()


def test_rejects_writable_home_before_creating_user_lock(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o777)
    monkeypatch.setattr("pwd.getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))
    monkeypatch.setenv("HOME", str(home))
    with pytest.raises(ValueError), DesktopSession():
        pytest.fail("another account could replace user lock's ancestors")
    assert not (home / "Library").exists()


def test_external_release_revokes_guard_while_retaining_lock_for_its_owner(tmp_path):
    path = tmp_path / "locks" / "desktop.lock"
    with DesktopSession(path) as session:
        observation = session.observe(lambda: _frame("one"))
        revoked = Event()
        other_thread_state = []

        def request_release():
            session.release()
            other_thread_state.append(
                (session.guarded, session.held, session.accepts(observation))
            )
            revoked.set()

        with session.guard(observation):
            thread = Thread(target=request_release)
            thread.start()
            assert revoked.wait(2), "release waited for the guarded driver"
            assert other_thread_state == [(False, False, False)]
            assert session.guarded
            assert not session.held
            with pytest.raises(ValueError):
                session.acquire()
            with pytest.raises(ValueError, match="busy"), DesktopSession(path):
                pytest.fail("exclusive access lost during input")
        thread.join(5)
        assert not session.accepts(observation)
        with DesktopSession(path):
            assert not session.guarded


def test_external_release_during_capture_discards_returned_frame(tmp_path):
    path = tmp_path / "locks" / "desktop.lock"
    entered, finish = Event(), Event()

    def capture():
        entered.set()
        assert finish.wait(5)
        return _frame("revoked")

    with DesktopSession(path) as session, ThreadPoolExecutor(2) as pool:
        obtaining = pool.submit(session.observe, capture)
        try:
            assert entered.wait(2)
            pool.submit(session.release).result(timeout=2)
            assert not session.held
            with pytest.raises(ValueError):
                session.acquire()
            with pytest.raises(ValueError, match="busy"), DesktopSession(path):
                pytest.fail("released physical lock during capture")
        finally:
            finish.set()
        with pytest.raises(ValueError):
            obtaining.result(timeout=2)
        with DesktopSession(path):
            assert not session.held


def test_old_context_exit_preserves_new_thread_lease(tmp_path):
    path = tmp_path / "locks" / "desktop.lock"
    session = DesktopSession(path)
    entered, finish = Event(), Event()
    new_frame = []

    def new_owner():
        with session:
            new_frame.append(session.observe(lambda: _frame("new")))
            entered.set()
            assert finish.wait(5)

    with ThreadPoolExecutor(1) as pool:
        try:
            with session:
                old_frame = session.observe(lambda: _frame("old"))
                session.release()
                future = pool.submit(new_owner)
                assert entered.wait(2)
            assert session.held
            assert not session.accepts(old_frame)
            assert session.accepts(new_frame[0])
            with pytest.raises(ValueError, match="busy"), DesktopSession(path):
                pytest.fail("old with scope released a newer acquisition")
        finally:
            finish.set()
        future.result(timeout=2)
    with DesktopSession(path):
        assert not session.held


def test_conditional_release_only_revokes_original_acquisition(tmp_path):
    path = tmp_path / "locks" / "desktop.lock"
    session = DesktopSession(path)
    assert session.generation is None
    with session:
        original = session.generation
        assert original is not None
        session.release_if_current(original)
        assert session.generation is None
        session.acquire()
        resumed = session.generation
    try:
        assert resumed is not None and resumed != original
        session.release_if_current(None)
        session.release_if_current(original)
        with pytest.raises(ValueError, match="busy"), DesktopSession(path):
            pytest.fail("stale receipt released the new acquisition")
    finally:
        session.release_if_current(resumed)
    with DesktopSession(path):
        assert not session.held


def test_reentrant_release_invalidates_frame_and_finishes_guard_before_handoff(
    tmp_path,
):
    path = tmp_path / "locks" / "desktop.lock"
    with DesktopSession(path) as session:
        observation = session.observe(lambda: _frame("cleanup"))
        assert not session.guarded
        with session.guard(observation):
            session.release()
            assert session.guarded
            assert not session.held
            assert not session.accepts(observation)
            with pytest.raises(ValueError, match="busy"), DesktopSession(path):
                pytest.fail("other process may interfere with input cleanup")
        with DesktopSession(path):
            assert not session.guarded
            assert not session.held
