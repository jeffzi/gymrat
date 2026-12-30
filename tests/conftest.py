"""Shared test environment baseline and scratch-repository fixtures.

Every test runs against one explicit environment. ``pytest_configure``
rebuilds ``os.environ`` from an allowlist before any test module is imported,
in the controller and in every ``pytest-xdist`` worker, so nothing the
developer's shell exports reaches code under test or the children it spawns;
an autouse fixture puts that baseline back after every test.

The scratch-repository fixtures build throwaway git repositories in the system
temp directory, each in its own ``tempfile.mkdtemp`` slot resolved through
``os.path.realpath`` (so macOS ``/var`` → ``/private/var`` matches what git
reports in ``worktree list``). Every repository is order-independent and safe
under ``pytest-xdist`` / ``pytest-randomly``.
"""

import asyncio
import contextlib
import importlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import NoReturn
from unittest.mock import create_autospec

import pytest

from gymrat import exec as exec_mod
from gymrat import signals
from gymrat.cli.console import set_color_override, set_debug_mode
from gymrat.signals import TERMINATION_SIGNALS
from gymrat.telemetry.provider import reset_tracing
from tests._git import head_of, init_scratch_repo, list_worktree_dirs
from tests._lock import held_supervise_lock, remove_lock_files
from tests._process_helpers import capture_spawns
from tests.loop._settle import start_with

#: How long teardown waits for one recorded child to be reaped.
_REAP_WAIT_S = 5

#: Names a test may inherit from the launching shell, value unchanged. An
#: allowlisted name the shell does not export stays absent. ``PATH`` and
#: ``VIRTUAL_ENV`` come from ``uv run`` and make ``sys.executable`` children
#: and ``git`` resolvable; ``CI`` selects Hypothesis's ``ci`` profile and
#: pytest's untruncated assertion output; the last four are the Windows
#: process set a child Python, ``expanduser``, ``shell=True`` and
#: ``shutil.which`` need.
BASELINE_ENV_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "USER",
        "LOGNAME",
        "SHELL",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "CI",
        "SYSTEMROOT",
        "USERPROFILE",
        "PATHEXT",
        "COMSPEC",
    }
)

#: Prefixes of inherited names kept alongside ``BASELINE_ENV_NAMES``: uv's
#: own settings, pytest's and its plugins' (xdist marks its workers with
#: ``PYTEST_XDIST_*``), and coverage's.
BASELINE_ENV_PREFIXES = ("UV_", "PYTEST_", "COVERAGE_")

#: Names every test sees with a fixed value, whatever the shell exports. The
#: git pair hides the developer's global and system config, so a setting such
#: as ``tag.gpgSign`` cannot change what a plain ``git tag`` does in a scratch
#: repo.
PINNED_ENV = {
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _live_environ() -> dict[str, str]:
    """Read the environment a child process inherits.

    ``os.environ`` is a snapshot taken at interpreter start, and native code can
    write the real environment behind it: pytest imports ``readline`` before any
    ``pytest_configure``, and GNU readline then exports ``LINES`` and
    ``COLUMNS``. A child inherits the real block, so it reports those names too.

    Returns:
        The process's real environment block, as a fresh child reports it.
    """
    probe = "import json, os; print(json.dumps(dict(os.environ)))"
    output = subprocess.run(  # noqa: S603 -- argv is sys.executable with a fixed probe, not shell-injected
        [sys.executable, "-I", "-S", "-c", probe], check=True, capture_output=True, text=True
    ).stdout
    return json.loads(output)


def pytest_configure() -> None:
    """Rebuild the environment as the allowlisted baseline before collection.

    Runs in the controller and again in every xdist worker, which inherits the
    rebuilt environment; a second rebuild keeps it unchanged. ``os.environ`` is
    first brought in line with the real environment, so names written behind it
    are cleared with the rest and no child process inherits them. Also imports
    ``typer.rich_utils`` under that baseline, so typer's once-per-process
    terminal detection never sees the shell or an earlier test's variables.
    """
    os.environ.update({**_live_environ(), **os.environ})
    kept = {
        name: value
        for name, value in os.environ.items()
        if name in BASELINE_ENV_NAMES or name.startswith(BASELINE_ENV_PREFIXES)
    }
    os.environ.clear()
    os.environ.update(kept | PINNED_ENV)
    # typer.rich_utils decides once, at first import, whether to force a
    # terminal from FORCE_COLOR, PY_COLORS and GITHUB_ACTIONS. Importing it
    # under the baseline keeps a test that sets FORCE_COLOR before that first
    # import from forcing a terminal for every later test in its worker.
    importlib.import_module("typer.rich_utils")


@pytest.fixture(autouse=True)
def _restore_signal_dispositions() -> Iterator[None]:
    """Start every test on fresh signal state and restore termination-signal dispositions after it."""
    saved = {sig: signal.getsignal(sig) for sig in TERMINATION_SIGNALS}
    # Un-wiring the OS dispositions alone would strand the module's
    # installed-signals bookkeeping: the next install would then no-op and
    # leave a real signal on the default handler. A fresh state object per test
    # empties that bookkeeping along with every cleanup, escalation action,
    # flag, deferred signal and pending exit output an earlier test left. A
    # deferral still open from an earlier test settles on the state it entered
    # with, so it cannot reach this one.
    #
    # A private patcher, not the shared `monkeypatch` fixture: requesting that
    # here would set it up before every other fixture, so the test's own
    # patches would be undone only after those fixtures were torn down.
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(signals, "_state", signals._SignalState())
        yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


class _ProcessExitedError(BaseException):
    """Raised by the stubbed exit seam so a handler unwinds where it would exit.

    A ``BaseException``, like the ``SystemExit`` a real exit is closest to, so
    no ``except Exception`` between the exit and the test swallows it.

    Args:
        code: The exit code the stubbed exit was called with.
    """

    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__(f"exit_process({code})")


@pytest.fixture
def color_env(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None, str | None], None]:
    """Return a setter leaving exactly the given ``FORCE_COLOR`` and ``NO_COLOR`` set; ``None`` clears one."""

    def apply(force_color: str | None, no_color: str | None) -> None:
        for name, value in (("FORCE_COLOR", force_color), ("NO_COLOR", no_color)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)

    return apply


@pytest.fixture
def faked_win32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows' platform name, path separators and executable extensions, on any host."""
    monkeypatch.setattr(sys, "platform", "win32")
    # A POSIX host knows only `/` as a separator; win32 also splits paths on `\`.
    monkeypatch.setattr(os, "altsep", "\\")
    monkeypatch.setattr(os, "pathsep", ";")
    monkeypatch.setenv("PATHEXT", ".COM;.EXE")


@pytest.fixture
def recorded_exits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, float]]:
    """Stub the process exit to record each code and its ``time.monotonic`` moment, then return."""
    exits: list[tuple[int, float]] = []

    def record_exit(code: int) -> None:
        exits.append((code, time.monotonic()))

    monkeypatch.setattr(
        signals, "exit_process", create_autospec(signals.exit_process, side_effect=record_exit)
    )
    return exits


@pytest.fixture
def raise_signal(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], int]:
    """Stub the process exit and return a helper that runs the installed signal handler."""
    # The termination handler must exit through `signals.exit_process`, the seam
    # stubbed below. A handler that calls `os._exit` itself, or that kept the
    # real seam bound from before the replacement, would otherwise take the test
    # worker down with no assertion naming the bypass.

    def bypassed(code: int) -> NoReturn:
        pytest.fail(f"os._exit({code}) reached without going through the replaced exit seam")

    monkeypatch.setattr(os, "_exit", create_autospec(os._exit, side_effect=bypassed))

    # Emitting a real signal would take the test runner down, so the helper
    # fetches the handler via signal.getsignal and calls it directly. With the
    # exit seam stubbed to raise, the handler unwinds exactly where the real one
    # would exit, and the helper reports the exit code.
    #
    # A signal delivered while another is being handled (a call made from
    # inside a cleanup) ends the process for both: its exit unwinds through the
    # outer handler, and the outermost call reports the code.
    depth = 0

    def fake_exit(code: int) -> None:
        raise _ProcessExitedError(code)

    monkeypatch.setattr(
        signals, "exit_process", create_autospec(signals.exit_process, side_effect=fake_exit)
    )

    def _raise(signal_number: int) -> int:
        nonlocal depth
        handler = signal.getsignal(signal_number)
        if not callable(handler):
            pytest.fail(f"no handler installed for signal {signal_number}")
        depth += 1
        try:
            handler(signal_number, None)
        except _ProcessExitedError as exited:
            if depth > 1:
                raise
            return exited.code
        finally:
            depth -= 1
        pytest.fail("handler returned instead of exiting")

    return _raise


@pytest.fixture(autouse=True)
def _restore_env_baseline() -> Iterator[None]:
    """Put ``os.environ`` back to its pre-test contents after every test."""
    # A plain snapshot rather than a MonkeyPatch context, which would only undo
    # its own calls and miss a direct `os.environ` write. No dependency on the
    # `monkeypatch` fixture either: that would reorder its teardown after
    # module-level autouse cleanups, running them under still-active patches.
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _reset_color() -> Iterator[None]:
    """Reset the color override before and after every test."""
    set_color_override(override=None)
    yield
    set_color_override(override=None)


@pytest.fixture(autouse=True)
def isolate_tracing_provider() -> Iterator[None]:
    """Start and end every test with no tracing provider."""
    reset_tracing()
    yield
    reset_tracing()


@pytest.fixture(autouse=True)
def isolate_live_groups() -> Iterator[None]:
    """Give every test its own empty live process-group registry."""
    # A private patcher rather than the ``monkeypatch`` fixture, so this autouse
    # fixture does not pull every test's ``monkeypatch`` setup ahead of the
    # environment baseline.
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(exec_mod, "_live_process_groups", set())
        yield


@pytest.fixture(autouse=True)
def _reset_debug() -> Iterator[None]:
    """Turn debug mode off before and after every test."""
    set_debug_mode(enabled=False)
    yield
    set_debug_mode(enabled=False)


@pytest.fixture
def restrict_mode() -> Iterator[Callable[[Path, int], None]]:
    """Set a path's mode bits for the test; the previous ones are restored on teardown."""
    previous: list[tuple[Path, int]] = []

    def restrict(path: Path, mode: int) -> None:
        previous.append((path, stat.S_IMODE(path.stat().st_mode)))
        path.chmod(mode)

    yield restrict
    for path, mode in reversed(previous):
        path.chmod(mode)


@pytest.fixture
def stray_process_ids() -> Iterator[list[int]]:
    """Collect PIDs a test spawned and SIGKILL any still alive on teardown."""
    process_ids: list[int] = []
    yield process_ids

    for pid in process_ids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@pytest.fixture
async def spawned_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[list[asyncio.subprocess.Process]]:
    """Record every child ``exec`` or ``exec_argv`` spawns, reaping survivors in-loop."""
    processes: list[asyncio.subprocess.Process] = []
    for spawner in ("create_subprocess_shell", "create_subprocess_exec"):
        capture_spawns(monkeypatch, spawner, processes)
    try:
        yield processes
    finally:
        # Reaping while the loop still runs lets asyncio finalize each child's
        # transport in-loop, so no orphaned transport lingers for a later test's
        # forced garbage collection to finalize against a closed loop.
        for proc in processes:
            if proc.returncode is None and proc.pid:
                with contextlib.suppress(OSError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            with contextlib.suppress(TimeoutError, ProcessLookupError):
                await asyncio.wait_for(proc.wait(), _REAP_WAIT_S)


@pytest.fixture
def reap_groups() -> Iterator[list[int]]:
    """Track process-group leaders and hard-kill any survivor on teardown."""
    leaders: list[int] = []
    try:
        yield leaders
    finally:
        for pid in leaders:
            # A leader that already exited still names its group, so a group whose
            # leader died while a child lives on is reaped by the leader's pid.
            try:
                group = os.getpgid(pid)
            except ProcessLookupError:
                group = pid
            with contextlib.suppress(OSError):
                os.killpg(group, signal.SIGKILL)


def _remove_stranded_worktrees(repo_dir: str) -> None:
    """Delete worktree directories a run stranded, keeping temp dirs clean.

    A test may move or delete its scratch repository; git then has no registry
    left to list, so the repository is skipped rather than failing teardown for
    every repository after it. Starting git in the vanished directory fails with
    ``FileNotFoundError`` on POSIX and ``NotADirectoryError`` on Windows.

    Args:
        repo_dir: The scratch repository whose registered worktrees are removed.
    """
    try:
        stranded = list_worktree_dirs(repo_dir, include_main=False)
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return
    for directory in stranded:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def create_scratch_repo() -> Iterator[Callable[[], str]]:
    """Factory yielding fresh scratch repositories, all cleaned up on teardown."""
    created: list[str] = []
    original_cwd = Path.cwd()

    def factory() -> str:
        directory = init_scratch_repo()
        created.append(directory)
        return directory

    try:
        yield factory
    finally:
        if Path.cwd() != original_cwd and original_cwd.is_dir():
            os.chdir(original_cwd)
        for directory in created:
            _remove_stranded_worktrees(directory)
            shutil.rmtree(directory, ignore_errors=True)
            # Every process using the locks is dead by cleanup time.
            remove_lock_files(directory)


@pytest.fixture
def repo(create_scratch_repo: Callable[[], str], monkeypatch: pytest.MonkeyPatch) -> str:
    """A fresh scratch repository, chdir'd into so the command runs there."""
    root = create_scratch_repo()
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def session_repo(repo: str) -> str:
    """The scratch repository with an open session on ``main``."""
    start_with(repo)
    return repo


@pytest.fixture
def root(tmp_path: Path) -> Iterator[str]:
    """A fake repo root with the .gymrat session directory, its lock files removed at teardown."""
    session = tmp_path / ".gymrat"
    session.mkdir()
    yield str(tmp_path)
    remove_lock_files(str(tmp_path))


@pytest.fixture
def supervise_lock(root: str, request: pytest.FixtureRequest) -> Iterator[None]:
    """Hold the real supervise lock for ``root``, unless the test parametrizes it ``False``."""
    if getattr(request, "param", True):
        with held_supervise_lock(root):
            yield
    else:
        yield


@pytest.fixture
def repo_head(repo: str) -> str:
    """The commit SHA ``repo`` starts at."""
    return head_of(repo)


@pytest.fixture(
    params=[
        pytest.param(False, id="git-missing"),
        pytest.param(
            True,
            id="git-not-executable",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows ignores the execute bit"
            ),
        ),
    ]
)
def unusable_git(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave ``PATH`` holding one directory where git is absent or lacks the execute bit."""
    if request.param:
        blocked = tmp_path / "git"
        blocked.write_text("#!/bin/sh\n", encoding="utf-8")
        blocked.chmod(0o644)
    monkeypatch.setenv("PATH", str(tmp_path))
