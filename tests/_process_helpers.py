"""Shared process helpers for subprocess-driven tests."""

import asyncio
import contextlib
import ctypes
import dataclasses
import errno
import importlib.util
import os
import pathlib
import re
import signal
import struct
import subprocess
import sys
import time
import types
from collections.abc import Callable, Generator
from io import StringIO
from typing import TYPE_CHECKING, Any, Literal, overload, override
from unittest.mock import create_autospec

from gymrat import process_group

if TYPE_CHECKING:
    import pytest

_POLL_INTERVAL_S = 0.025

_DEFAULT_WAIT_S = 5.0

# A child that writes nothing, sleeps, and never exits on its own — a stand-in
# for any long-running leader a test needs to kill or wait out.
SLEEPER_ARGV: tuple[str, ...] = (sys.executable, "-c", "import time; time.sleep(30)")

KILLPG_FAILED = "killpg failed"

# Stand-in win32 handles for the faked Job Object layer, which never touches a
# real process: distinct values so a process-handle close can be told apart
# from a job close.
JOB_HANDLE = 777
PROCESS_HANDLE = 4242

# Hard cap on how often a faked job may be polled for its live process count.
# The wait sleeps between polls, so the millisecond graces the job tests give
# admit a handful of polls, and fewer still on a slow machine. Only a wait that
# stopped honouring its deadline reaches this, and it turns that runaway loop
# into a failure instead of a hung suite.
_FAKE_JOB_QUERY_CAP = 200

# ``ctypes.WinError`` is bound only on Windows, but the production refusal paths
# format it into their warning, so the faked platform hands them a stand-in.
FAKE_WIN_ERROR = "the host refused the call"

# NTSTATUS codes the faked ``NtResumeProcess`` answers with: ``STATUS_SUCCESS``
# and the ``STATUS_ACCESS_DENIED`` a locked-down host replies with.
_NT_STATUS_SUCCESS = 0
_NT_STATUS_ACCESS_DENIED = 0xC0000022

# A script whose process group ends up holding only a zombie once its own
# process is killed and reaped. It forks a holder; the holder forks a member
# that exits at once, waits for that exit without reaping it, moves itself into
# a group of its own, and writes its pid to ``argv[1]``. The member stays a
# zombie in the script's group for as long as the holder lives, the state an
# orphaned grandchild is in while it waits for init to reap it. The holder
# detaches from the inherited stdio so it never keeps a caller's pipes open.
ZOMBIE_ONLY_GROUP_SCRIPT = """
import os, sys, time
pid_file = sys.argv[1]
if os.fork() == 0:
    member = os.fork()
    if member == 0:
        os._exit(0)
    if hasattr(os, 'waitid'):
        os.waitid(os.P_PID, member, os.WEXITED | os.WNOWAIT)
    else:
        # macOS before Python 3.13: getpgid stops finding a process once it
        # is a zombie, which is how its exit is awaited without reaping it.
        while True:
            try:
                os.getpgid(member)
            except ProcessLookupError:
                break
            time.sleep(0.005)
    os.setpgid(0, 0)
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    with open(pid_file, 'w') as out:
        out.write(str(os.getpid()) + '\\n')
    time.sleep(30)
    os._exit(0)
time.sleep(30)
"""


# The repository root, so a child script can import the ``tests`` package
# alongside the installed ``gymrat``.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def spawn_child_script(
    directory: pathlib.Path, name: str, source: str, *args: str
) -> subprocess.Popen[str]:
    """Write ``source`` to ``<directory>/<name>.py`` and start it as a child.

    The child runs from the repository root with the root on ``PYTHONPATH``, so
    it can import the ``tests`` package as well as ``gymrat``. Its stderr is
    piped in text mode.

    Args:
        directory: Where the script is written.
        name: The script's file stem.
        source: The script's Python source.
        *args: The script's command-line arguments.

    Returns:
        The started child.
    """
    script = directory / f"{name}.py"
    script.write_text(source, encoding="utf-8")
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{existing}" if existing else str(_REPO_ROOT)
    return subprocess.Popen(  # noqa: S603 -- argv is a fixed list, not shell-injected
        [sys.executable, str(script), *args],
        cwd=str(_REPO_ROOT),
        env=env,
        stderr=subprocess.PIPE,
        text=True,
    )


def dead_pid() -> int:
    """Return a pid that is certainly gone: the child ran and was reaped."""
    proc = subprocess.Popen([sys.executable, "-c", ""])
    proc.wait()
    return proc.pid


def _process_state(pid: int) -> str | None:
    """Read the kernel's one-letter state for ``pid``, without reaping it.

    Args:
        pid: The process to probe.

    Returns:
        The state letter (``"Z"`` for a zombie), or ``None`` once the process
        is no longer listed.
    """
    if sys.platform == "linux":
        try:
            stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return None
        # The state letter is the first field after the comm field, which is
        # parenthesized and may itself contain spaces and parentheses.
        _, _, after_comm = stat.rpartition(")")
        fields = after_comm.split()
        return fields[0] if fields else None
    state = subprocess.run(  # noqa: S603 -- argv is a fixed list, not shell-injected
        ["/bin/ps", "-o", "state=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return state[:1] or None


def is_zombie(pid: int) -> bool:
    """Report whether ``pid`` has exited and still waits to be reaped, checked without reaping it.

    Args:
        pid: The process to probe.

    Returns:
        True while ``pid`` is a zombie; False while it runs or once it is reaped.
    """
    return _process_state(pid) == "Z"


def is_alive(pid: int) -> bool:
    """Report whether a process is still running.

    A zombie counts as dead: it has run its last instruction and only its exit
    status survives.

    Args:
        pid: The process ID to probe.

    Returns:
        True while the process exists and has not yet exited.

    Raises:
        NotImplementedError: On Windows, where ``os.kill`` terminates the
            process for any signal but the console-control ones, so probing
            would kill the process it means to watch.
    """
    if sys.platform == "win32":
        msg = "is_alive cannot probe a pid on Windows without killing it"
        raise NotImplementedError(msg)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # ``os.kill(pid, 0)`` still succeeds for a zombie, so a grandchild killed with
    # its process group looks alive until whoever inherited it calls ``wait``.
    # That reap is scheduled by the kernel, not by the test, so treating a zombie
    # as alive makes every kill assertion race against an unrelated reaper. The
    # reap can also land between that probe and the state read, leaving no entry.
    return _process_state(pid) not in {None, "Z"}


async def poll_until(
    ready: Callable[[], bool],
    timeout_s: float,
    on_timeout: Callable[[], Exception],
) -> None:
    """Poll ``ready`` on the running loop until it holds.

    Args:
        ready: The condition to wait for; it must not block.
        timeout_s: Seconds to poll before giving up.
        on_timeout: Builds the error to raise, called only once the wait has
            expired so its message can describe the state at that point.

    Raises:
        Exception: Whatever ``on_timeout`` builds, once ``ready`` has not held
            within ``timeout_s``.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not ready():
        if loop.time() > deadline:
            raise on_timeout()
        await asyncio.sleep(_POLL_INTERVAL_S)


def poll_until_blocking(
    ready: Callable[[], bool],
    timeout_s: float,
    on_timeout: Callable[[], Exception],
) -> None:
    """Block, polling ``ready`` until it holds.

    The synchronous twin of ``poll_until``, for tests that wait without an
    event loop.

    Args:
        ready: The condition to wait for.
        timeout_s: Seconds to poll before giving up.
        on_timeout: Builds the error to raise, called only once the wait has
            expired so its message can describe the state at that point.

    Raises:
        Exception: Whatever ``on_timeout`` builds, once ``ready`` has not held
            within ``timeout_s``.
    """
    deadline = time.monotonic() + timeout_s
    while not ready():
        if time.monotonic() > deadline:
            raise on_timeout()
        time.sleep(_POLL_INTERVAL_S)


async def wait_until_dead(pid: int, timeout_s: float = _DEFAULT_WAIT_S) -> None:
    """Poll until the process with ``pid`` no longer exists.

    Args:
        pid: The process ID to wait on.
        timeout_s: Seconds to poll before giving up.

    Raises:
        AssertionError: The process is still alive after ``timeout_s``.
    """
    await poll_until(
        lambda: not is_alive(pid),
        timeout_s,
        lambda: AssertionError(f"process {pid} was still alive after {timeout_s}s"),
    )


def wait_until_dead_blocking(pid: int, timeout_s: float = _DEFAULT_WAIT_S) -> None:
    """Block until the process with ``pid`` no longer exists.

    The synchronous twin of ``wait_until_dead``, for tests that drive a
    subprocess without an event loop.

    Args:
        pid: The process ID to wait on.
        timeout_s: Seconds to poll before giving up.

    Raises:
        AssertionError: The process is still alive after ``timeout_s``.
    """
    poll_until_blocking(
        lambda: not is_alive(pid),
        timeout_s,
        lambda: AssertionError(f"process {pid} was still alive after {timeout_s}s"),
    )


def read_pid_file(pid_path: pathlib.Path) -> int | None:
    """Read the pid a process wrote to ``pid_path``, as ``echo $$ >`` writes it.

    A write is complete only once it ends in a newline. A pid of 0 or below
    passed to ``os.kill`` or ``os.killpg`` would signal the test's own process
    group.

    Args:
        pid_path: The pid file to read.

    Returns:
        The process ID, or ``None`` while the file is absent, still being
        written, or holds no positive pid.
    """
    try:
        raw = pid_path.read_text()
    except (FileNotFoundError, PermissionError):
        # Windows refuses the read while the writer still holds the file open.
        return None
    if not raw.endswith("\n"):
        return None
    pid = int(raw)
    return pid if pid > 0 else None


@dataclasses.dataclass(slots=True)
class _PidProbe:
    """Polls a pid file, keeping the pid from the read that found it complete."""

    path: pathlib.Path
    # 0 is never a pid ``read_pid_file`` accepts, so it marks "not read yet".
    pid: int = 0

    def ready(self) -> bool:
        self.pid = read_pid_file(self.path) or 0
        return self.pid > 0

    def never_appeared(self) -> TimeoutError:
        return TimeoutError(f"pid never appeared at {self.path}")


async def wait_for_pid_file(pid_path: pathlib.Path, timeout_s: float = _DEFAULT_WAIT_S) -> int:
    """Poll until ``pid_path`` holds a pid ``read_pid_file`` accepts, then return it.

    Args:
        pid_path: The pid file to poll.
        timeout_s: Seconds to poll before giving up.

    Returns:
        The process ID read from the file.

    Raises:
        TimeoutError: No complete pid appears within ``timeout_s``.
    """
    probe = _PidProbe(pid_path)
    await poll_until(probe.ready, timeout_s, probe.never_appeared)
    return probe.pid


def wait_for_pid_file_blocking(pid_path: pathlib.Path, timeout_s: float = _DEFAULT_WAIT_S) -> int:
    """Block until ``pid_path`` holds a pid ``read_pid_file`` accepts, then return it.

    The synchronous twin of ``wait_for_pid_file``, for tests that drive a
    subprocess without an event loop.

    Args:
        pid_path: The pid file to poll.
        timeout_s: Seconds to poll before giving up.

    Returns:
        The process ID read from the file.

    Raises:
        TimeoutError: No complete pid appears within ``timeout_s``.
    """
    probe = _PidProbe(pid_path)
    poll_until_blocking(probe.ready, timeout_s, probe.never_appeared)
    return probe.pid


async def wait_for_file(path: pathlib.Path, timeout_s: float = _DEFAULT_WAIT_S) -> None:
    """Poll until ``path`` exists.

    Args:
        path: The file to wait for.
        timeout_s: Seconds to poll before giving up.

    Raises:
        TimeoutError: ``path`` has not appeared within ``timeout_s``.
    """
    await poll_until(path.exists, timeout_s, lambda: TimeoutError(f"file never appeared at {path}"))


@contextlib.contextmanager
def reaped[P: subprocess.Popen[Any]](proc: P) -> Generator[P]:
    """Hand ``proc`` back, then kill and reap it on the way out if it is still running.

    Whatever path the block takes, no child outlives it and none of its pipes
    stays open: a child still running is killed and drained through
    ``communicate``, and the pipes of one that already exited are closed.

    Args:
        proc: The child to guard.

    Yields:
        ``proc`` itself.
    """
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def record_subprocess_runs(
    monkeypatch: "pytest.MonkeyPatch",
    run: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> list[list[str]]:
    """Stub ``subprocess.run`` to record every call's argv before handing the call to ``run``.

    Args:
        monkeypatch: Patches ``subprocess.run`` for the duration of the test.
        run: What each recorded call returns or raises; ``None`` reports a
            clean exit without running anything.

    Returns:
        The list each call's argv is appended to, in call order.
    """
    argv_calls: list[list[str]] = []

    def record_run(
        args: list[str], *rest: object, **kwargs: object
    ) -> subprocess.CompletedProcess[Any]:
        argv_calls.append(args)
        if run is None:
            return subprocess.CompletedProcess(args, 0)
        return run(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "run", record_run)
    return argv_calls


@overload
def run_with_closed_reader(
    argv: list[str],
    *,
    stream: Literal["stdout", "stderr"],
    text: Literal[True],
    **run_kwargs: Any,
) -> subprocess.CompletedProcess[str]: ...


@overload
def run_with_closed_reader(
    argv: list[str],
    *,
    stream: Literal["stdout", "stderr"],
    text: Literal[False] | None = None,
    **run_kwargs: Any,
) -> subprocess.CompletedProcess[bytes]: ...


def run_with_closed_reader(
    argv: list[str],
    *,
    stream: Literal["stdout", "stderr"],
    **run_kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run ``argv`` with ``stream`` writing into a pipe whose reader has already gone.

    The other output stream is captured through a pipe. The pipe is closed on
    return whether or not the child failed.

    Args:
        argv: The command to run.
        stream: The output stream wired to the closed pipe.
        **run_kwargs: Extra ``subprocess.run`` arguments such as ``cwd``, ``env``,
            ``input``, ``text`` and ``timeout``.

    Returns:
        The finished child, run with ``check=False``.
    """
    read_end, write_end = os.pipe()
    os.close(read_end)
    stdout = write_end if stream == "stdout" else subprocess.PIPE
    stderr = write_end if stream == "stderr" else subprocess.PIPE

    try:
        return subprocess.run(  # noqa: S603 -- caller passes a fixed argv
            argv,
            stdout=stdout,
            stderr=stderr,
            check=False,
            **run_kwargs,
        )
    finally:
        os.close(write_end)


def capture_spawns(
    monkeypatch: "pytest.MonkeyPatch",
    attr: str,
    into: list[asyncio.subprocess.Process] | None = None,
) -> list[asyncio.subprocess.Process]:
    """Wrap ``asyncio.<attr>`` to record every spawned ``Process``.

    The wrapper leaves the spawn itself real, so a test can reach into the
    captured child's stdio pipes or reap survivors on teardown.

    Args:
        monkeypatch: Patches ``asyncio.<attr>`` for the duration of the test.
        attr: The asyncio spawner to wrap, such as ``create_subprocess_exec``.
        into: A list to record into, so several spawners can share one;
            ``None`` records into a fresh list.

    Returns:
        The list each spawned process is appended to.
    """
    processes: list[asyncio.subprocess.Process] = [] if into is None else into
    real = getattr(asyncio, attr)

    async def wrapper(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        proc = await real(*args, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(asyncio, attr, wrapper)
    return processes


def killpg_warnings(recorded: "pytest.WarningsRecorder", pid: int) -> list[str]:
    """Return the messages of recorded runtime warnings that name the group ``pid``.

    Args:
        recorded: The warnings a test recorded.
        pid: The group whose kill the warnings would report.

    Returns:
        The messages of the ``RuntimeWarning`` entries naming ``pid``.
    """
    return [
        str(w.message)
        for w in recorded
        if issubclass(w.category, RuntimeWarning) and re.search(rf"\b{pid}\b", str(w.message))
    ]


def refuse_resume(_pid: int) -> bool:
    """Stand in for a host that cannot resume the suspended child."""
    return False


@dataclasses.dataclass(slots=True)
class CleanupRegistry:
    """The termination cleanups installed through a patched seam and not yet uninstalled.

    ``install_termination_cleanup`` hands back an uninstall callable, so recording
    both halves gives the live set at any moment: read it from inside a seam to see
    what is armed, and read it afterwards to see what was left behind.
    """

    _live: list[Callable[[], None]] = dataclasses.field(default_factory=list)
    _uninstall_counts: list[int] = dataclasses.field(default_factory=list)

    def install(self, cleanup: Callable[[], None]) -> Callable[[], None]:
        """Record *cleanup* as armed.

        Args:
            cleanup: The termination cleanup being installed.

        Returns:
            A callable that removes *cleanup* from the armed set and counts the call.
        """
        self._live.append(cleanup)
        slot = len(self._uninstall_counts)
        self._uninstall_counts.append(0)

        def uninstall() -> None:
            self._uninstall_counts[slot] += 1
            self._live = [live for live in self._live if live is not cleanup]

        return uninstall

    def live(self) -> list[Callable[[], None]]:
        """Return the cleanups installed and not yet uninstalled, in install order."""
        return list(self._live)

    def uninstall_counts(self) -> list[int]:
        """Return how many times each installed cleanup was uninstalled, in install order."""
        return list(self._uninstall_counts)


def track_cleanups(monkeypatch: "pytest.MonkeyPatch", module: str) -> CleanupRegistry:
    """Swap the cleanup installer ``module`` imported for a registry a test can read.

    Args:
        monkeypatch: The fixture that installs the swap.
        module: The dotted name of the module whose ``install_termination_cleanup``
            binding is swapped, e.g. ``"gymrat.worktree_sweep"``.

    Returns:
        The registry recording every cleanup ``module`` installs.
    """
    registry = CleanupRegistry()
    monkeypatch.setattr(f"{module}.install_termination_cleanup", registry.install)
    return registry


if sys.platform != "win32":
    # The real ``os.killpg``, captured at import so a stand-in can still reach it.
    # Windows has no ``killpg``, and the root conftest imports this module there.
    REAL_KILLPG = os.killpg


def _refuse_every_signal(_signal_number: int) -> bool:
    return True


def refuse_killpg(
    monkeypatch: "pytest.MonkeyPatch",
    refuses: Callable[[int], bool] = _refuse_every_signal,
) -> None:
    """Make ``os.killpg`` refuse with ``EPERM`` every signal ``refuses`` accepts.

    A signal it does not refuse goes to the real ``killpg``, so a test can still
    tear its run down after the refusal it asserted on.

    Args:
        monkeypatch: The fixture that installs the swap.
        refuses: Whether to refuse a given signal number; refuses every one by default.
    """

    def killpg(group_pid: int, signal_number: int) -> None:
        if refuses(signal_number):
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))
        REAL_KILLPG(group_pid, signal_number)

    monkeypatch.setattr(os, "killpg", create_autospec(REAL_KILLPG, side_effect=killpg))


class ProcessExit(BaseException):
    """Stands in for the ``os._exit`` that ends the process once a signal is handled."""


class InterruptedTerminal(StringIO):
    """A terminal file that runs a signal handler at one chosen write, then exits.

    ``interrupt_write`` arms it for the next write. The handler runs in place of
    that write, or right after the text lands when
    *lands* is true. ``at_exit`` then keeps what reached the terminal, and the
    write raises ``ProcessExit`` where the real process would end, so nothing
    written while the exception unwinds counts.
    """

    def __init__(self) -> None:
        super().__init__()
        self.at_exit = ""
        self._handler: Callable[[], object] | None = None
        self._lands = False

    def interrupt_write(self, handler: Callable[[], object], *, lands: bool = False) -> None:
        """Arm the terminal to run *handler* at the next write.

        Args:
            handler: Runs in place of the next write, or right after its text
                lands when *lands* is true.
            lands: Whether the write's text reaches the terminal before the
                handler runs.
        """
        self._handler, self._lands = handler, lands

    @override
    def write(self, text: str) -> int:
        handler = self._handler
        if handler is None:
            return super().write(text)
        self._handler = None
        if self._lands:
            super().write(text)
        handler()
        self.at_exit = self.getvalue()
        raise ProcessExit


# ---------------------------------------------------------------------------
# POSIX process groups, faked at the kernel boundary
# ---------------------------------------------------------------------------

# The C signature of ``sysctl``, so a stand-in receives real pointers to write through.
_SysctlFunction = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_void_p,
    ctypes.c_size_t,
)

# The macOS ``kinfo_proc`` layout, spelled out from <sys/sysctl.h> and
# <sys/proc.h> rather than read from the module under test, so a wrong value
# there cannot also shape the records these tests feed it.
_DARWIN_KINFO_PROC_SIZE = 648
_DARWIN_FLAG_AND_STATE = struct.Struct("=iB")  # p_flag, then p_stat right after it
_DARWIN_FLAG_AND_STATE_OFFSET = 32
_DARWIN_P_WEXIT = 0x2000
_DARWIN_SZOMB = 5
_DARWIN_RUNNING = 2


@dataclasses.dataclass(frozen=True, slots=True)
class ProbedLeader:
    """Stand-in ``os`` whose probes find every process present, and exited when ``exited`` is set.

    ``kill`` and ``killpg`` with signal 0 succeed, as they do on Linux for a
    zombie as much as for a running process; ``waitid`` reports an exit, and
    ``getpgid`` fails the lookup, only when ``exited`` is set. Every other
    attribute forwards to the real ``os`` module.
    """

    exited: bool

    P_PID: int = getattr(os, "P_PID", 0)
    WEXITED: int = getattr(os, "WEXITED", 0)
    WNOHANG: int = getattr(os, "WNOHANG", 0)
    WNOWAIT: int = getattr(os, "WNOWAIT", 0)

    def __getattr__(self, name: str) -> object:
        return getattr(os, name)

    def kill(self, pid: int, signal_number: int, /) -> None:
        pass

    def killpg(self, group_id: int, signal_number: int, /) -> None:
        pass

    def getpgid(self, pid: int, /) -> int:
        # macOS before Python 3.13 has no waitid, so an exit shows as a lookup failure.
        if self.exited:
            raise ProcessLookupError(pid)
        return pid

    def waitid(self, id_type: int, id_val: int, options: int, /) -> object:
        if not self.exited:
            return None
        return types.SimpleNamespace(si_pid=id_val, si_status=0, si_code=1)


@dataclasses.dataclass
class StubCLibrary:
    """Stand-in C library whose ``sysctl`` fails with ``failure_errno``, or lists ``listing`` when it is ``None``.

    A query without a buffer is told the byte length of ``listing``; a query
    with one gets as much of ``listing`` as fits, and is told its full length.
    """

    failure_errno: int | None
    listing: bytes = b""
    sysctl: object = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.sysctl = _SysctlFunction(self._sysctl)

    def _sysctl(
        self,
        _name: object,
        _name_length: int,
        old: ctypes.Array[ctypes.c_char] | None,
        old_length: "ctypes._Pointer[ctypes.c_size_t]",
        _new: object,
        _new_length: int,
    ) -> int:
        if self.failure_errno is not None:
            ctypes.set_errno(self.failure_errno)
            return -1
        if old is not None:
            ctypes.memmove(old, self.listing, min(old_length[0], len(self.listing)))
        old_length[0] = len(self.listing)
        return 0


def _darwin_record(flag: int, state: int) -> bytes:
    """One macOS ``kinfo_proc`` record with only its flag and state fields set.

    Args:
        flag: Value stored as ``p_flag``.
        state: Value stored as ``p_stat``.

    Returns:
        A ``_DARWIN_KINFO_PROC_SIZE``-byte record, zero everywhere else.
    """
    record = bytearray(_DARWIN_KINFO_PROC_SIZE)
    _DARWIN_FLAG_AND_STATE.pack_into(record, _DARWIN_FLAG_AND_STATE_OFFSET, flag, state)
    return bytes(record)


RUNNING_RECORD = _darwin_record(0, _DARWIN_RUNNING)
EXITING_RECORD = _darwin_record(_DARWIN_P_WEXIT, _DARWIN_RUNNING)
ZOMBIE_RECORD = _darwin_record(0, _DARWIN_SZOMB)


@dataclasses.dataclass
class FakeGroup:
    """Stand-in ``os`` and macOS C library for a group of one member, running until it is killed.

    The member runs until the group has been delivered more than
    ``kills_survived`` SIGKILLs, then lists as exiting. The kernel fails every
    ``killpg`` signal with ``signal_errno``, and every ``killpg`` probe with
    signal 0 with ``probe_errno``; ``None`` lets them through. Probes aside,
    every signal sent to the group lands in ``attempts``, and those let through land in
    ``delivered`` too. The leader has exited, as :class:`ProbedLeader` shows it;
    every other attribute forwards there.
    """

    kills_survived: int = 0
    signal_errno: int | None = None
    probe_errno: int | None = None
    attempts: list[int] = dataclasses.field(default_factory=list)
    delivered: list[int] = dataclasses.field(default_factory=list)
    library: StubCLibrary = dataclasses.field(
        default_factory=lambda: StubCLibrary(failure_errno=None, listing=RUNNING_RECORD)
    )
    _leader: ProbedLeader = dataclasses.field(default_factory=lambda: ProbedLeader(exited=True))

    def __getattr__(self, name: str) -> object:
        return getattr(self._leader, name)

    def killpg(self, _group_id: int, signal_number: int, /) -> None:
        if signal_number == 0:
            _fail_with(self.probe_errno)
            return
        self.attempts.append(signal_number)
        _fail_with(self.signal_errno)
        self.delivered.append(signal_number)
        if self.delivered.count(signal.SIGKILL) > self.kills_survived:
            self.library.listing = EXITING_RECORD

    def refuse(self) -> None:
        """Answer every ``killpg`` signal and probe with ``EPERM`` from now on."""
        self.signal_errno = self.probe_errno = errno.EPERM

    def accept(self) -> None:
        """Let every ``killpg`` signal and probe through from now on."""
        self.signal_errno = self.probe_errno = None

    def vanish(self) -> None:
        """Answer every ``killpg`` signal and probe with ``ESRCH`` from now on.

        The group is gone.
        """
        self.signal_errno = self.probe_errno = errno.ESRCH


def _fail_with(error_number: int | None) -> None:
    if error_number is not None:
        raise OSError(error_number, os.strerror(error_number))


# ---------------------------------------------------------------------------
# win32 Job Objects, faked so a POSIX run reaches them
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class FakeJobs:
    """Answers the Job Object calls of one child and records what was asked of it.

    ``active_counts`` is handed out one per accounting query, so a test can walk
    a job down to empty; once it runs out, every further query reports
    ``final_active``.
    """

    active_counts: list[int] = dataclasses.field(default_factory=list)
    final_active: int = 0
    creation_granted: bool = True
    """Whether ``CreateJobObjectW`` hands out a job, as a locked-down host would not."""

    assignment_granted: bool = True
    """Whether ``AssignProcessToJobObject`` accepts the child, as a locked-down host would not."""

    resume_granted: bool = True
    """Whether ``NtResumeProcess`` accepts the handle, as a locked-down host would not."""

    queried: list[int] = dataclasses.field(default_factory=list)
    closed: list[int] = dataclasses.field(default_factory=list)
    terminated: list[int] = dataclasses.field(default_factory=list)
    opened: dict[int, int] = dataclasses.field(default_factory=dict)
    """Pid behind each process handle handed out by ``OpenProcess``."""

    assigned: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    """Job handle and pid of each attempted assignment, granted or refused."""

    resumed: list[int] = dataclasses.field(default_factory=list)
    """Pid behind the handle of each successful resume."""


def fake_kernel32(jobs: FakeJobs) -> types.SimpleNamespace:
    """A ``kernel32`` stub that grants every job call ``jobs`` does not refuse."""

    def query_information_job_object(
        job: object,
        info_class: object,
        info: Any,
        *_args: object,
    ) -> int:
        active = jobs.active_counts.pop(0) if jobs.active_counts else jobs.final_active
        jobs.queried.append(active)
        assert len(jobs.queried) <= _FAKE_JOB_QUERY_CAP, (
            "the wait polled the job past every plausible grace instead of giving up"
        )
        # The production call passes ``ctypes.byref(struct)``; the struct it
        # reads the count back out of is what ``_obj`` reaches.
        info._obj.ActiveProcesses = active
        return 1

    def close_handle(handle: int) -> int:
        jobs.closed.append(handle)
        return 1

    def terminate_job_object(job: int, *_args: object) -> int:
        jobs.terminated.append(job)
        return 1

    def create_job_object(*_args: object) -> int:
        # A NULL handle is how ``CreateJobObjectW`` reports a refusal.
        return JOB_HANDLE if jobs.creation_granted else 0

    def open_process(_access: int, _inherit: bool, pid: int) -> int:
        jobs.opened[PROCESS_HANDLE] = pid
        return PROCESS_HANDLE

    def set_information_job_object(*_args: object) -> int:
        return 1

    def assign_process_to_job_object(job: int, process: int) -> int:
        jobs.assigned.append((job, jobs.opened[process]))
        return 1 if jobs.assignment_granted else 0

    return types.SimpleNamespace(
        CreateJobObjectW=create_job_object,
        SetInformationJobObject=set_information_job_object,
        OpenProcess=open_process,
        AssignProcessToJobObject=assign_process_to_job_object,
        CloseHandle=close_handle,
        TerminateJobObject=terminate_job_object,
        QueryInformationJobObject=query_information_job_object,
    )


def fake_ntdll(jobs: FakeJobs) -> types.SimpleNamespace:
    """An ``ntdll`` stub that resumes a handle ``jobs`` handed out, unless ``jobs`` refuses."""

    def resume_process(process: int) -> int:
        if not jobs.resume_granted:
            return _NT_STATUS_ACCESS_DENIED
        jobs.resumed.append(jobs.opened[process])
        return _NT_STATUS_SUCCESS

    return types.SimpleNamespace(NtResumeProcess=resume_process)


def win32_process_group(monkeypatch: "pytest.MonkeyPatch", jobs: FakeJobs) -> types.ModuleType:
    """Load a private copy of ``gymrat.process_group`` with its win32 job path bound.

    The job functions exist only under ``sys.platform == "win32"``, so reaching
    them from a POSIX run means executing the module source again with the
    platform faked and ``kernel32`` stubbed. The copy is the test's own; the
    imported module keeps its POSIX bindings. The platform stays faked for the
    rest of the test.

    Args:
        monkeypatch: Fakes the platform and the ``ctypes`` win32 bindings.
        jobs: Answers the copy's Job Object calls and records them.

    Returns:
        The private ``gymrat.process_group`` copy.
    """
    windll = types.SimpleNamespace(kernel32=fake_kernel32(jobs), ntdll=fake_ntdll(jobs))
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda: OSError(FAKE_WIN_ERROR), raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    spec = importlib.util.spec_from_file_location("process_group_win32", process_group.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
