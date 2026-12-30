"""Behavioral tests for probing and signalling POSIX process groups."""

import asyncio
import dataclasses
import errno
import os
import signal
import subprocess
import sys
import warnings
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path

import pytest

from gymrat import process_group
from gymrat.process_group import (
    kill_process_group,
    terminate_process_group,
    wait_for_process_group_exit,
    wait_for_process_group_exit_async,
)
from tests._clock import WaitClock, install_wait_clock, within_hang_guard
from tests._platform import needs_posix_process_groups
from tests._process_helpers import (
    EXITING_RECORD,
    FAKE_WIN_ERROR,
    JOB_HANDLE,
    PROCESS_HANDLE,
    RUNNING_RECORD,
    SLEEPER_ARGV,
    ZOMBIE_ONLY_GROUP_SCRIPT,
    ZOMBIE_RECORD,
    FakeGroup,
    FakeJobs,
    ProbedLeader,
    StubCLibrary,
    dead_pid,
    killpg_warnings,
    record_subprocess_runs,
    refuse_killpg,
    wait_for_pid_file,
    wait_until_dead,
    win32_process_group,
)

# The taskkill-fallback test and the win32 Job Object tests at the end fake the
# platform and run everywhere; every other test needs real POSIX process groups.

# Grace a wait on the fake clock is given. It costs no real time, so it is sized
# to sit far above the real time a fake-clock wait takes.
_WAIT_S = 10.0

# How far past its grace a wait may run on the fake clock: one poll of the
# group, which the wait sleeps between checks.
_ONE_POLL_S = 0.01

# Real seconds a fake-clock wait may take: far below ``_WAIT_S``, so a wait
# that slept on real time instead fails rather than passing slowly.
_HANG_GUARD_S = _WAIT_S / 2

# What a wait shows on the fake clock: it returned without sleeping, or it slept
# until the clock reached its grace, give or take one poll.
_NO_SLEEP = 0.0
_TIMED_OUT = pytest.approx(_WAIT_S, abs=_ONE_POLL_S)

# Group id and member pid listed in a fake ``/proc``. Every probe of them goes
# through a stand-in ``os``, so they never reach a real process.
_FAKE_GROUP = 424242
_FAKE_MEMBER = 424243

# The fields a Linux ``/proc/<pid>/stat`` line carries after the process group
# id: session, tty, terminal foreground group, flags, then fault and time counters.
_STAT_TAIL = "0 -1 4194560 120 0 0 0 3 1 0 0 20 0 1 0 5000"

# A process name the kernel cut at its 15-byte limit in the middle of a
# multi-byte character: the first two of the three UTF-8 bytes of "€".
_CUT_NAME = b"bench-costs-5" + "€".encode()[:2]


@dataclasses.dataclass(frozen=True, slots=True)
class FakeProcess:
    """A process listed in a fake ``/proc``, in the group ``group_id`` (``_FAKE_GROUP`` by default)."""

    pid: int
    state: str
    comm: bytes = b"bench"
    group_id: int = _FAKE_GROUP
    readable: bool = True

    def write(self, proc_root: Path) -> None:
        """Write this process's ``stat`` file, laid out as Linux lays it out.

        An unreadable process stands for another user's: its ``stat`` file is
        left with no permissions, so reading it fails.

        Args:
            proc_root: Directory standing in for ``/proc``; the process's entry
                directory is created beneath it.
        """
        entry = proc_root / str(self.pid)
        entry.mkdir(exist_ok=True)
        head = f"{self.pid} (".encode()
        tail = f") {self.state} 1 {self.group_id} {_STAT_TAIL}\n".encode()
        stat = entry / "stat"
        stat.write_bytes(head + self.comm + tail)
        if not self.readable:
            stat.chmod(0)


# Root reads a file whatever its permissions, so an unreadable fake ``stat``
# file cannot be made for it.
_RUNS_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0

# The exited, not yet reaped, leader every fake group below starts from.
_ZOMBIE_LEADER = FakeProcess(_FAKE_GROUP, state="Z")


@dataclasses.dataclass
class ReapedMidProbe:
    """Stand-in ``os`` whose child is reaped by another thread during the zombie probe.

    ``kill(pid, 0)`` finds the process until ``waitid`` runs; ``waitid`` then
    fails with ``ChildProcessError`` because the reap won the race, and from
    that point on the pid no longer exists. Every other attribute forwards to
    the real ``os`` module.
    """

    reaped: bool = False

    P_PID: int = getattr(os, "P_PID", 0)
    WEXITED: int = getattr(os, "WEXITED", 0)
    WNOHANG: int = getattr(os, "WNOHANG", 0)
    WNOWAIT: int = getattr(os, "WNOWAIT", 0)

    def __getattr__(self, name: str) -> object:
        return getattr(os, name)

    def kill(self, pid: int, signal_number: int, /) -> None:
        if self.reaped:
            raise ProcessLookupError(pid)

    def waitid(self, id_type: int, id_val: int, options: int, /) -> object:
        self.reaped = True
        raise ChildProcessError(id_val)


def _refuses_all_but_probe(signal_number: int) -> bool:
    return signal_number != 0


@pytest.fixture
def sleeping_group_leader() -> Iterator[subprocess.Popen[bytes]]:
    """A running child leading a process group of its own, killed and reaped on teardown."""
    proc = subprocess.Popen(SLEEPER_ARGV, start_new_session=True)  # noqa: S603 -- argv is a fixed list, not shell-injected
    yield proc
    proc.kill()
    proc.wait()


@pytest.fixture
async def orphaned_zombie_group(tmp_path: Path, stray_process_ids: list[int]) -> int:
    """The id of a group whose leader was killed and reaped, leaving only a zombie member."""
    holder_pid_file = tmp_path / "holder.pid"
    leader = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        ZOMBIE_ONLY_GROUP_SCRIPT,
        str(holder_pid_file),
        start_new_session=True,
    )
    stray_process_ids.append(await wait_for_pid_file(holder_pid_file))
    leader.kill()
    await leader.wait()
    return leader.pid


@pytest.fixture
def linux_proc_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty fake ``/proc`` the module reads as the host's, under a faked Linux platform."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    (proc_root / "meminfo").write_text("MemTotal: 1024 kB\n")
    (proc_root / "sys").mkdir()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(process_group, "PROC_ROOT", proc_root)
    return proc_root


@pytest.fixture
def wait_clock(monkeypatch: pytest.MonkeyPatch) -> WaitClock:
    """Run the process-group waits on a fake clock that advances only when they sleep."""
    return install_wait_clock(monkeypatch, process_group)


@pytest.fixture
def exiting_child() -> Iterator[subprocess.Popen[bytes]]:
    """A child that exits at once, reaped on teardown."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    yield proc
    proc.wait()


@needs_posix_process_groups
@pytest.mark.usefixtures("linux_proc_root")
def test_wait_for_process_group_exit_when_leader_reaped_during_probe_does_return_without_sleeping(
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
) -> None:
    monkeypatch.setattr(process_group, "os", ReapedMidProbe())

    with within_hang_guard(_HANG_GUARD_S):
        wait_for_process_group_exit([_FAKE_GROUP], _WAIT_S)

    assert wait_clock.sleeps == []


def _child_leader(leader: subprocess.Popen[bytes]) -> int:
    return leader.pid


def _parent_process(_leader: subprocess.Popen[bytes]) -> int:
    return os.getppid()


@needs_posix_process_groups
@pytest.mark.parametrize(
    "leader_of",
    [
        pytest.param(_child_leader, id="child-leader"),
        pytest.param(_parent_process, id="non-child-leader"),
    ],
)
def test_wait_for_process_group_exit_when_leader_running_does_sleep_until_the_timeout(
    sleeping_group_leader: subprocess.Popen[bytes],
    wait_clock: WaitClock,
    leader_of: Callable[[subprocess.Popen[bytes]], int],
) -> None:
    with within_hang_guard(_HANG_GUARD_S):
        wait_for_process_group_exit([leader_of(sleeping_group_leader)], _WAIT_S)

    assert wait_clock.now == _TIMED_OUT


@needs_posix_process_groups
async def test_wait_for_process_group_exit_when_leader_is_zombie_does_return_without_sleeping(
    exiting_child: subprocess.Popen[bytes],
    wait_clock: WaitClock,
) -> None:
    await wait_until_dead(exiting_child.pid)

    with within_hang_guard(_HANG_GUARD_S):
        wait_for_process_group_exit([exiting_child.pid], _WAIT_S)

    assert wait_clock.sleeps == []


@needs_posix_process_groups
@pytest.mark.parametrize(
    ("listed", "slept"),
    [
        pytest.param(
            [
                _ZOMBIE_LEADER,
                FakeProcess(_FAKE_MEMBER, state="S", comm=f"a) Z 1 {_FAKE_GROUP}".encode()),
            ],
            _TIMED_OUT,
            id="member-name-mimics-zombie-fields",
        ),
        pytest.param(
            [
                _ZOMBIE_LEADER,
                FakeProcess(_FAKE_MEMBER, state="S"),
                FakeProcess(_FAKE_MEMBER + 1, state="S", comm=_CUT_NAME, group_id=_FAKE_GROUP + 10),
            ],
            _TIMED_OUT,
            id="unrelated-name-cut-mid-character",
        ),
        pytest.param(
            [
                _ZOMBIE_LEADER,
                FakeProcess(_FAKE_MEMBER, state="S"),
                FakeProcess(_FAKE_MEMBER + 1, state="S", group_id=_FAKE_GROUP + 10, readable=False),
            ],
            _TIMED_OUT,
            id="foreign-stat-unreadable",
            marks=pytest.mark.skipif(
                _RUNS_AS_ROOT, reason="root reads a file whatever its permissions"
            ),
        ),
        pytest.param(
            [_ZOMBIE_LEADER, FakeProcess(_FAKE_MEMBER, state="Z")],
            _NO_SLEEP,
            id="every-member-a-zombie",
        ),
        pytest.param(
            [_ZOMBIE_LEADER, FakeProcess(_FAKE_MEMBER, state="S", group_id=_FAKE_GROUP + 10)],
            _NO_SLEEP,
            id="only-another-group-running",
        ),
    ],
)
def test_wait_for_process_group_exit_when_linux_zombie_leader_does_wait_only_for_live_members(
    linux_proc_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
    listed: list[FakeProcess],
    slept: float,
) -> None:
    for process in listed:
        process.write(linux_proc_root)
    monkeypatch.setattr(process_group, "os", ProbedLeader(exited=True))

    with within_hang_guard(_HANG_GUARD_S):
        wait_for_process_group_exit([_FAKE_GROUP], _WAIT_S)

    assert wait_clock.now == slept


async def _wait_blocking(group_id: int) -> None:
    wait_for_process_group_exit([group_id], _WAIT_S)


async def _wait_async(group_id: int) -> None:
    await wait_for_process_group_exit_async(group_id, _WAIT_S)


# The blocking and the async group wait, each given the fake-clock grace.
_WAITS = [
    pytest.param(_wait_blocking, id="blocking"),
    pytest.param(_wait_async, id="async"),
]

# How many polls the wait sleeps through before the last live member exits.
_SLEEPS_BEFORE_EXIT = 3


@needs_posix_process_groups
@pytest.mark.parametrize("wait", _WAITS)
async def test_wait_for_process_group_exit_blocking_or_async_when_last_member_exits_mid_wait_does_return_on_the_next_poll(
    linux_proc_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
    wait: Callable[[int], Awaitable[None]],
) -> None:
    _ZOMBIE_LEADER.write(linux_proc_root)
    FakeProcess(_FAKE_MEMBER, state="S").write(linux_proc_root)
    exited_member = FakeProcess(_FAKE_MEMBER, state="Z")

    def exit_member_during_last_sleep() -> None:
        if len(wait_clock.sleeps) == _SLEEPS_BEFORE_EXIT:
            exited_member.write(linux_proc_root)

    wait_clock.on_sleep = exit_member_during_last_sleep
    monkeypatch.setattr(process_group, "os", ProbedLeader(exited=True))

    with within_hang_guard(_HANG_GUARD_S):
        await wait(_FAKE_GROUP)

    assert len(wait_clock.sleeps) == _SLEEPS_BEFORE_EXIT


def _without_proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(process_group, "PROC_ROOT", tmp_path / "missing")


def _malformed_proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(process_group, "PROC_ROOT", tmp_path)
    _ZOMBIE_LEADER.write(tmp_path)
    # A well-formed running member beside the malformed one: skipping the
    # malformed line would find it and wait, so only a fallback to the leader
    # alone returns at once when the leader has exited.
    FakeProcess(_FAKE_MEMBER, state="S").write(tmp_path)
    malformed = tmp_path / str(_FAKE_MEMBER + 1)
    malformed.mkdir()
    (malformed / "stat").write_text(f"{_FAKE_MEMBER + 1} (bench) S\n")


def _platform_without_listing(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "freebsd14")


def _failing_sysctl(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        process_group, "c_library", lambda: StubCLibrary(failure_errno=errno.EINVAL)
    )


# Each way the member listing can be unavailable, with the leader exited: the
# wait falls back to the leader alone and returns at once. A running leader
# never reaches the listing, so one case covers it; it runs the async wait, the
# blocking timeout being pinned by the running-leader test above.
_WITHOUT_LISTING = [
    pytest.param(_wait_blocking, _without_proc, True, _NO_SLEEP, id="proc-unreadable"),
    pytest.param(_wait_blocking, _malformed_proc, True, _NO_SLEEP, id="stat-line-malformed"),
    pytest.param(_wait_blocking, _failing_sysctl, True, _NO_SLEEP, id="sysctl-failing"),
    pytest.param(
        _wait_blocking, _platform_without_listing, True, _NO_SLEEP, id="platform-without-listing"
    ),
    pytest.param(_wait_async, _without_proc, False, _TIMED_OUT, id="async-leader-running"),
]


@needs_posix_process_groups
@pytest.mark.parametrize(("wait", "hide_members", "exited", "slept"), _WITHOUT_LISTING)
async def test_wait_for_process_group_exit_blocking_or_async_when_listing_unavailable_does_wait_on_the_leader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
    wait: Callable[[int], Awaitable[None]],
    hide_members: Callable[[Path, pytest.MonkeyPatch], None],
    *,
    exited: bool,
    slept: float,
) -> None:
    hide_members(tmp_path, monkeypatch)
    monkeypatch.setattr(process_group, "os", ProbedLeader(exited=exited))

    with within_hang_guard(_HANG_GUARD_S):
        await wait(_FAKE_GROUP)

    assert wait_clock.now == slept


# A few bytes past the last whole record, as a listing cut mid-record reports them.
_PARTIAL_RECORD = bytes(16)


@needs_posix_process_groups
@pytest.mark.parametrize(
    ("listing", "slept"),
    [
        pytest.param(_PARTIAL_RECORD, _NO_SLEEP, id="shorter-than-a-record"),
        pytest.param(
            RUNNING_RECORD + _PARTIAL_RECORD,
            _TIMED_OUT,
            id="running-record-then-partial",
        ),
        pytest.param(ZOMBIE_RECORD, _NO_SLEEP, id="whole-zombie-record"),
        pytest.param(EXITING_RECORD, _NO_SLEEP, id="whole-exiting-record"),
    ],
)
def test_wait_for_process_group_exit_when_darwin_leader_exited_does_wait_only_for_whole_running_records(
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
    listing: bytes,
    slept: float,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        process_group, "c_library", lambda: StubCLibrary(failure_errno=None, listing=listing)
    )
    monkeypatch.setattr(process_group, "os", ProbedLeader(exited=True))

    with within_hang_guard(_HANG_GUARD_S):
        wait_for_process_group_exit([_FAKE_GROUP], _WAIT_S)

    assert wait_clock.now == slept


# ---------------------------------------------------------------------------
# kill_process_group
# ---------------------------------------------------------------------------


@needs_posix_process_groups
@pytest.mark.usefixtures("wait_clock")
def test_kill_process_group_when_live_member_refuses_does_warn(
    sleeping_group_leader: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refuse_killpg(monkeypatch)

    with pytest.warns(RuntimeWarning, match=rf"\b{sleeping_group_leader.pid}\b"):
        kill_process_group(sleeping_group_leader.pid)


@needs_posix_process_groups
async def test_kill_process_group_when_only_a_zombie_member_is_left_does_not_warn(
    orphaned_zombie_group: int,
    recwarn: pytest.WarningsRecorder,
) -> None:
    kill_process_group(orphaned_zombie_group)

    assert killpg_warnings(recwarn, orphaned_zombie_group) == []


@needs_posix_process_groups
@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS lists a refusing group's members")
def test_kill_process_group_when_refusing_group_is_gone_by_the_listing_does_not_warn(
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
) -> None:
    # The refusal stands in for a group whose last zombie is reaped between the
    # signal and the listing: by then the kernel no longer knows the group.
    gone = dead_pid()
    refuse_killpg(monkeypatch, _refuses_all_but_probe)

    kill_process_group(gone)

    assert killpg_warnings(recwarn, gone) == []


@pytest.fixture
def darwin_group(monkeypatch: pytest.MonkeyPatch) -> FakeGroup:
    """A running group that accepts every signal, installed under a faked macOS."""
    group = FakeGroup()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(process_group, "os", group)
    monkeypatch.setattr(process_group, "c_library", lambda: group.library)
    return group


# A member that no SIGKILL ends within the settle bound.
_NEVER_GOES = sys.maxsize


@needs_posix_process_groups
def test_kill_process_group_when_member_survives_the_kill_does_kill_again_until_none_runs(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
) -> None:
    darwin_group.kills_survived = 1

    with within_hang_guard(_HANG_GUARD_S):
        kill_process_group(_FAKE_GROUP)

    assert darwin_group.delivered == [signal.SIGKILL, signal.SIGKILL]
    assert wait_clock.sleeps == [process_group.EXIT_POLL_S]


@needs_posix_process_groups
def test_kill_process_group_when_member_never_goes_does_stop_at_the_settle_bound(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
) -> None:
    darwin_group.kills_survived = _NEVER_GOES

    with within_hang_guard(_HANG_GUARD_S):
        kill_process_group(_FAKE_GROUP)

    assert wait_clock.now == pytest.approx(process_group.KILL_SETTLE_S, abs=_ONE_POLL_S)


# ---------------------------------------------------------------------------
# kill_process_group and terminate_process_group, refused by the kernel
# ---------------------------------------------------------------------------

# Every warning is an error under this suite's pytest configuration, so a test
# that expects silence fails on a stray one without asserting it.

# Each entry point with the name of the signal it sends: Windows, which skips
# these tests but still imports this module, has no ``signal.SIGKILL``.
_KILL_AND_TERMINATE = pytest.mark.parametrize(
    ("send", "signal_name"),
    [
        pytest.param(kill_process_group, "SIGKILL", id="kill"),
        pytest.param(terminate_process_group, "SIGTERM", id="terminate"),
    ],
)

# How many polls a refusing group is slept through before it changes state.
_REFUSED_POLLS = 3


def _after_refused_polls(clock: WaitClock, change: Callable[[], None]) -> None:
    def change_during_last_sleep() -> None:
        if len(clock.sleeps) == _REFUSED_POLLS:
            change()

    clock.on_sleep = change_during_last_sleep


@needs_posix_process_groups
@_KILL_AND_TERMINATE
def test_kill_or_terminate_process_group_when_unlisted_refusing_group_goes_away_does_stay_silent(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
    send: Callable[[int], object],
    signal_name: str,
) -> None:
    darwin_group.library.listing = b""
    darwin_group.refuse()
    _after_refused_polls(wait_clock, darwin_group.vanish)

    with within_hang_guard(_HANG_GUARD_S):
        send(_FAKE_GROUP)

    assert darwin_group.attempts == [signal.Signals[signal_name]] * (_REFUSED_POLLS + 1)
    assert wait_clock.sleeps == [process_group.EXIT_POLL_S] * _REFUSED_POLLS


@needs_posix_process_groups
@_KILL_AND_TERMINATE
def test_kill_or_terminate_process_group_when_running_member_accepts_later_does_deliver_silently(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
    send: Callable[[int], object],
    signal_name: str,
) -> None:
    darwin_group.refuse()
    _after_refused_polls(wait_clock, darwin_group.accept)

    with within_hang_guard(_HANG_GUARD_S):
        send(_FAKE_GROUP)

    assert darwin_group.delivered == [signal.Signals[signal_name]]
    assert wait_clock.sleeps == [process_group.EXIT_POLL_S] * _REFUSED_POLLS


@needs_posix_process_groups
def test_kill_process_group_when_member_survives_a_kill_refused_at_first_does_kill_again(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
) -> None:
    darwin_group.kills_survived = 1
    darwin_group.refuse()
    _after_refused_polls(wait_clock, darwin_group.accept)

    with within_hang_guard(_HANG_GUARD_S):
        kill_process_group(_FAKE_GROUP)

    assert darwin_group.delivered == [signal.SIGKILL, signal.SIGKILL]


@needs_posix_process_groups
@pytest.mark.parametrize(
    "settled_listing",
    [
        pytest.param(ZOMBIE_RECORD, id="zombie"),
        pytest.param(EXITING_RECORD, id="exiting"),
    ],
)
def test_kill_process_group_when_refusing_member_ends_later_does_stop_silently(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
    settled_listing: bytes,
) -> None:
    def end_member() -> None:
        darwin_group.library.listing = settled_listing

    darwin_group.refuse()
    _after_refused_polls(wait_clock, end_member)

    with within_hang_guard(_HANG_GUARD_S):
        kill_process_group(_FAKE_GROUP)

    assert darwin_group.attempts == [signal.SIGKILL] * (_REFUSED_POLLS + 1)
    assert wait_clock.sleeps == [process_group.EXIT_POLL_S] * _REFUSED_POLLS


@needs_posix_process_groups
def test_kill_process_group_when_refusing_member_ends_by_the_last_attempt_does_stop_silently(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
) -> None:
    def end_member_at_the_bound() -> None:
        if wait_clock.now >= process_group.KILL_SETTLE_S:
            darwin_group.library.listing = ZOMBIE_RECORD

    darwin_group.refuse()
    wait_clock.on_sleep = end_member_at_the_bound

    with within_hang_guard(_HANG_GUARD_S):
        kill_process_group(_FAKE_GROUP)

    assert wait_clock.now >= process_group.KILL_SETTLE_S


@needs_posix_process_groups
@_KILL_AND_TERMINATE
@pytest.mark.parametrize(
    ("library", "probe_errno"),
    [
        pytest.param(StubCLibrary(errno.EINVAL), errno.EPERM, id="listing-fails"),
        pytest.param(StubCLibrary(None), errno.EPERM, id="listing-empty-but-probe-refused"),
        pytest.param(StubCLibrary(None), None, id="listing-empty-but-probe-accepted"),
        pytest.param(StubCLibrary(None, RUNNING_RECORD), errno.EPERM, id="member-keeps-running"),
        pytest.param(
            StubCLibrary(None, ZOMBIE_RECORD + RUNNING_RECORD),
            errno.EPERM,
            id="member-keeps-running-beside-a-zombie",
        ),
    ],
)
def test_kill_or_terminate_process_group_when_refusing_group_never_settles_does_warn_once_at_the_bound(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
    send: Callable[[int], object],
    *,
    signal_name: str,
    library: StubCLibrary,
    probe_errno: int | None,
) -> None:
    darwin_group.library = library
    darwin_group.refuse()
    darwin_group.probe_errno = probe_errno
    warned_by_each_sleep: list[int] = []
    wait_clock.on_sleep = lambda: warned_by_each_sleep.append(len(caught))

    with (
        pytest.warns(RuntimeWarning, match=rf"\b{_FAKE_GROUP}\b") as caught,
        within_hang_guard(_HANG_GUARD_S),
    ):
        send(_FAKE_GROUP)

    bound = process_group.KILL_SETTLE_S
    assert len(caught) == 1
    assert not any(warned_by_each_sleep), "the warning came before the bound had passed"
    assert bound <= wait_clock.now <= bound + _ONE_POLL_S
    assert set(wait_clock.sleeps) == {process_group.EXIT_POLL_S}
    assert darwin_group.attempts == [signal.Signals[signal_name]] * (len(wait_clock.sleeps) + 1)


@needs_posix_process_groups
def test_kill_process_group_when_a_repeated_kill_is_refused_does_count_the_bound_from_that_refusal(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
) -> None:
    darwin_group.kills_survived = _NEVER_GOES
    _after_refused_polls(wait_clock, darwin_group.refuse)
    first_refusal = _REFUSED_POLLS * process_group.EXIT_POLL_S

    with (
        pytest.warns(RuntimeWarning, match=rf"\b{_FAKE_GROUP}\b") as caught,
        within_hang_guard(_HANG_GUARD_S),
    ):
        kill_process_group(_FAKE_GROUP)

    assert len(caught) == 1
    assert wait_clock.now == pytest.approx(
        first_refusal + process_group.KILL_SETTLE_S, abs=_ONE_POLL_S
    )


@needs_posix_process_groups
@pytest.mark.parametrize(
    ("listing", "probe_errno"),
    [
        pytest.param(ZOMBIE_RECORD, errno.EPERM, id="only-zombies"),
        pytest.param(EXITING_RECORD, errno.EPERM, id="only-exiting-members"),
        pytest.param(b"", errno.ESRCH, id="listing-empty-and-group-gone"),
    ],
)
def test_kill_process_group_when_refusing_group_already_settled_does_return_at_once_silently(
    darwin_group: FakeGroup,
    wait_clock: WaitClock,
    listing: bytes,
    probe_errno: int,
) -> None:
    darwin_group.library.listing = listing
    darwin_group.refuse()
    darwin_group.probe_errno = probe_errno

    kill_process_group(_FAKE_GROUP)

    assert darwin_group.attempts == [signal.SIGKILL]
    assert wait_clock.sleeps == []


@needs_posix_process_groups
@pytest.mark.usefixtures("linux_proc_root")
@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_terminate_process_group_when_refusal_deferred_does_report_it_at_once_silently(
    darwin_group: FakeGroup,
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
    platform: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    darwin_group.refuse()

    deferred = terminate_process_group(_FAKE_GROUP, defer_refusal=True)

    assert deferred is True
    assert darwin_group.attempts == [signal.SIGTERM]
    assert wait_clock.sleeps == []


@needs_posix_process_groups
@_KILL_AND_TERMINATE
def test_kill_or_terminate_process_group_when_linux_refuses_does_warn_at_the_first_refusal(
    linux_proc_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_clock: WaitClock,
    send: Callable[[int], object],
    signal_name: str,
) -> None:
    _ZOMBIE_LEADER.write(linux_proc_root)
    FakeProcess(_FAKE_MEMBER, state="S").write(linux_proc_root)
    group = FakeGroup()
    group.refuse()
    monkeypatch.setattr(process_group, "os", group)

    with pytest.warns(RuntimeWarning, match=rf"\b{_FAKE_GROUP}\b") as caught:
        send(_FAKE_GROUP)

    assert len(caught) == 1
    assert group.attempts == [signal.Signals[signal_name]]
    assert wait_clock.sleeps == []


# ---------------------------------------------------------------------------
# kill_process_group — the win32 taskkill fallback
# ---------------------------------------------------------------------------

#: A pid that no job handle is registered for, so the win32 path falls back to taskkill.
_PLAIN_PID = 424242


def _taskkill_raises(error: Exception) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise error

    return fake_run


@pytest.mark.parametrize(
    ("error", "warned"),
    [
        pytest.param(
            subprocess.CalledProcessError(128, ["taskkill"]),
            [],
            id="tree-already-gone-stays-silent",
        ),
        pytest.param(
            subprocess.CalledProcessError(5, ["taskkill"]), [True], id="other-failure-warns"
        ),
        pytest.param(PermissionError(13, "Permission denied"), [True], id="launch-failure-warns"),
    ],
)
def test_kill_process_group_when_win32_tree_has_no_job_does_fall_back_to_taskkill_warning_unless_the_tree_is_gone(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    warned: list[bool],
) -> None:
    calls = record_subprocess_runs(monkeypatch, _taskkill_raises(error))
    monkeypatch.setattr(sys, "platform", "win32")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kill_process_group(_PLAIN_PID)

    assert [argv[-1] for argv in calls] == [str(_PLAIN_PID)]
    messages = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert [str(_PLAIN_PID) in message and str(error) in message for message in messages] == warned


# ---------------------------------------------------------------------------
# win32 Job Objects, reached from any host through a faked platform
# ---------------------------------------------------------------------------

# A stand-in pid for the job tests, which never touch a real process.
_CHILD_PID = 4321

# Grace given to a faked job, apart from the real one so a wait that reaches it
# shows the grace is read at call time, and small so the fake clock reaches it
# in a few polls.
_FAKE_JOB_GRACE_S = 0.05


@pytest.mark.parametrize(
    ("refused_step", "closed"),
    [
        pytest.param("assignment", [PROCESS_HANDLE, JOB_HANDLE], id="assignment-refused"),
        # No job was ever created, so there is no handle to close.
        pytest.param("creation", [], id="creation-refused"),
    ],
)
def test_attach_process_group_when_job_refused_does_warn_once_without_leaking_its_handles(
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
    refused_step: str,
    closed: list[int],
) -> None:
    jobs = FakeJobs(
        creation_granted=refused_step != "creation",
        assignment_granted=refused_step != "assignment",
    )
    module = win32_process_group(monkeypatch, jobs)

    module.attach_process_group(_CHILD_PID)

    runtime_warnings = [str(w.message) for w in recwarn if w.category is RuntimeWarning]
    assert len(runtime_warnings) == 1, "a refused job has to warn exactly once"
    assert str(_CHILD_PID) in runtime_warnings[0], "the one warning does not name the child"
    assert FAKE_WIN_ERROR in runtime_warnings[0], "the one warning does not carry the OS reason"
    assert sorted(jobs.closed) == sorted(closed), "a refused job left a handle open"


@pytest.mark.parametrize(
    "refused_step",
    [
        pytest.param("assignment", id="assignment-refused"),
        pytest.param("creation", id="creation-refused"),
    ],
)
@pytest.mark.usefixtures("recwarn")
def test_kill_process_group_when_job_refused_does_fall_back_to_taskkill(
    monkeypatch: pytest.MonkeyPatch, refused_step: str
) -> None:
    jobs = FakeJobs(
        creation_granted=refused_step != "creation",
        assignment_granted=refused_step != "assignment",
    )
    module = win32_process_group(monkeypatch, jobs)
    argv_calls = record_subprocess_runs(monkeypatch)
    module.attach_process_group(_CHILD_PID)

    module.kill_process_group(_CHILD_PID)

    assert [argv[-1] for argv in argv_calls] == [str(_CHILD_PID)], (
        "a child that never reached a job was not torn down through taskkill"
    )


def test_kill_process_group_when_host_has_no_sigkill_does_terminate_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = FakeJobs()
    monkeypatch.delattr(signal, "SIGKILL", raising=False)
    module = win32_process_group(monkeypatch, jobs)
    module.attach_process_group(_CHILD_PID)

    module.kill_process_group(_CHILD_PID)

    assert jobs.terminated == [JOB_HANDLE], (
        "the kill never reached the job: a host without SIGKILL cannot be asked for one"
    )


@pytest.mark.parametrize(
    ("entry", "closed"),
    [
        # A terminated job stays on record, so a later kill can still reach it.
        pytest.param("terminate_process_group", [PROCESS_HANDLE], id="terminate-keeps-the-job"),
        pytest.param(
            "release_process_group", [PROCESS_HANDLE, JOB_HANDLE], id="release-closes-the-job"
        ),
    ],
)
def test_terminate_or_release_process_group_when_job_still_emptying_does_wait_until_it_empties(
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    closed: list[int],
) -> None:
    jobs = FakeJobs(active_counts=[2, 1, 0])
    module = win32_process_group(monkeypatch, jobs)
    wait_clock = install_wait_clock(monkeypatch, module)
    module.attach_process_group(_CHILD_PID)

    with within_hang_guard(_HANG_GUARD_S):
        getattr(module, entry)(_CHILD_PID)

    assert jobs.terminated == [JOB_HANDLE]
    assert len(wait_clock.sleeps) == 2, (
        "the wait did not return on the first poll after the job emptied"
    )
    assert sorted(jobs.closed) == sorted(closed), "the settle path left the job handle open"


def test_terminate_process_group_when_job_never_empties_does_wait_until_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = FakeJobs(final_active=1)
    module = win32_process_group(monkeypatch, jobs)
    monkeypatch.setattr(module, "TERMINATE_GRACE_S", _FAKE_JOB_GRACE_S)
    wait_clock = install_wait_clock(monkeypatch, module)
    module.attach_process_group(_CHILD_PID)

    with within_hang_guard(_HANG_GUARD_S):
        module.terminate_process_group(_CHILD_PID)

    assert wait_clock.now == pytest.approx(_FAKE_JOB_GRACE_S, abs=_ONE_POLL_S)


def test_kill_process_group_when_job_already_released_does_fall_back_to_taskkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = FakeJobs()
    module = win32_process_group(monkeypatch, jobs)
    argv_calls = record_subprocess_runs(monkeypatch)
    module.attach_process_group(_CHILD_PID)
    module.release_process_group(_CHILD_PID)

    module.kill_process_group(_CHILD_PID)

    assert [argv[-1] for argv in argv_calls] == [str(_CHILD_PID)], (
        "the released job was still on record, so the kill reached a closed handle"
    )


@pytest.mark.parametrize(
    ("resume_granted", "resumed", "warned"),
    [
        pytest.param(True, [_CHILD_PID], [], id="suspended-child-is-resumed"),
        pytest.param(False, [], [True], id="refused-resume-warns"),
    ],
)
def test_resume_process_group_when_child_suspended_does_report_the_outcome_without_leaking_its_handle(
    monkeypatch: pytest.MonkeyPatch,
    *,
    resume_granted: bool,
    resumed: list[int],
    warned: list[bool],
) -> None:
    jobs = FakeJobs(resume_granted=resume_granted)
    module = win32_process_group(monkeypatch, jobs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = module.resume_process_group(_CHILD_PID)

    assert result is resume_granted
    assert jobs.resumed == resumed
    messages = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert [str(_CHILD_PID) in message and "0xC0000022" in message for message in messages] == (
        warned
    )
    assert jobs.closed == [PROCESS_HANDLE], "the child's handle was leaked"
