"""Iterate command tests.

They cover execution, the progress frame, a failing progress subscriber, and the
stop condition met under a live budget: the document ``--format json`` prints
carries a ``budget`` key, and the refusal on stderr ends with a time-left line.
"""

import errno
import itertools
import json
import os
import shlex
import signal
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from syrupy.assertion import SnapshotAssertion

from gymrat.agent_env import COMMAND_ORIGIN_ENV
from gymrat.cli.app import app
from gymrat.cli.console import stderr_console
from gymrat.cli.iterate.progress import IterateRenderer
from gymrat.progress_events import ProgressEvent
from gymrat.session.paths import lockfile_path, progress_path
from gymrat.session.progress_file import (
    ProgressSnapshot,
    SidecarWriter,
    read_progress,
    write_progress,
)
from gymrat.session.records import CommandRecord
from tests._ansi import (
    strip_ansi,
    stripped_lines,
    warning_lines,
)
from tests._clock import install_monotonic_clock
from tests._lock import hold_lock
from tests._platform import needs_posix_signals
from tests._process_helpers import wait_for_pid_file_blocking
from tests._rich import Clock, frame_text, sealed_console
from tests.cli._command_stubs import (
    force_render_mode,
)
from tests.cli._progress_helpers import record_mounted_lives
from tests.cli._runner import (
    runner,
)
from tests.cli._session import (
    open_capped_session_under_budget,
    write_bench_config,
    write_capped_session,
)
from tests.cli._signalled_cli import (
    SETTLE_TIMEOUT_S,
    pid_recording_script,
    spawned_gymrat,
    stop_by_signal,
)
from tests.loop._settle import start_with
from tests.loop.iterate._fixtures import (
    FakeBench,
    install_improved_bench,
    write_iterate_session,
)
from tests.loop.iterate._hooks import HookScripts
from tests.session._budget import install_budget, install_budget_with_ten_minutes_left
from tests.session.records._fixtures import (
    last_command_record,
    records_of_type,
)

# ---------------------------------------------------------------------------
# the iterate command
# ---------------------------------------------------------------------------


_SNAPSHOT = ProgressSnapshot(passes_completed=3, passes_total=10, last_pass_duration_ms=1234.5)


def test_iterate_command_when_run_does_trace_the_measured_iteration_seq(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_iterate_session(repo)
    install_improved_bench(monkeypatch, repo)

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench", "--samples", "10"])

    assert result.exit_code == 0
    assert last_command_record(repo).seq == 1


def test_iterate_command_when_run_ends_does_remove_the_progress_sidecar(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_iterate_session(repo)
    bench = install_improved_bench(monkeypatch, repo)
    bench.before_each = lambda: write_progress(repo, _SNAPSHOT)

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    assert result.exit_code == 0
    assert not Path(progress_path(repo)).exists()


@pytest.fixture
def rival_iterate(repo: str) -> Iterator[None]:
    """Another ``iterate`` holding the repository lock until teardown."""
    lock = hold_lock(lockfile_path(repo), "iterate")
    yield
    lock.release()


def test_iterate_command_when_killed_run_left_a_progress_file_does_remove_it_before_measuring(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    # The failing writer adds no progress file of its own, so one seen mid-bench is the leftover.
    bench = _wire_failing_subscriber(repo, monkeypatch, OSError("disk full"))
    write_progress(repo, _SNAPSHOT)
    seen: list[ProgressSnapshot | None] = []
    bench.before_each = lambda: seen.append(read_progress(repo))

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    assert result.exit_code == 0
    assert seen[0] is None


@pytest.mark.usefixtures("rival_iterate")
def test_iterate_command_when_rival_holds_the_lock_does_leave_its_progress_file_alone(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_iterate_session(repo)
    bench = install_improved_bench(monkeypatch, repo)
    write_progress(repo, _SNAPSHOT)

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    assert (result.exit_code, bench.commands) == (2, [])
    assert read_progress(repo) == _SNAPSHOT


def test_iterate_command_when_supervised_run_live_does_refuse_as_supervised_use_tool(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_iterate_session(repo)
    install_budget(repo, monkeypatch)

    result = runner.invoke(app, ["iterate"])

    assert result.exit_code == 2
    commands = records_of_type(repo, CommandRecord)
    assert [(cmd.reason, cmd.seq) for cmd in commands] == [("supervised-use-tool", None)]


# ---------------------------------------------------------------------------
# the iterate command — progress renderer wiring
# ---------------------------------------------------------------------------


#: Rows of the terminal the live-mode tests render the dashboard into.
_LIVE_SCREEN_HEIGHT = 40


def _install_live_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force live mode onto a sealed console the command renders into."""
    console = sealed_console(height=_LIVE_SCREEN_HEIGHT, get_time=Clock(0.0))
    force_render_mode(monkeypatch, "loop", "live")
    monkeypatch.setattr(
        "gymrat.cli.commands.loop.stderr_console",
        create_autospec(stderr_console, return_value=console),
    )


def _capture_renderers(monkeypatch: pytest.MonkeyPatch) -> list[IterateRenderer]:
    """Keep the real ``IterateRenderer``, collecting each one the command builds."""
    built: list[IterateRenderer] = []

    class _CapturedRenderer(IterateRenderer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr("gymrat.cli.commands.loop.IterateRenderer", _CapturedRenderer)
    return built


def _frames_during_passes(
    monkeypatch: pytest.MonkeyPatch, repo: str, *, elapsed_ms: float
) -> list[str]:
    """Collect the live frame during each bench command, each taking ``elapsed_ms``."""
    clock = install_monotonic_clock(monkeypatch)
    renderers = _capture_renderers(monkeypatch)
    frames: list[str] = []

    def capture_frame() -> None:
        clock.tick(elapsed_ms)
        frames.append(frame_text(renderers[-1].frame(), width=120))

    install_improved_bench(monkeypatch, repo).before_each = capture_frame
    return frames


def test_iterate_command_when_run_does_show_the_session_facts_in_the_frame(
    repo: str, monkeypatch: pytest.MonkeyPatch, snapshot: SnapshotAssertion
):
    write_iterate_session(repo)
    metrics = {"total_ms": {"gating": True}, "alloc_bytes": {"gating": True}}
    write_bench_config(repo, metrics=metrics, primary="total_ms")
    _install_live_console(monkeypatch)
    frames = _frames_during_passes(monkeypatch, repo, elapsed_ms=0.0)

    result = runner.invoke(app, ["iterate"])

    assert result.exit_code == 0
    assert frames[0] == snapshot


def test_iterate_command_when_run_does_time_the_frame_in_seconds(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_iterate_session(repo)
    _install_live_console(monkeypatch)
    frames = _frames_during_passes(monkeypatch, repo, elapsed_ms=2_000.0)

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    assert result.exit_code == 0
    assert frames[0].splitlines()[0].endswith(" · 2s elapsed")


def _raise_bench_exploded() -> None:
    """Fail a bench command in a way sampling does not handle."""
    msg = "bench exploded"
    raise RuntimeError(msg)


def test_iterate_command_when_error_does_stop_the_live_display(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_iterate_session(repo)
    _install_live_console(monkeypatch)
    mounted = record_mounted_lives(monkeypatch)
    install_improved_bench(monkeypatch, repo).before_each = _raise_bench_exploded

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    (live,) = mounted
    assert (result.exit_code, live.is_started) == (2, False)


@needs_posix_signals
def test_iterate_command_when_terminated_mid_pass_does_remove_the_progress_sidecar(
    repo: str, tmp_path: Path, reap_groups: list[int]
):
    script = tmp_path / "bench.sh"
    script.write_text(
        pid_recording_script(tmp_path / "bench.pid", "exec sleep 120\n"), encoding="utf-8"
    )
    start_with(repo)
    write_bench_config(repo, bench=f"sh {shlex.quote(str(script))}")

    with spawned_gymrat(["iterate"], repo) as proc:
        # The pass-start event writes the sidecar before the bench runs.
        reap_groups.append(wait_for_pid_file_blocking(tmp_path / "bench.pid", SETTLE_TIMEOUT_S))

        stop_by_signal(proc, signal.SIGTERM)

    assert not Path(progress_path(repo)).exists()


# ---------------------------------------------------------------------------
# the iterate command — a failing progress subscriber
# ---------------------------------------------------------------------------


class _FailingSidecar:
    """A stand-in progress sidecar writer raising the next of ``failures`` per event, cycling."""

    def __init__(self, failures: Sequence[OSError]) -> None:
        self._failures = itertools.cycle(failures)

    def __call__(self, _event: ProgressEvent) -> None:
        raise next(self._failures)


def _wire_failing_subscriber(
    repo: str, monkeypatch: pytest.MonkeyPatch, *failures: OSError
) -> FakeBench:
    """Wire ``iterate`` with a sidecar raising ``failures`` for each event, in order.

    Args:
        repo: The repository the session is opened in.
        monkeypatch: The fixture the bench and the sidecar writer are replaced through.
        *failures: The errors raised, one per event, starting over after the last.

    Returns:
        The fake bench the run measures with.
    """
    write_iterate_session(repo)
    bench = install_improved_bench(monkeypatch, repo)
    monkeypatch.setattr(
        "gymrat.cli.commands.loop.SidecarWriter",
        create_autospec(SidecarWriter, return_value=_FailingSidecar(failures)),
    )
    return bench


def test_iterate_command_when_debug_and_subscriber_raises_does_follow_the_warning_with_traceback(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    _wire_failing_subscriber(repo, monkeypatch, OSError("disk full"))

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench", "--debug"])

    lines = strip_ansi(result.stderr).splitlines()
    warning_at = lines.index("warning: disk full")
    assert lines[warning_at + 1] == "Traceback (most recent call last):"


def test_iterate_command_when_subscriber_raises_does_warn_once_per_distinct_failure(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    messages = ("disk full", "permission denied")
    _wire_failing_subscriber(repo, monkeypatch, *map(OSError, messages))

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    # The fake run cannot fingerprint the worktree and warns about that too.
    raised = [line for line in warning_lines(result.stderr) if any(m in line for m in messages)]
    assert raised == ["warning: disk full", "warning: permission denied"]


def test_iterate_command_when_progress_write_fails_alike_on_fresh_temp_files_does_warn_once(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    reason = os.strerror(errno.EACCES)
    denials = [PermissionError(errno.EACCES, reason, f"{repo}/.progress.{n}.tmp") for n in range(3)]
    _wire_failing_subscriber(repo, monkeypatch, *denials)

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    assert len([line for line in warning_lines(result.stderr) if reason in line]) == 1


def test_iterate_command_when_subscriber_raises_does_finish_the_run_without_a_traceback(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    _wire_failing_subscriber(repo, monkeypatch, OSError("disk full"))

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench"])

    assert result.exit_code == 0
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# iterate --format json
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("improved_bench")
def test_iterate_command_when_format_json_and_stop_condition_does_emit_stop_document_with_budget(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    write_capped_session(repo)
    install_budget_with_ten_minutes_left(repo, monkeypatch)
    monkeypatch.setenv(COMMAND_ORIGIN_ENV, "tool")

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench", "--format", "json"])

    assert result.exit_code == 1
    assert "budget" in json.loads(result.stdout)


@pytest.mark.usefixtures("improved_bench")
def test_iterate_command_when_format_json_with_hooks_does_list_each_stage_in_run_order(repo: str):
    write_iterate_session(repo)
    scripts = HookScripts(repo)
    before = scripts.failing_content_of("before", "", "no warm copy\n")
    write_bench_config(repo, hooks={"before": before, "after": scripts.printing("bye")})

    result = runner.invoke(app, ["iterate", "--format", "json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["hooks"] == [
        {"stage": "before", "exit_code": 3, "timed_out": False},
        {"stage": "after", "exit_code": 0, "timed_out": False},
    ]


@pytest.mark.usefixtures("improved_bench")
def test_iterate_command_when_format_json_without_hooks_does_list_none(repo: str):
    write_iterate_session(repo)

    result = runner.invoke(app, ["iterate", "--bench", "npm run bench", "--format", "json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["hooks"] == []


# ---------------------------------------------------------------------------
# the iterate command — run from the tool under a live budget
# ---------------------------------------------------------------------------


@pytest.fixture
def improved_bench(repo: str, monkeypatch: pytest.MonkeyPatch) -> FakeBench:
    """A fake bench whose experiment worktree reports an improvement."""
    return install_improved_bench(monkeypatch, repo)


@pytest.mark.usefixtures("improved_bench")
def test_iterate_command_when_tool_hosted_and_stop_condition_met_does_refuse_with_the_budget_trailer(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    open_capped_session_under_budget(repo, monkeypatch)
    monkeypatch.setenv(COMMAND_ORIGIN_ENV, "tool")

    result = runner.invoke(app, ["iterate"])

    cmd = last_command_record(repo)
    assert (result.exit_code, cmd.reason, cmd.seq) == (1, "stop-condition", 1)
    assert "left of 30m" in " ".join(stripped_lines(result.stderr, keep_blank=False))
