"""Run-end tests for the ``gymrat supervise`` command: the exit sequence and exit codes.

Every return of ``supervise()`` hands the session to the exit sequence before the
reporter stops and the closing summary prints; the command's exit code then folds
the driver outcome, the exit sequence's error, and how the run ended. The runs
are real apart from the Claude driver :mod:`tests.cli.commands.supervise._seams`
replaces and, per test:

- the render mode, forced because the runner's streams are never a terminal;
- in the run-span mirror test, the command's OTLP span exporter, replaced by
  :func:`tests.telemetry._fixtures.memory_tracing` with an in-memory one under a
  placeholder ``OTEL_EXPORTER_OTLP_ENDPOINT``: the command traces only when an
  endpoint is set, and the run span's events are an outcome no other output
  shows, which a real exporter would send where the test cannot read them.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from gymrat.cli.supervise.reducer import loop_plain_text
from gymrat.errors import GymratError
from gymrat.session.paths import lockfile_path
from gymrat.session.records import CommandRecord
from gymrat.session.store import ReadSessionResult, fold_session, read_session_records
from gymrat.supervisor.events import FollowUpEvent
from gymrat.telemetry.run_spans import EVENT_FOLLOW_UP, FOLLOW_UP_REASON, RUN_SPAN
from tests.cli._command_stubs import force_render_mode
from tests.cli.commands.supervise._seams import (
    finishing_script,
    install_driver,
    logged_events,
    ready_session,
    run,
    stop_step,
)
from tests.loop._settle import commit_iteration
from tests.session.records._fixtures import (
    append_records,
    committed_keep,
    discard_record,
    iteration_record,
    session_header_of,
)
from tests.supervisor._fixtures import ActionStep, TurnEndStep
from tests.telemetry._fixtures import memory_tracing


def _keep_one_iteration(repo: str) -> None:
    """Commit one experiment edit and log the keep that settled it."""
    commit = commit_iteration(repo, 1, "faster")
    append_records(repo, committed_keep(1, commit=commit))


def _session_result(repo: str) -> ReadSessionResult:
    """The session as its log reads now."""
    return ReadSessionResult(state=fold_session(read_session_records(repo)), has_baseline=True)


def _exit_stage_records(repo: str) -> list[CommandRecord]:
    """The command records the exit sequence's locked settle step wrote."""
    return [
        record
        for record in read_session_records(repo)
        if isinstance(record, CommandRecord) and record.args.get("stage") == "exit"
    ]


def _follow_up_reasons(events: list[object]) -> list[str | None]:
    """The reason of every follow-up among ``events``, in order."""
    return [event.reason for event in events if isinstance(event, FollowUpEvent)]


def _summary_row(stdout: str, label: str) -> str:
    """The text the printed summary shows after the label *label*."""
    (row,) = [line.split(maxsplit=1) for line in stdout.splitlines() if line.split()[:1] == [label]]
    return row[1]


# ---------------------------------------------------------------------------
# --no-finalize
# ---------------------------------------------------------------------------


def test_supervise_when_no_finalize_given_does_leave_a_settled_session_open(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    _keep_one_iteration(repo)
    install_driver(monkeypatch, finishing_script(repo))

    result = run("--no-finalize")

    assert result.exit_code == 0
    assert _session_result(repo).state.finalized is None


# ---------------------------------------------------------------------------
# exit sequence wiring
# ---------------------------------------------------------------------------


def test_supervise_when_supervise_raises_does_fail_before_the_exit_sequence(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(monkeypatch, [], start_error=GymratError("config broken"))

    result = run()

    assert "config broken" in result.stderr
    assert _exit_stage_records(repo) == []


def test_supervise_when_exit_sequence_logs_an_event_does_append_it_to_the_run_log(
    repo: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ready_session(repo)
    install_driver(monkeypatch, finishing_script(repo))
    log_path = tmp_path / "supervisor.jsonl"

    result = run("--log", str(log_path))

    assert _follow_up_reasons(logged_events(log_path))[-1] == _summary_row(result.stdout, "exit")


def test_supervise_when_exit_sequence_logs_an_event_untraced_does_show_it_through_the_reporter(
    repo: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ready_session(repo)
    install_driver(monkeypatch, finishing_script(repo))
    log_path = tmp_path / "supervisor.jsonl"

    result = run("--log", str(log_path))

    exit_reason = _follow_up_reasons(logged_events(log_path))[-1]
    assert exit_reason is not None
    assert exit_reason in result.stderr.splitlines()[-1]


def test_supervise_when_exit_sequence_logs_an_event_traced_does_mirror_it_onto_the_run_span(
    repo: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ready_session(repo)
    install_driver(monkeypatch, finishing_script(repo))
    log_path = tmp_path / "supervisor.jsonl"

    with memory_tracing(session_header_of(repo).session_id) as exporter:
        run("--log", str(log_path))

    (run_span,) = [span for span in exporter.get_finished_spans() if span.name == RUN_SPAN]
    mirrored = [
        event.attributes.get(FOLLOW_UP_REASON)
        for event in run_span.events
        if event.name == EVENT_FOLLOW_UP and event.attributes is not None
    ]
    assert mirrored == _follow_up_reasons(logged_events(log_path))


# ---------------------------------------------------------------------------
# closing summary after the exit sequence
# ---------------------------------------------------------------------------


def test_supervise_when_exit_sequence_finalizes_the_session_does_summarize_the_session_it_left(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    _keep_one_iteration(repo)
    install_driver(monkeypatch, finishing_script(repo))

    result = run()

    assert result.exit_code == 0
    assert _session_result(repo).state.finalized is not None
    assert _summary_row(result.stdout, "loop") == loop_plain_text(_session_result(repo), None)


# ---------------------------------------------------------------------------
# exit codes
# ---------------------------------------------------------------------------


def _swap_for_a_directory(path: Path) -> None:
    """Replace the file at ``path``, when there is one, with an empty directory of the same name."""
    path.unlink(missing_ok=True)
    path.mkdir()


@pytest.fixture
def lock_unblocked_at_teardown(repo: str) -> Iterator[None]:
    """Remove the directory a test put where the repository lock file goes, before its cleanup."""
    yield
    Path(lockfile_path(repo)).rmdir()


def _block_the_repository_lock(repo: str) -> ActionStep:
    """A step that puts a directory where the repository lock file goes, so no lock can be taken."""

    async def block() -> None:
        _swap_for_a_directory(Path(lockfile_path(repo)))

    return ActionStep(action=block)


def _failing_step(message: str) -> ActionStep:
    """A step whose action raises, which the driver turns into an error outcome carrying ``message``."""

    async def fail() -> None:
        raise RuntimeError(message)

    return ActionStep(action=fail)


@pytest.mark.usefixtures("lock_unblocked_at_teardown")
def test_supervise_when_exit_sequence_errors_does_exit_two_without_writing_the_error_to_stderr(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(
        monkeypatch,
        [stop_step(repo), _block_the_repository_lock(repo), TurnEndStep(cost_usd=0.01)],
    )

    force_render_mode(monkeypatch, "supervise", "live")

    result = run()

    assert lockfile_path(repo) in _summary_row(result.stdout, "exit")
    assert result.exit_code == 2
    assert result.stderr == ""


@pytest.mark.usefixtures("lock_unblocked_at_teardown")
def test_supervise_when_driver_and_exit_sequence_both_error_does_surface_the_driver_message_on_stderr(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(
        monkeypatch,
        [_block_the_repository_lock(repo), _failing_step("SDK connection lost")],
    )

    result = run()

    assert "SDK connection lost" in result.stderr


def test_supervise_when_outcome_error_without_message_does_exit_two_quietly(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(monkeypatch, [_failing_step("")])
    force_render_mode(monkeypatch, "supervise", "live")

    result = run()

    assert result.exit_code == 2
    assert result.stderr == ""


def test_supervise_when_wall_clock_cap_ends_the_run_does_exit_one(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(monkeypatch, [ActionStep(action=_idle, delay_ms=5_000)])

    result = run("--force", max_minutes="0.001")

    assert result.exit_code == 1


@pytest.mark.usefixtures("lock_unblocked_at_teardown")
def test_supervise_when_exit_sequence_errors_after_the_cap_ends_the_run_does_exit_two(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(
        monkeypatch,
        [_block_the_repository_lock(repo), ActionStep(action=_idle, delay_ms=5_000)],
    )

    result = run("--force", max_minutes="0.001")

    assert lockfile_path(repo) in _summary_row(result.stdout, "exit")
    assert result.exit_code == 2


async def _idle() -> None:
    """Do nothing; the step's delay is what the test needs."""


def test_supervise_when_stop_condition_ends_the_run_does_exit_zero(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo, stop={"max_iterations": 1})

    async def iterate_once() -> None:
        append_records(repo, iteration_record(seq=1), discard_record(1))

    install_driver(monkeypatch, [ActionStep(action=iterate_once), TurnEndStep(cost_usd=0.01)])

    result = run()

    assert result.exit_code == 0
