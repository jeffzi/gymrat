"""Tests for :mod:`gymrat.command_run`.

They exercise ``with_repo_lock``'s locking and command-record behavior, the
edge cases around missing session logs and failed appends, the command spans it
emits when tracing is enabled, and the layering guard that keeps the seam free
of the CLI package.
"""

import asyncio
import contextlib
import errno
import itertools
import os
from collections.abc import Awaitable, Callable, Generator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
import typer
from filelock import FileLock

from gymrat.command_run import CommandTrace, command_origin, with_repo_lock
from gymrat.errors import GymratError
from gymrat.loop.stop_condition import LoopStopError
from gymrat.session.lock import LockContentionError, is_held, os_lock_file
from gymrat.session.paths import lockfile_path, repo_root, session_dir, session_jsonl_path
from gymrat.session.records import CommandRecord, SessionRecord, record_event
from gymrat.session.schema import CommandReason
from gymrat.session.store import session_header
from gymrat.telemetry.provider import span_id_of, trace_id_of
from gymrat.utils import monotonic_ms
from tests._command_bodies import ok_body
from tests._git import refuse_git_lookups
from tests._imports import loaded_under, modules_imported_by
from tests._lock import hold_lock, remove_lock_files
from tests._mode_bits import needs_mode_bits
from tests.session.records._fixtures import (
    FRESH_SESSION_ID,
    append_raw,
    append_records,
    archive_and_reopen_session_log,
    baseline_record,
    hook_record,
    iteration_record,
    log_records,
    seeded_session,
    session_record,
    tear_final_line,
    write_session_log,
)
from tests.telemetry._collector import otlp_collector
from tests.telemetry._fixtures import (
    arm_placeholder_endpoint,
    memory_tracing,
    span_by_name,
    spans_by_prefix,
)


def _closing_command_record(root: str) -> CommandRecord:
    """Return the final record of ``root``'s session log, failing unless it is a command record."""
    cmd = log_records(root)[-1]
    assert isinstance(cmd, CommandRecord)
    return cmd


# ---------------------------------------------------------------------------
# command_origin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        pytest.param("tool", "tool", id="env-tool"),
        pytest.param("tools", "cli", id="env-near-miss"),
    ],
)
def test_command_origin_when_env_varies_does_answer_tool_only_for_exact_tool(
    monkeypatch: pytest.MonkeyPatch, env_value: str, expected: str
):
    monkeypatch.setenv("GYMRAT_COMMAND_ORIGIN", env_value)

    origin = command_origin()

    assert origin == expected


# ---------------------------------------------------------------------------
# with_repo_lock — locking behavior
# ---------------------------------------------------------------------------


async def test_with_repo_lock_when_inside_repo_does_scope_the_lock_to_the_body(
    repo: str,
):
    lock_path = lockfile_path(repo_root())
    held_during: list[bool] = []

    async def body(trace: CommandTrace) -> str:
        held_during.append(is_held(lock_path))
        return "measured"

    result = await with_repo_lock("compare", body)

    assert result == "measured"
    assert held_during == [True]
    assert not is_held(lock_path)


def _session_log_text(root: str) -> str | None:
    """Return the text of ``root``'s session log, or ``None`` when it does not exist."""
    jsonl_path = Path(session_jsonl_path(root))
    return jsonl_path.read_text(encoding="utf-8") if jsonl_path.exists() else None


def _write_empty_session_log(root: str) -> None:
    """Create ``root``'s session log as an empty file, making its parent directory if absent."""
    jsonl_path = Path(session_jsonl_path(root))
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.write_text("", encoding="utf-8")


@pytest.mark.parametrize(
    ("prepare", "expected"),
    [
        pytest.param(None, None, id="missing"),
        pytest.param(_write_empty_session_log, "", id="empty"),
    ],
)
async def test_with_repo_lock_when_session_log_missing_or_empty_does_leave_it_untouched_without_a_warning(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    prepare: Callable[[str], None] | None,
    expected: str | None,
):
    if prepare is not None:
        prepare(repo)
    arm_placeholder_endpoint(monkeypatch)

    await with_repo_lock("compare", ok_body)

    assert (_session_log_text(repo), capsys.readouterr().err) == (expected, "")


async def test_with_repo_lock_when_outside_repo_does_run_body_without_a_lock(
    plain_directory: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(plain_directory)

    async def body(trace: CommandTrace) -> str:
        return "ran"

    result = await with_repo_lock("compare", body)

    assert result == "ran"
    assert not await asyncio.to_thread(Path(lockfile_path(plain_directory)).exists)


async def test_with_repo_lock_when_git_fails_otherwise_does_raise_without_running_body(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    refuse_git_lookups(monkeypatch)
    called: list[bool] = []

    async def body(trace: CommandTrace) -> str:
        called.append(True)
        return "should-not-run"

    with pytest.raises(GymratError):
        await with_repo_lock("compare", body)

    assert called == []


# ---------------------------------------------------------------------------
# with_repo_lock — command record appending
# ---------------------------------------------------------------------------


#: The traceparent an outer caller hands down through ``TRACEPARENT``.
_OUTER_TRACEPARENT = "00-abc-def-01"


@pytest.mark.parametrize(
    ("args", "env", "expected"),
    [
        pytest.param(None, {}, ({}, None), id="args-none"),
        pytest.param({"samples": 5}, {}, ({"samples": 5}, None), id="args-given"),
        pytest.param(
            None,
            {"TRACEPARENT": _OUTER_TRACEPARENT, "GYMRAT_TRACEPARENT": "00-123-456-01"},
            ({}, "00-123-456-01"),
            id="gymrat-traceparent-wins",
        ),
        pytest.param(
            None,
            {"TRACEPARENT": _OUTER_TRACEPARENT, "GYMRAT_TRACEPARENT": ""},
            ({}, _OUTER_TRACEPARENT),
            id="empty-gymrat-traceparent-falls-back",
        ),
    ],
)
async def test_with_repo_lock_when_body_succeeds_does_append_its_command_record(
    *,
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: dict[str, object] | None,
    env: dict[str, str],
    expected: tuple[dict[str, object], str | None],
):
    seeded_session(repo)
    monotonic_readings = itertools.chain([100.0], itertools.repeat(350.0))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        "gymrat.utils.monotonic_ms", create_autospec(monotonic_ms, side_effect=monotonic_readings)
    )

    await with_repo_lock("measure", ok_body, args=args)

    cmd = _closing_command_record(repo_root())
    assert (cmd.name, cmd.exit_code, cmd.reason, cmd.duration_ms) == ("measure", 0, None, 250)
    assert (cmd.args, cmd.traceparent) == expected
    assert capsys.readouterr().err == ""


async def _gate_body(trace: CommandTrace) -> str:
    trace.gate = True
    trace.reason = "gating-regression"
    return "gated"


async def _gate_without_reason_body(trace: CommandTrace) -> str:
    trace.gate = True
    return "gated"


async def _refused_and_gated_body(trace: CommandTrace) -> str:
    trace.refused = True
    trace.gate = True
    trace.reason = "nothing-compared"
    return "refused"


async def _refused_without_reason_body(trace: CommandTrace) -> str:
    trace.refused = True
    return "refused"


async def _loop_stop_body(trace: CommandTrace) -> str:
    msg = "stopping"
    raise LoopStopError(msg)


async def _loop_stop_with_reason_body(trace: CommandTrace) -> str:
    msg = "out of time"
    raise LoopStopError(msg, reason="budget-exceeded")


async def _exit_with_reason_body(trace: CommandTrace) -> str:
    trace.reason = "fail-on"
    raise typer.Exit(code=1)


async def _exit_zero_body(trace: CommandTrace) -> str:
    raise typer.Exit(code=0)


async def _exit_zero_with_reason_body(trace: CommandTrace) -> str:
    trace.reason = "fail-on"
    raise typer.Exit(code=0)


async def _exit_three_with_reason_body(trace: CommandTrace) -> str:
    trace.reason = "fail-on"
    raise typer.Exit(code=3)


async def _exit_three_body(trace: CommandTrace) -> str:
    raise typer.Exit(code=3)


async def _exit_one_body(trace: CommandTrace) -> str:
    raise typer.Exit(code=1)


async def _system_exit_one_with_reason_body(trace: CommandTrace) -> str:
    trace.reason = "fail-on"
    raise SystemExit(1)


async def _system_exit_none_body(trace: CommandTrace) -> str:
    raise SystemExit


async def _system_exit_message_body(trace: CommandTrace) -> str:
    msg = "fatal"
    raise SystemExit(msg)


async def _system_exit_three_body(trace: CommandTrace) -> str:
    raise SystemExit(3)


async def _system_exit_zero_body(trace: CommandTrace) -> str:
    raise SystemExit(0)


async def _gymrat_error_with_reason_body(trace: CommandTrace) -> str:
    msg = "boom"
    raise GymratError(msg, reason="no-session")


async def _gymrat_error_body(trace: CommandTrace) -> str:
    msg = "boom"
    raise GymratError(msg)


async def _unexpected_error_body(trace: CommandTrace) -> str:
    msg = "unexpected"
    raise RuntimeError(msg)


@pytest.mark.parametrize(
    ("body", "raised", "recorded"),
    [
        pytest.param(_gate_body, None, (1, "gating-regression"), id="gate-set"),
        pytest.param(_gate_without_reason_body, None, (1, "error"), id="gate-no-reason"),
        pytest.param(
            _refused_and_gated_body, None, (2, "nothing-compared"), id="refused-wins-over-gate"
        ),
        pytest.param(_refused_without_reason_body, None, (2, "error"), id="refused-no-reason"),
        pytest.param(_loop_stop_body, LoopStopError, (1, "stop-condition"), id="loop-stop"),
        pytest.param(
            _loop_stop_with_reason_body,
            LoopStopError,
            (1, "budget-exceeded"),
            id="loop-stop-with-reason",
        ),
        pytest.param(_exit_with_reason_body, typer.Exit, (1, "fail-on"), id="exit-1"),
        pytest.param(_exit_one_body, typer.Exit, (1, "error"), id="exit-1-no-reason"),
        pytest.param(_exit_zero_body, typer.Exit, (0, None), id="exit-0"),
        pytest.param(_exit_zero_with_reason_body, typer.Exit, (0, None), id="exit-0-with-reason"),
        pytest.param(
            _exit_three_with_reason_body, typer.Exit, (2, "fail-on"), id="exit-3-with-reason"
        ),
        pytest.param(_exit_three_body, typer.Exit, (2, "error"), id="exit-3-no-reason"),
        pytest.param(
            _system_exit_one_with_reason_body,
            SystemExit,
            (1, "fail-on"),
            id="system-exit-1-with-reason",
        ),
        pytest.param(_system_exit_none_body, SystemExit, (0, None), id="system-exit-none"),
        pytest.param(_system_exit_zero_body, SystemExit, (0, None), id="system-exit-0"),
        pytest.param(
            _system_exit_message_body, SystemExit, (1, "error"), id="system-exit-non-integer"
        ),
        pytest.param(_system_exit_three_body, SystemExit, (2, "error"), id="system-exit-3"),
        pytest.param(
            _gymrat_error_with_reason_body,
            GymratError,
            (2, "no-session"),
            id="gymrat-error-with-reason",
        ),
        pytest.param(_gymrat_error_body, GymratError, (2, "error"), id="gymrat-error"),
        pytest.param(_unexpected_error_body, RuntimeError, (2, "error"), id="unexpected"),
    ],
)
async def test_with_repo_lock_when_body_ends_does_record_its_exit_code_and_reason(
    repo: str,
    body: Callable[[CommandTrace], Awaitable[str]],
    raised: type[BaseException] | None,
    recorded: tuple[int, CommandReason | None],
):
    seeded_session(repo)

    with pytest.raises(raised) if raised is not None else contextlib.nullcontext():
        await with_repo_lock("iterate", body)

    cmd = _closing_command_record(repo_root())
    assert (cmd.exit_code, cmd.reason) == recorded


# ---------------------------------------------------------------------------
# with_repo_lock — failed append warning
# ---------------------------------------------------------------------------


async def _result_body(trace: CommandTrace) -> str:
    return "result"


async def _failing_body(trace: CommandTrace) -> str:
    msg = "body failed"
    raise RuntimeError(msg)


@needs_mode_bits
async def test_with_repo_lock_when_append_fails_does_keep_the_body_result_with_a_warning(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    seeded_session(repo)
    await asyncio.to_thread(Path(session_jsonl_path(repo_root())).chmod, 0o400)

    result = await with_repo_lock("measure", _result_body)

    assert result == "result"
    assert os.strerror(errno.EACCES) in capsys.readouterr().err


async def test_with_repo_lock_when_record_construction_fails_does_keep_the_body_error_releasing_the_lock(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    seeded_session(repo)

    with pytest.raises(RuntimeError):
        await with_repo_lock("", _failing_body)

    assert capsys.readouterr().err != ""
    assert not is_held(lockfile_path(repo_root()))


@contextlib.contextmanager
def _searchable_on_exit(directory: Path) -> Generator[None]:
    """Give ``directory`` its search bit back on exit, whatever the body did to it."""
    try:
        yield
    finally:
        directory.chmod(0o700)


@needs_mode_bits
async def test_with_repo_lock_when_session_log_size_unreadable_does_keep_the_body_result_with_a_warning(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    seeded_session(repo)
    directory = Path(session_dir(repo_root()))

    async def body(trace: CommandTrace) -> str:
        await asyncio.to_thread(directory.chmod, 0o600)
        return "result"

    with _searchable_on_exit(directory):
        result = await with_repo_lock("measure", body)

    assert result == "result"
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 1
    assert os.strerror(errno.EACCES) in warnings[0]


# ---------------------------------------------------------------------------
# with_repo_lock — explicit root
# ---------------------------------------------------------------------------


@pytest.fixture
def plain_directory(tmp_path: Path) -> Iterator[str]:
    """A directory that is not a git repository, with its lock files removed on teardown."""
    directory = tmp_path / "plain"
    directory.mkdir()
    yield str(directory)
    remove_lock_files(str(directory))


async def test_with_repo_lock_when_root_given_does_operate_on_that_repo_not_the_cwd(
    create_scratch_repo: Callable[[], str], monkeypatch: pytest.MonkeyPatch
):
    cwd_repo = create_scratch_repo()
    target_repo = create_scratch_repo()
    monkeypatch.chdir(cwd_repo)
    cwd_header = session_record()
    write_session_log(cwd_repo, cwd_header)
    write_session_log(target_repo, session_record())
    jsonl_path = Path(session_jsonl_path(target_repo))
    intact_log = await asyncio.to_thread(jsonl_path.read_bytes)
    tear_final_line(jsonl_path)
    seen: dict[str, object] = {}

    async def body(trace: CommandTrace) -> str:
        seen["log"] = await asyncio.to_thread(jsonl_path.read_bytes)
        seen["held"] = (
            is_held(lockfile_path(target_repo)),
            is_held(lockfile_path(cwd_repo)),
        )
        return "ran"

    await with_repo_lock("measure", body, root=target_repo)

    _closing_command_record(target_repo)
    assert seen == {"log": intact_log, "held": (True, False)}
    assert log_records(cwd_repo) == [cwd_header]


async def test_with_repo_lock_when_root_is_not_a_repository_does_hold_its_lock_without_consulting_git(
    plain_directory: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    refuse_git_lookups(monkeypatch)
    held: dict[str, bool] = {}

    async def body(trace: CommandTrace) -> str:
        held["target"] = is_held(lockfile_path(plain_directory))
        return "ran"

    await with_repo_lock("compare", body, root=plain_directory)

    assert held["target"] is True


# ---------------------------------------------------------------------------
# with_repo_lock — command span export (tracing enabled)
# ---------------------------------------------------------------------------

#: A W3C traceparent whose parent span id the command span must pick up.
_VALID_TRACEPARENT = "00-0102030405060708090a0b0c0d0e0f10-1112131415161718-01"


async def test_with_repo_lock_when_tracing_configured_for_another_session_does_degrade_to_a_warning(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    seeded_session(repo)

    with memory_tracing(FRESH_SESSION_ID):
        await with_repo_lock("measure", ok_body)

    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 1
    assert isinstance(log_records(repo_root())[-1], CommandRecord)


async def test_with_repo_lock_when_tracing_enabled_without_traceparent_does_parent_the_command_span_on_the_session(
    repo: str,
):
    header = seeded_session(repo)

    with memory_tracing(header.session_id) as exporter:
        await with_repo_lock("measure", ok_body)

    span = span_by_name(exporter.get_finished_spans(), "gymrat.command.measure")
    assert span.parent is not None
    assert span.parent.span_id == span_id_of(header.session_id, "session")


def _seeded_session_with_blank_lines(root: str) -> SessionRecord:
    """Write a session header and a hook record with two blank lines between them."""
    header = session_record()
    append_records(root, header)
    append_raw(session_jsonl_path(root), b"\n\n")
    append_records(root, hook_record())
    return header


async def _iterate_body(trace: CommandTrace) -> str:
    """Append an iteration then a baseline record, distinct from the pre-body hook record."""
    append_records(repo_root(), iteration_record(), baseline_record())
    return "ok"


async def test_with_repo_lock_when_log_holds_blank_lines_does_key_the_span_on_record_position_with_only_body_events(
    repo: str,
):
    header = _seeded_session_with_blank_lines(repo)
    appended_events = [
        record_event(iteration_record())[0],
        record_event(baseline_record())[0],
    ]

    with memory_tracing(header.session_id) as exporter:
        await with_repo_lock("iterate", _iterate_body)

    span = span_by_name(exporter.get_finished_spans(), "gymrat.command.iterate")
    context = span.context
    assert context is not None
    assert [e.name for e in span.events] == appended_events
    assert context.span_id == span_id_of(header.session_id, f"command:{len(log_records(repo))}")


def _rival_appends_during_lock_wait(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    """Hold ``root``'s repository lock as a rival that appends a hook record while a command waits.

    The rival appends its record when the command first waits on the OS lock,
    then releases the lock so the command takes it.

    Args:
        monkeypatch: The fixture that patches ``FileLock.acquire`` for the test.
        root: The repository whose lock the rival holds.
    """
    lock_file = os_lock_file(lockfile_path(root))
    rival = hold_lock(lockfile_path(root), "iterate")
    real_acquire = FileLock.acquire
    appended: list[bool] = []

    def acquire_after_rival(self: FileLock, *args: Any, **kwargs: Any) -> Any:
        if self.lock_file != lock_file:
            return real_acquire(self, *args, **kwargs)
        if not appended:
            appended.append(True)
            append_records(root, hook_record())
        if rival.is_locked:
            rival.release()
        return real_acquire(self, *args, **kwargs)

    monkeypatch.setattr(
        FileLock, "acquire", create_autospec(FileLock.acquire, side_effect=acquire_after_rival)
    )


async def test_with_repo_lock_when_rival_appended_during_lock_wait_does_export_only_records_appended_after_taking_the_lock(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
):
    header = seeded_session(repo)
    _rival_appends_during_lock_wait(monkeypatch, repo_root())
    appended_events = [
        record_event(iteration_record())[0],
        record_event(baseline_record())[0],
    ]

    with memory_tracing(header.session_id) as exporter:
        await with_repo_lock("iterate", _iterate_body)

    span = span_by_name(exporter.get_finished_spans(), "gymrat.command.iterate")
    assert [e.name for e in span.events] == appended_events


async def test_with_repo_lock_when_lock_wait_times_out_does_raise_the_contention_error_without_a_command_span(
    repo: str,
):
    header = seeded_session(repo)
    hold_lock(lockfile_path(repo_root()), "iterate")

    with (
        memory_tracing(header.session_id) as exporter,
        pytest.raises(LockContentionError),
    ):
        await with_repo_lock("measure", ok_body)

    assert spans_by_prefix(exporter.get_finished_spans(), "gymrat.command.") == []


@pytest.mark.parametrize(
    ("gymrat_traceparent", "parent_key"),
    [
        pytest.param(_VALID_TRACEPARENT, None, id="valid-is-the-parent"),
        pytest.param("not-a-valid-traceparent", "session", id="malformed-falls-back-to-session"),
    ],
)
async def test_with_repo_lock_when_gymrat_traceparent_set_does_parent_on_it_only_when_valid(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    gymrat_traceparent: str,
    parent_key: str | None,
):
    header = seeded_session(repo)
    monkeypatch.setenv("GYMRAT_TRACEPARENT", gymrat_traceparent)
    expected_parent = (
        0x1112131415161718 if parent_key is None else span_id_of(header.session_id, parent_key)
    )

    with memory_tracing(header.session_id) as exporter:
        await with_repo_lock("measure", ok_body)

    span = span_by_name(exporter.get_finished_spans(), "gymrat.command.measure")
    assert span.parent is not None
    assert span.parent.span_id == expected_parent


def _unreadable_once(monkeypatch: pytest.MonkeyPatch, jsonl_path: Path) -> None:
    """Make the first read of ``jsonl_path``'s bytes fail with a permission error."""
    read_bytes = Path.read_bytes
    denied: list[Path] = []

    def read_bytes_denied_once(path: Path) -> bytes:
        if path == jsonl_path and not denied:
            denied.append(path)
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return read_bytes(path)

    monkeypatch.setattr(
        Path, "read_bytes", create_autospec(Path.read_bytes, side_effect=read_bytes_denied_once)
    )


async def test_with_repo_lock_when_session_log_unreadable_before_body_does_warn_once_naming_the_error(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    header = seeded_session(repo)
    _unreadable_once(monkeypatch, Path(session_jsonl_path(repo_root())))

    with memory_tracing(header.session_id):
        await with_repo_lock("measure", ok_body)

    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 1
    assert os.strerror(errno.EACCES) in warnings[0]


async def test_with_repo_lock_when_session_log_unreadable_before_body_does_emit_no_command_span(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
):
    header = seeded_session(repo)
    _unreadable_once(monkeypatch, Path(session_jsonl_path(repo_root())))

    with memory_tracing(header.session_id) as exporter:
        await with_repo_lock("measure", ok_body)

    assert spans_by_prefix(exporter.get_finished_spans(), "gymrat.command.") == []


async def test_with_repo_lock_when_session_log_unparsable_after_body_does_keep_the_body_error_with_a_warning(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    header = seeded_session(repo)
    garbage_at = f"{session_jsonl_path(repo_root())}:2"

    async def body(trace: CommandTrace) -> str:
        append_raw(session_jsonl_path(repo_root()), b"banana\n")
        msg = "body failed"
        raise RuntimeError(msg)

    with memory_tracing(header.session_id), pytest.raises(RuntimeError, match="body failed"):
        await with_repo_lock("measure", body)

    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 1
    assert garbage_at in warnings[0]


async def test_with_repo_lock_when_session_log_unparsable_before_body_does_keep_the_body_result_with_one_warning(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    header = seeded_session(repo)
    append_raw(session_jsonl_path(repo_root()), b"banana\n")
    garbage_at = f"{session_jsonl_path(repo_root())}:2"

    with memory_tracing(header.session_id):
        result = await with_repo_lock("iterate", _iterate_body)

    assert result == "ok"
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 1
    assert garbage_at in warnings[0]


# ---------------------------------------------------------------------------
# with_repo_lock — a start that opens a new session log
# ---------------------------------------------------------------------------


def _start_body(previous: SessionRecord) -> Callable[[CommandTrace], Awaitable[str]]:
    """A ``start`` body that replaces ``previous``'s log with a fresh session's."""

    async def body(trace: CommandTrace) -> str:
        archive_and_reopen_session_log(previous, session_record(session_id=FRESH_SESSION_ID))
        return "started"

    return body


def _seeded_long_session(repo: str) -> SessionRecord:
    """Write a session header followed by three iterations, longer than a fresh session's log."""
    header = session_record()
    write_session_log(repo, header, tuple(iteration_record(seq=seq) for seq in (1, 2, 3)))
    return header


async def test_with_repo_lock_when_start_opens_a_new_session_does_trace_the_log_holding_the_record(
    repo: str,
):
    previous = _seeded_long_session(repo)
    baseline_event, _attrs = record_event(baseline_record())

    with memory_tracing(FRESH_SESSION_ID) as exporter:
        await with_repo_lock("start", _start_body(previous))

    records = log_records(repo_root())
    assert isinstance(records[-1], CommandRecord)
    holder = session_header(repo_root())
    assert holder is not None
    span = span_by_name(exporter.get_finished_spans(), "gymrat.command.start")
    context = span.context
    assert context is not None
    assert (context.trace_id, context.span_id) == (
        trace_id_of(holder.session_id),
        span_id_of(holder.session_id, f"command:{len(records)}"),
    )
    event_names = [e.name for e in span.events]
    assert baseline_event in event_names


@needs_mode_bits
async def test_with_repo_lock_when_start_cannot_append_its_record_does_emit_no_command_span(
    repo: str,
    capsys: pytest.CaptureFixture[str],
):
    previous = _seeded_long_session(repo)
    start = _start_body(previous)

    async def start_leaving_a_read_only_log(trace: CommandTrace) -> str:
        started = await start(trace)
        await asyncio.to_thread(Path(session_jsonl_path(repo_root())).chmod, 0o400)
        return started

    with memory_tracing(FRESH_SESSION_ID) as exporter:
        await with_repo_lock("start", start_leaving_a_read_only_log)

    warnings = capsys.readouterr().err.splitlines()
    assert spans_by_prefix(exporter.get_finished_spans(), "gymrat.command.") == []
    assert len(warnings) == 1
    assert os.strerror(errno.EACCES) in warnings[0]


# ---------------------------------------------------------------------------
# with_repo_lock — command span export to a real collector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variable", "path"),
    [
        pytest.param("OTEL_EXPORTER_OTLP_ENDPOINT", "", id="base-endpoint"),
        pytest.param("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "/v1/traces", id="traces-endpoint"),
    ],
)
async def test_with_repo_lock_when_first_start_traced_only_by_endpoint_does_export_its_span_keyed_on_the_new_session(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    path: str,
):
    async def first_start(trace: CommandTrace) -> str:
        write_session_log(repo_root(), session_record(session_id=FRESH_SESSION_ID))
        return "started"

    with otlp_collector() as collector:
        monkeypatch.setenv(variable, f"{collector.endpoint}{path}")
        await with_repo_lock("start", first_start)

    start_sessions = [
        span.attributes.get("gymrat.session.id")
        for span in collector.spans
        if span.name == "gymrat.command.start"
    ]
    assert start_sessions == [FRESH_SESSION_ID]


# ---------------------------------------------------------------------------
# layering — the seam stays free of the CLI package
# ---------------------------------------------------------------------------


def test_importing_command_run_when_fresh_interpreter_does_not_load_the_cli_package():
    loaded = modules_imported_by("gymrat.command_run")

    assert loaded_under(loaded, "gymrat.cli") == []
