"""Tests for the rich-based progress renderer (live + plain modes).

Tests inject a deterministic ``Clock`` from ``tests._rich`` and capture
output through ``sealed_console``. Frame content is pinned with syrupy
golden snapshots; single rows and plain-mode milestones use exact-line equality.

The closing line is pinned on the reporter, then through the commands that measure
and the pre-flight of ``supervise``, each run for real on a scratch repository.

The pure reducer behind the bar (``advance``) is driven
terminal-free: ``advance`` takes ``now`` from the event's own ``at_ms``, so a
state transition is fully determined by ``(state, event)``.
"""

from __future__ import annotations

import itertools
import re
from typing import TYPE_CHECKING
from unittest.mock import create_autospec

import pytest

from gymrat.cli.app import app
from gymrat.cli.progress import ProgressReporter, ProgressState, advance, format_clock
from gymrat.cli.run_setup import resolve_render_mode
from gymrat.cli.supervise.preflight import PreflightFlags, run_preflight
from gymrat.errors import GymratError
from gymrat.progress_events import (
    HookStarted,
    PrepareFinished,
    PrepareStarted,
)
from tests._ansi import strip_ansi
from tests._config import resolved_config
from tests._git import EMIT_ONE_BENCH, write_committed_bench
from tests._rich import (
    Clock,
    console_output,
    frame_text,
    screen_lines,
)
from tests.cli._progress_helpers import ms_from_clock as _ms
from tests.cli._progress_helpers import pass_started as _pass_started
from tests.cli._progress_helpers import progress_reporter, report_full_pass
from tests.cli._runner import runner
from tests.cli._session import write_bench_config
from tests.loop._probe import BASELINE_SAMPLES
from tests.loop._settle import start_with
from tests.session.records._fixtures import baseline_record

if TYPE_CHECKING:
    from rich.console import Console
    from syrupy.assertion import SnapshotAssertion

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _summary_line(console: Console) -> str:
    """The last visible line of the rendered screen, or '' if nothing was printed."""
    visible = screen_lines(console_output(console))
    return visible[-1] if visible else ""


def _run_two_rounds(
    reporter: ProgressReporter, clock: Clock[float], *, labels: tuple[str, ...] = ("bench",)
) -> None:
    """Drive prepare plus two rounds of full 2-sample passes, one per label, to completion."""
    reporter.report(PrepareStarted(label=labels[0], at_ms=0))
    clock.tick(1)
    reporter.report(PrepareFinished(label=labels[0], at_ms=_ms(clock)))
    for round_num, label in itertools.product((1, 2), labels):
        clock.tick(1)
        report_full_pass(
            reporter,
            clock,
            round_num,
            2,
            duration_s=10,
            variant_count=len(labels),
            label=label,
        )


@pytest.fixture
def state() -> ProgressState:
    """A fresh state whose pass total is unknown, with nothing running yet."""
    return ProgressState()


# ---------------------------------------------------------------------------
# advance -- pass row and total
# ---------------------------------------------------------------------------


def test_advance_when_pass_started_does_set_the_total_from_the_event(
    state: ProgressState,
):
    result = advance(state, _pass_started(1, 5, variant_count=2, at_ms=2_000))

    assert result.total == 10


# ---------------------------------------------------------------------------
# advance -- purity
# ---------------------------------------------------------------------------


def test_advance_when_unrelated_event_does_return_state_unchanged(state: ProgressState):
    result = advance(state, HookStarted(stage="before", at_ms=7_000))

    assert result == state


# ---------------------------------------------------------------------------
# Frame golden snapshots via frame_text(reporter.frame())
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("manual_refresh")
def test_frame_when_prepare_done_and_first_pass_running_does_show_pending_eta(
    snapshot: SnapshotAssertion,
):
    _console, clock, reporter = progress_reporter("live")
    reporter.report(PrepareStarted(label="bench", at_ms=0))
    clock.tick(2)
    reporter.report(PrepareFinished(label="bench", at_ms=_ms(clock)))
    clock.tick(1)
    reporter.report(_pass_started(1, 3, at_ms=_ms(clock)))

    result = frame_text(reporter.frame())

    assert result == snapshot


@pytest.mark.usefixtures("manual_refresh")
def test_frame_when_mid_run_with_computed_eta_does_show_clock_total(
    snapshot: SnapshotAssertion,
):
    _console, clock, reporter = progress_reporter("live")
    reporter.report(PrepareFinished(label="bench", at_ms=0))
    clock.tick(1)
    report_full_pass(reporter, clock, 1, 3, duration_s=10)
    clock.tick(1)
    reporter.report(_pass_started(2, 3, at_ms=_ms(clock)))
    clock.tick(41)

    result = frame_text(reporter.frame())

    assert result == snapshot


@pytest.mark.usefixtures("manual_refresh")
def test_frame_when_last_pass_finished_does_hold_the_clock_with_no_time_left():
    _console, clock, reporter = progress_reporter("live", sample_count=2)
    _run_two_rounds(reporter, clock)
    clock.tick(30)

    result = frame_text(reporter.frame())

    assert result == "  sampling ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2 00:21/00:21"


@pytest.mark.usefixtures("manual_refresh")
def test_frame_when_multi_variant_compare_does_name_running_variant(
    snapshot: SnapshotAssertion,
):
    _console, clock, reporter = progress_reporter("live", variant_count=2, sample_count=5)
    reporter.report(PrepareFinished(label="main", at_ms=0))
    clock.tick(1)
    reporter.report(_pass_started(1, 5, variant_count=2, label="candidate", at_ms=_ms(clock)))

    result = frame_text(reporter.frame())

    assert result == snapshot


@pytest.mark.usefixtures("manual_refresh")
def test_frame_when_compact_layout_on_short_console_does_show_single_row(
    snapshot: SnapshotAssertion,
):
    _console, clock, reporter = progress_reporter("live", height=10)
    reporter.report(PrepareFinished(label="bench", at_ms=0))
    clock.tick(1)
    reporter.report(_pass_started(1, 3, at_ms=_ms(clock)))

    result = frame_text(reporter.frame())

    assert result == snapshot


# ---------------------------------------------------------------------------
# Header line -- command name, variant label, sample count
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("manual_refresh")
def test_frame_when_command_given_does_show_header_with_command_and_label(
    snapshot: SnapshotAssertion,
):
    _console, _clock, reporter = progress_reporter(
        "live", command="measure", label="ecstatic-ts", sample_count=5
    )
    reporter.report(PrepareStarted(label="ecstatic-ts", at_ms=0))

    result = frame_text(reporter.frame())

    assert result == snapshot


# ---------------------------------------------------------------------------
# Plain mode -- exact timestamped milestone lines
# ---------------------------------------------------------------------------


def test_report_when_plain_mode_prepare_finished_does_print_exact_timestamped_line():
    console, clock, reporter = progress_reporter("plain")
    clock.tick(7)
    reporter.report(PrepareStarted(label="bench", at_ms=_ms(clock)))
    clock.tick(5)

    reporter.report(PrepareFinished(label="bench", at_ms=_ms(clock)))

    assert console_output(console) == "[00:00:05] prepared bench (5s)\n"


# ---------------------------------------------------------------------------
# Summary line -- exact via injected clock
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("manual_refresh")
@pytest.mark.parametrize(
    ("labels", "closing"),
    [
        pytest.param(("bench",), "measured in 23s", id="one-variant"),
        pytest.param(("main", "candidate"), "compared in 45s", id="several-variants"),
    ],
)
def test_finish_when_live_does_print_the_closing_line(labels: tuple[str, ...], closing: str):
    console, clock, reporter = progress_reporter("live", variant_count=len(labels), sample_count=2)
    _run_two_rounds(reporter, clock, labels=labels)

    reporter.finish()

    assert _summary_line(console) == closing


@pytest.mark.usefixtures("manual_refresh")
def test_stop_when_run_never_finished_does_leave_the_screen_empty():
    console, clock, reporter = progress_reporter("live", sample_count=2)
    _run_two_rounds(reporter, clock)

    reporter.stop()

    assert screen_lines(console_output(console)) == []


def test_finish_when_plain_mode_does_print_only_the_milestone_lines():
    console, clock, reporter = progress_reporter("plain", sample_count=2)
    _run_two_rounds(reporter, clock)

    reporter.finish()

    assert console_output(console) == (
        "[00:00:01] prepared bench (1s)\n"
        "[00:00:12] pass 1/2 · bench (10s)\n"
        "[00:00:23] pass 2/2 · bench (10s)\n"
    )


# ---------------------------------------------------------------------------
# Closing line -- through the commands that measure
# ---------------------------------------------------------------------------

#: A bench command every target can run.
_WORKING_BENCH = "sh bench.sh"

#: A bench command that exits non-zero in every target.
_FAILING_BENCH = "sh absent.sh"


def _closing_verbs(stderr: str) -> list[str]:
    """The verb that opens each closing line of ``stderr``, in order."""
    return re.findall(r"^(compared|measured) in ", strip_ansi(stderr), flags=re.MULTILINE)


@pytest.fixture
def live_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render progress live, though the captured stderr is no terminal."""
    monkeypatch.setattr(
        "gymrat.cli.run_setup.resolve_render_mode",
        create_autospec(resolve_render_mode, return_value="live"),
    )


@pytest.fixture
def bench_repo(repo: str) -> str:
    """A repo whose branches share one bench, with an open session and a recorded baseline."""
    write_committed_bench(repo, EMIT_ONE_BENCH, branches=("cand",))
    start_with(repo, (baseline_record(samples=BASELINE_SAMPLES),))
    return repo


@pytest.fixture
def unmeasured_repo(repo: str) -> str:
    """A repo with a committed bench and an open session that has no baseline yet."""
    write_committed_bench(repo, EMIT_ONE_BENCH)
    start_with(repo)
    return repo


def _preflight(repo: str, *, bench: str) -> None:
    """Run the pre-flight of ``supervise`` on ``repo``, which measures its missing baseline."""
    run_preflight(
        root=repo,
        config=resolved_config(bench=bench, samples=2),
        flags=PreflightFlags(baseline_ref=None, max_minutes=60, force=False, allow_dirty=False),
    )


@pytest.mark.usefixtures("manual_refresh", "live_mode")
@pytest.mark.parametrize(
    ("argv", "verb"),
    [
        pytest.param(["compare", "main", "cand"], "compared", id="compare"),
        pytest.param(["measure", "main"], "measured", id="measure"),
        pytest.param(["probe"], "measured", id="probe"),
    ],
)
def test_command_when_live_run_succeeds_does_print_one_closing_line(
    argv: list[str], verb: str, bench_repo: str
):
    write_bench_config(bench_repo, bench=_WORKING_BENCH, samples=6)

    result = runner.invoke(app, argv)

    assert result.exit_code == 0, result.stderr
    assert _closing_verbs(result.stderr) == [verb]


@pytest.mark.usefixtures("manual_refresh", "live_mode")
@pytest.mark.parametrize(
    ("argv", "bench"),
    [
        pytest.param(["compare", "main", "cand"], _FAILING_BENCH, id="compare-failed"),
        pytest.param(["compare", "main", "banana"], _WORKING_BENCH, id="compare-refused"),
        pytest.param(["measure", "main"], _FAILING_BENCH, id="measure-failed"),
        pytest.param(["probe"], _FAILING_BENCH, id="probe-failed"),
    ],
)
def test_command_when_live_run_does_not_succeed_does_print_no_closing_line(
    argv: list[str], bench: str, bench_repo: str
):
    write_bench_config(bench_repo, bench=bench, samples=6)

    result = runner.invoke(app, argv)

    assert result.exit_code == 2
    assert _closing_verbs(result.stderr) == []


@pytest.mark.usefixtures("manual_refresh", "live_mode")
def test_compare_when_live_run_has_nothing_to_judge_does_print_no_closing_line(bench_repo: str):
    write_bench_config(
        bench_repo, bench=_WORKING_BENCH, samples=6, metrics={"x": {"gating": False}}
    )

    result = runner.invoke(app, ["compare", "main", "cand", "--fail-on", "regressed"])

    assert result.exit_code == 2
    assert _closing_verbs(result.stderr) == []


@pytest.mark.usefixtures("manual_refresh", "live_mode")
def test_preflight_when_live_baseline_measured_does_print_one_closing_line(
    unmeasured_repo: str, capsys: pytest.CaptureFixture[str]
):
    _preflight(unmeasured_repo, bench=_WORKING_BENCH)

    assert _closing_verbs(capsys.readouterr().err) == ["measured"]


@pytest.mark.usefixtures("manual_refresh", "live_mode")
def test_preflight_when_live_baseline_fails_does_print_no_closing_line(
    unmeasured_repo: str, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(GymratError):
        _preflight(unmeasured_repo, bench=_FAILING_BENCH)

    assert _closing_verbs(capsys.readouterr().err) == []


# ---------------------------------------------------------------------------
# format_clock
# ---------------------------------------------------------------------------


def test_format_clock_when_past_an_hour_does_show_the_hour_tier():
    assert format_clock(4_065_000) == "1:07:45"
