"""Tests for the iterate progress renderer (live checklist + plain modes).

Tests inject a deterministic ``Clock`` from ``tests._rich`` and capture
output through ``sealed_console``.  Frame content is pinned with syrupy
golden snapshots, exact frame text on the compact layout, or the judge row's
style runs; plain-mode milestones use exact-line equality; live wiring
assertions check ``Live`` attributes directly.
"""

from __future__ import annotations

import functools
import itertools
from typing import TYPE_CHECKING

import pytest
from rich.style import Style

from gymrat.cli.style import STYLE_META
from gymrat.progress_events import (
    ConfirmSkipped,
    ConfirmStarted,
    HookFinished,
    IterationRecorded,
    JudgeFinished,
    JudgeStarted,
    PrepareFinished,
    PrepareStarted,
)
from tests._rich import (
    Clock,
    console_output,
    frame_text,
    sealed_console,
)
from tests.cli._progress_helpers import iterate_renderer, record_mounted_lives, report_full_pass
from tests.cli._progress_helpers import ms_from_clock as _ms
from tests.cli._progress_helpers import pass_finished as _pass_finished
from tests.cli._progress_helpers import pass_started as _pass_started

if TYPE_CHECKING:
    from rich.console import RenderableType
    from rich.segment import Segment
    from syrupy.assertion import SnapshotAssertion

    from gymrat.cli.iterate.progress import IterateRenderer

pytestmark = pytest.mark.usefixtures("manual_refresh")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_one_round(renderer: IterateRenderer, clock: Clock[float]) -> None:
    for label in ("baseline", "candidate"):
        report_full_pass(renderer, clock, 1, 1, variant_count=2, label=label, duration_s=2.5)


def _frame(renderer: IterateRenderer, clock: Clock[float], *, width: int = 80) -> str:
    return frame_text(renderer.frame(), width=width, get_time=clock)


def _style_name(segment: Segment) -> str:
    return str(segment.style) if segment.style else ""


def _judge_detail_style_runs(renderable: RenderableType) -> list[tuple[str, str]]:
    """Render *renderable* in color and return its judge row's detail.

    Args:
        renderable: The iterate frame to render.

    Returns:
        The detail as style-merged ``(text, style)`` runs. The done glyph and
        the ``judged`` label that open the row are dropped, so only the
        verdict's own styling remains.
    """
    styled = sealed_console(width=120, no_color=False, color_system="truecolor")
    lines = styled.render_lines(renderable, pad=False)
    judge_row = next(line for line in lines if "judged" in "".join(seg.text for seg in line))
    runs = [
        ("".join(seg.text for seg in segments), style)
        for style, segments in itertools.groupby(judge_row, key=_style_name)
    ]
    label_end = next(i for i, (text, _style) in enumerate(runs) if text.endswith("judged "))
    return runs[label_end + 1 :]


_live = functools.partial(iterate_renderer, "live")


# ---------------------------------------------------------------------------
# Initial frame and prepare
# ---------------------------------------------------------------------------


def test_frame_when_initial_does_show_all_nodes_pending(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live(seq=3, session_id="abc-123", metric_count=4)

    result = _frame(renderer, clock)

    assert result == snapshot


def test_frame_when_worktree_preparing_does_name_its_target(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live()

    renderer.report(PrepareStarted(label="baseline", at_ms=0))

    assert _frame(renderer, clock) == snapshot


# ---------------------------------------------------------------------------
# Sampling passes
# ---------------------------------------------------------------------------


def test_frame_when_passes_mid_run_does_show_pass_progress(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live(sample_count=5)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    clock.tick(1)
    report_full_pass(renderer, clock, 1, 5, variant_count=2, label="baseline", duration_s=10)
    clock.tick(1)
    report_full_pass(renderer, clock, 1, 5, variant_count=2, label="candidate", duration_s=10)
    clock.tick(1)
    renderer.report(
        _pass_started(
            2,
            5,
            variant_count=2,
            label="baseline",
            at_ms=_ms(clock),
        )
    )
    clock.tick(41)

    result = _frame(renderer, clock)

    assert result == snapshot


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


def test_frame_when_judge_started_does_show_running_with_elapsed(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live(sample_count=1)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    _sample_one_round(renderer, clock)
    clock.tick(1)
    renderer.report(JudgeStarted(at_ms=_ms(clock)))
    clock.tick(3)

    result = _frame(renderer, clock)

    assert result == snapshot


def test_frame_when_judge_finished_does_style_regressed_names_apart_from_dim_wording():
    _console, clock, renderer = _live(sample_count=1, metric_count=5)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    _sample_one_round(renderer, clock)
    clock.tick(1)
    regressed = ("latency",)

    renderer.report(JudgeFinished(primary_delta_pct=-3.2, regressed=regressed, at_ms=_ms(clock)))

    assert _judge_detail_style_runs(renderer.frame()) == [
        ("-3.2% on geomean · 1 regressed: ", str(Style.parse(STYLE_META))),
        ("latency", ""),
    ]


# ---------------------------------------------------------------------------
# Confirm
# ---------------------------------------------------------------------------


def test_frame_when_confirm_runs_after_an_alerting_judge_does_show_its_progress_row(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live(sample_count=5)
    clock.tick(5)
    renderer.report(JudgeFinished(primary_delta_pct=2.5, regressed=("latency",), at_ms=_ms(clock)))
    clock.tick(0.1)
    renderer.report(ConfirmStarted(filtered_metrics=("latency",), at_ms=_ms(clock)))
    clock.tick(0.9)

    renderer.report(
        _pass_started(
            1,
            5,
            variant_count=2,
            label="baseline",
            at_ms=_ms(clock),
            phase="confirm",
        )
    )

    assert _frame(renderer, clock) == snapshot


def test_frame_when_last_confirm_pass_finished_does_hold_its_clock_with_no_time_left(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live(sample_count=1)
    renderer.report(JudgeFinished(primary_delta_pct=2.5, regressed=("latency",), at_ms=0))
    renderer.report(ConfirmStarted(filtered_metrics=("latency",), at_ms=0))
    started = functools.partial(_pass_started, variant_count=2, phase="confirm")
    finished = functools.partial(_pass_finished, variant_count=2, phase="confirm")
    renderer.report(started(1, 1, label="baseline", at_ms=_ms(clock)))
    clock.tick(2)
    renderer.report(finished(1, 1, label="baseline", at_ms=_ms(clock)))
    renderer.report(started(1, 1, label="candidate", at_ms=_ms(clock)))
    clock.tick(3)
    renderer.report(finished(1, 1, label="candidate", at_ms=_ms(clock)))
    clock.tick(30)

    result = _frame(renderer, clock)

    assert result == snapshot


def test_frame_when_confirm_skipped_after_a_regression_does_keep_a_skipped_confirm_row(
    snapshot: SnapshotAssertion,
):
    _console, clock, renderer = _live(sample_count=1)
    clock.tick(5)
    renderer.report(JudgeFinished(primary_delta_pct=2.0, regressed=("latency",), at_ms=_ms(clock)))
    renderer.report(ConfirmSkipped(at_ms=_ms(clock)))
    clock.tick(1)
    renderer.report(IterationRecorded(outcome="regressed", at_ms=_ms(clock)))

    result = _frame(renderer, clock)

    assert result == snapshot


# ---------------------------------------------------------------------------
# Compact layout -- one progress row on a short terminal
# ---------------------------------------------------------------------------


def test_frame_when_compact_layout_does_show_single_row():
    _console, clock, renderer = _live(height=10, sample_count=5)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    clock.tick(1)
    renderer.report(
        _pass_started(
            1,
            5,
            variant_count=2,
            label="A",
            at_ms=_ms(clock),
        )
    )

    result = _frame(renderer, clock)

    assert result == "⠋ sampling                                            0% · A · 00:00/--:--"


def test_frame_when_compact_second_variant_starts_does_show_it_with_progress_and_eta():
    _console, clock, renderer = _live(height=10, sample_count=5)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    report_full_pass(renderer, clock, 1, 5, variant_count=2, label="A", duration_s=2)

    renderer.report(_pass_started(1, 5, variant_count=2, label="B", at_ms=_ms(clock)))

    assert _frame(renderer, clock) == (
        "⠴ sampling ━━━━                                      10% · B · 00:02/00:20"
    )


def test_frame_when_compact_last_pass_finished_does_hold_the_clock_with_no_time_left():
    _console, clock, renderer = _live(height=10, sample_count=1)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    _sample_one_round(renderer, clock)
    clock.tick(30)

    result = _frame(renderer, clock)

    assert result == (
        "  sampling ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% · candidate · 00:05/00:05"
    )


def test_frame_when_compact_confirm_started_does_restart_progress_for_confirm():
    _console, clock, renderer = _live(height=10, sample_count=1, metric_count=3)
    renderer.report(PrepareFinished(label="bench", at_ms=0))
    report_full_pass(renderer, clock, 1, 1, variant_count=2, duration_s=5)
    renderer.report(JudgeFinished(primary_delta_pct=-2.5, regressed=("latency",), at_ms=_ms(clock)))

    renderer.report(ConfirmStarted(filtered_metrics=("latency",), at_ms=_ms(clock)))

    assert _frame(renderer, clock) == (
        "⠹ confirming                                            0%  00:00/--:--"
    )


# ---------------------------------------------------------------------------
# Plain mode -- exact timestamped milestone lines
# ---------------------------------------------------------------------------


def test_report_when_plain_mode_does_print_only_milestones_stamped_from_the_run_start():
    console, clock, renderer = iterate_renderer("plain", seq=2, sample_count=1)
    clock.tick(7)
    renderer.report(HookFinished(stage="before", at_ms=_ms(clock)))
    clock.tick(1)
    renderer.report(PrepareStarted(label="baseline", at_ms=_ms(clock)))
    clock.tick(3)

    renderer.report(PrepareFinished(label="baseline", at_ms=_ms(clock)))

    assert console_output(console) == "[00:00:04] prepared baseline (3s)\n"


# ---------------------------------------------------------------------------
# Live wiring -- Live attributes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verbose", "expected_transient"),
    [
        pytest.param(False, True, id="verbose-off"),
        pytest.param(True, False, id="verbose-on"),
    ],
)
def test_iterate_renderer_when_created_does_set_live_transient_from_verbose(
    verbose: bool, expected_transient: bool, monkeypatch: pytest.MonkeyPatch
):
    mounted = record_mounted_lives(monkeypatch)

    _live(verbose=verbose)

    (live,) = mounted
    assert live.transient is expected_transient
