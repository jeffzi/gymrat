"""Tests for the pure iterate checklist reducer.

The reducer owns every state transition the live checklist renders, so these
tests drive it directly: no terminal, no ``Console``, no ``rich`` objects.
Timestamps come from each event's own ``at_ms``, which keeps the transitions
deterministic without a clock.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest

from gymrat.cli.iterate.state import (
    IterateState,
    advance,
    initial_state,
    plain_line,
)
from gymrat.progress_events import (
    ConfirmFinished,
    ConfirmStarted,
    HookFinished,
    HookStarted,
    IterationRecorded,
    JudgeFinished,
    JudgeStarted,
    PrepareFinished,
    PrepareStarted,
)
from tests._imports import loaded_under, modules_imported_by
from tests.cli._progress_helpers import iteration_facts, pass_finished, pass_started

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gymrat.progress_events import ProgressEvent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _state(
    *,
    has_before_hook: bool = False,
    has_after_hook: bool = False,
    checks_cmd: str | None = None,
) -> IterateState:
    return initial_state(
        iteration_facts(
            sample_count=1,
            has_before_hook=has_before_hook,
            has_after_hook=has_after_hook,
            checks_cmd=checks_cmd,
        )
    )


def _apply(state: IterateState, *events: ProgressEvent) -> IterateState:
    for event in events:
        state = advance(state, event)
    return state


# A single round against two variants: the phase total is two passes.
_two_variant_pass_started = functools.partial(pass_started, 1, 1, variant_count=2)
_two_variant_pass_finished = functools.partial(pass_finished, 1, 1, variant_count=2)

_FIRST_PASS_STARTED = _two_variant_pass_started(label="baseline", at_ms=0)
_FIRST_PASS_FINISHED = _two_variant_pass_finished(label="baseline", at_ms=10000)
_LAST_PASS_STARTED = _two_variant_pass_started(label="experiment", at_ms=10000)
_LAST_PASS_FINISHED = _two_variant_pass_finished(label="experiment", at_ms=20000)


# ---------------------------------------------------------------------------
# Reducer shape: pure, no rich
# ---------------------------------------------------------------------------


def test_state_module_when_imported_in_a_fresh_interpreter_does_not_load_rich():
    loaded = modules_imported_by("gymrat.cli.iterate.state")

    assert loaded_under(loaded, "rich") == []


# ---------------------------------------------------------------------------
# Initial rows
# ---------------------------------------------------------------------------


def test_initial_state_when_after_hook_present_does_hint_it_on_the_record_row():
    result = _state(has_after_hook=True)

    assert result.nodes.record.hint


def test_initial_state_when_metric_count_unknown_does_hint_only_the_primary_on_the_judge_row():
    result = initial_state(iteration_facts(metric_count=0))

    assert result.nodes.judge.hint == "geomean primary"


# ---------------------------------------------------------------------------
# Row transitions
# ---------------------------------------------------------------------------


def test_advance_when_before_hook_starts_does_show_a_running_hook_row():
    result = advance(_state(has_before_hook=True), HookStarted(stage="before", at_ms=1000))

    assert result.nodes.before_hook in result.visible_nodes
    assert result.nodes.before_hook.status == "running"


def test_advance_when_before_hook_finished_does_mark_hook_row_done_with_its_elapsed_time():
    state = advance(_state(has_before_hook=True), HookStarted(stage="before", at_ms=1000))

    result = advance(state, HookFinished(stage="before", at_ms=3000))

    assert result.nodes.before_hook.status == "done"
    assert result.nodes.before_hook.elapsed_ms == 2000


def test_advance_when_after_hook_starts_does_leave_the_state_unchanged():
    state = _apply(
        _state(has_before_hook=True, has_after_hook=True),
        HookStarted(stage="before", at_ms=0),
        HookFinished(stage="before", at_ms=2000),
    )

    result = advance(state, HookStarted(stage="after", at_ms=5000))

    assert result == state


def test_advance_when_two_worktrees_prepared_does_sum_their_elapsed_times():
    state = _apply(
        _state(),
        PrepareStarted(label="baseline", at_ms=0),
        PrepareFinished(label="baseline", at_ms=3000),
        PrepareStarted(label="experiment", at_ms=4000),
    )

    result = advance(state, PrepareFinished(label="experiment", at_ms=6000))

    assert result.nodes.prepare.elapsed_ms == 5000


def test_advance_when_judge_finished_after_started_does_time_the_judge_row():
    state = advance(_state(), JudgeStarted(at_ms=1000))

    result = advance(state, JudgeFinished(primary_delta_pct=-1.0, regressed=(), at_ms=5000))

    assert result.nodes.judge.elapsed_ms == 4000


def test_advance_when_confirm_pass_finished_does_count_it_in_the_confirm_phase():
    state = _apply(
        _state(),
        ConfirmStarted(filtered_metrics=None, at_ms=5000),
        _two_variant_pass_started(label="baseline", at_ms=5000, phase="confirm"),
    )

    result = advance(
        state, _two_variant_pass_finished(label="baseline", at_ms=10000, phase="confirm")
    )

    assert result.confirm_phase.eta.completed == 1


def test_advance_when_confirm_finished_does_time_the_confirm_row():
    state = advance(_state(), ConfirmStarted(filtered_metrics=None, at_ms=5000))

    result = advance(state, ConfirmFinished(answer="confirmed", at_ms=20000))

    assert result.nodes.confirm.elapsed_ms == 15000


def test_advance_when_confirm_finished_does_settle_the_judge_alert():
    state = advance(_state(), ConfirmStarted(filtered_metrics=None, at_ms=5000))

    result = advance(state, ConfirmFinished(answer="confirmed", at_ms=20000))

    assert (state.nodes.judge.alert, result.nodes.judge.alert) == (True, False)


def test_advance_when_nothing_regressed_does_drop_the_confirm_row():
    result = advance(_state(), JudgeFinished(primary_delta_pct=-2.0, regressed=(), at_ms=6000))

    assert result.nodes.confirm not in result.visible_nodes


def test_advance_when_confirm_started_unfiltered_does_note_the_full_suite():
    result = advance(_state(), ConfirmStarted(filtered_metrics=None, at_ms=5000))

    assert result.nodes.confirm.note == "full suite"


# ---------------------------------------------------------------------------
# Plain-mode milestone lines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("setup", "event", "expected"),
    [
        pytest.param(
            (_FIRST_PASS_STARTED, _FIRST_PASS_FINISHED, _LAST_PASS_STARTED),
            _LAST_PASS_FINISHED,
            "passes done (20s)",
            id="last-pass-finished",
        ),
        pytest.param(
            (),
            JudgeFinished(primary_delta_pct=None, regressed=(), at_ms=6000),
            "judge — · no gating regression",
            id="judge-finished-missing-delta",
        ),
        pytest.param(
            (),
            JudgeFinished(
                primary_delta_pct=-6.8,
                regressed=("latency", "alloc", "throughput", "parse"),
                at_ms=6000,
            ),
            "judge -6.8% on geomean · 4 regressed: latency, alloc, throughput, …",
            id="judge-finished-more-regressed-than-cap",
        ),
        pytest.param(
            (
                ConfirmStarted(filtered_metrics=None, at_ms=5000),
                _two_variant_pass_started(label="baseline", at_ms=5000, phase="confirm"),
                _two_variant_pass_finished(label="baseline", at_ms=10000, phase="confirm"),
            ),
            ConfirmFinished(answer="confirmed", at_ms=15000),
            "confirm 1/2 · regressions reproduced",
            id="confirm-finished",
        ),
        pytest.param(
            (ConfirmStarted(filtered_metrics=None, at_ms=5000),),
            ConfirmFinished(answer="absent", at_ms=15000),
            "confirm 0/2 · not measured on rerun",
            id="confirm-finished-not-measured",
        ),
        pytest.param(
            (ConfirmStarted(filtered_metrics=None, at_ms=5000),),
            ConfirmFinished(answer="disagreed", at_ms=15000),
            "confirm 0/2 · regressions not reproduced",
            id="confirm-finished-not-reproduced",
        ),
        pytest.param(
            (),
            IterationRecorded(outcome="improved", at_ms=15000),
            "recorded improved suggested",
            id="recorded",
        ),
    ],
)
def test_plain_line_when_milestone_event_does_return_line(
    setup: Sequence[ProgressEvent], event: ProgressEvent, expected: str
):
    before = _apply(_state(), *setup)

    result = plain_line(before, advance(before, event), event)

    assert result == expected


@pytest.mark.parametrize(
    ("setup", "event"),
    [
        pytest.param((_FIRST_PASS_STARTED,), _FIRST_PASS_FINISHED, id="non-final-pass-finished"),
        pytest.param(
            (
                _FIRST_PASS_STARTED,
                _FIRST_PASS_FINISHED,
                _LAST_PASS_STARTED,
                _LAST_PASS_FINISHED,
                _two_variant_pass_started(label="baseline", at_ms=20000, phase="confirm"),
            ),
            _two_variant_pass_finished(label="baseline", at_ms=30000, phase="confirm"),
            id="confirm-pass-finished",
        ),
    ],
)
def test_plain_line_when_non_milestone_event_does_return_none(
    setup: Sequence[ProgressEvent], event: ProgressEvent
):
    before = _apply(_state(), *setup)

    result = plain_line(before, advance(before, event), event)

    assert result is None


def test_plain_line_when_recorded_with_checks_cmd_does_name_the_checks_run_at_keep():
    before = _state(checks_cmd="npm test")
    event = IterationRecorded(outcome="unsettled", at_ms=15000)

    result = plain_line(before, advance(before, event), event)

    assert result is not None
    assert "npm test" in result
