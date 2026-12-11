"""Behavioral tests for ``iterate_session``: measuring one edit of an open session.

Covers when it refuses to measure, what a measured iteration records, the
progress it emits, the elapsed time and missing tree fingerprint the record
carries, the before and after hooks around the measurement, the budget, and the
quantized-readings warning. How the verdicts are judged lives in
``test_gating.py``.

The one boundary these tests mock is sampling, which shells out to the
consumer's bench script; everything downstream of it — verdicts, aggregation,
the record, the report, and the real hook subprocesses — runs for real. The
budget tests lay a real budget file down and freeze the wall clock it is read
against.
Sessions are laid down on disk with the real record builders against a
throwaway repository, so the suite is order-independent and safe under
``pytest-xdist`` / ``pytest-randomly``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from gymrat.adapters.contract import TIME_SUFFIX
from gymrat.config import HooksConfig, StopConfig
from gymrat.errors import GymratError
from gymrat.loop.iterate import IterateOptions, iterate_session
from gymrat.loop.stop_condition import LoopStopError, stop_reason
from gymrat.progress_events import (
    ConfirmSkipped,
    HookFinished,
    HookStarted,
    IterationRecorded,
    JudgeFinished,
    ProgressEvent,
)
from gymrat.session.records import HookRecord
from gymrat.session.store import fold_session, read_session_records
from tests._clock import install_monotonic_clock
from tests._config import resolved_config
from tests._pipeline import QUANTIZED_GAP, QUANTIZED_STEP_NS, is_quantized_warning
from tests.loop.iterate._fixtures import (
    PairedRun,
    as_logged,
    assert_permutation,
    last_iteration_of,
    run_before_each_call,
    stub_improved_samples,
    stub_runs,
    write_iterate_session,
)
from tests.session._budget import install_budget
from tests.session.records._fixtures import (
    baseline_record,
    iteration_record,
    records_of_type,
    settled_history,
)

if TYPE_CHECKING:
    from gymrat.sampling import SamplingOptions
    from gymrat.session.records import SessionLogRecord
    from tests.loop.iterate._fixtures import CollectSamplesRecorder
    from tests.loop.iterate._hooks import HookScripts


# ---------------------------------------------------------------------------
# refusing to measure
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("samples_mock")
async def test_iterate_session_when_last_iteration_unsettled_does_refuse_before_sampling(repo: str):
    write_iterate_session(repo, (iteration_record(seq=1),))

    with pytest.raises(GymratError) as exc:
        await iterate_session(repo, resolved_config())

    assert exc.value.reason == "unsettled"


@pytest.mark.usefixtures("samples_mock")
async def test_iterate_session_when_stop_condition_met_does_refuse_naming_it(repo: str):
    write_iterate_session(repo, settled_history())
    config = resolved_config(stop=StopConfig(max_iterations=1))

    with pytest.raises(LoopStopError) as exc:
        await iterate_session(repo, config)

    expected = stop_reason(config, fold_session(read_session_records(repo)))
    assert exc.value.reason == "stop-condition"
    assert expected is not None
    assert expected in str(exc.value)


# ---------------------------------------------------------------------------
# measuring a settled session
# ---------------------------------------------------------------------------


async def test_iterate_session_when_measuring_does_record_the_paired_iteration_after_last_settled(
    settled: str, samples_mock: CollectSamplesRecorder
):
    result = await iterate_session(settled, resolved_config())

    record = last_iteration_of(settled)
    assert as_logged(result.record) == as_logged(record)
    assert record.seq == 2
    total = record.metrics["total_ms"]
    assert_permutation(total, delta=-10, verdict="improved", confirmed=False)


# ---------------------------------------------------------------------------
# progress events emitted by iterate_session
# ---------------------------------------------------------------------------


async def test_iterate_session_when_improved_does_record_without_confirming(
    settled: str, samples_mock: CollectSamplesRecorder
):
    events: list[ProgressEvent] = []

    result = await iterate_session(
        settled, resolved_config(), options=IterateOptions(on_progress=events.append)
    )

    event_types = {type(e) for e in events}
    assert ConfirmSkipped in event_types
    (judge,) = [e for e in events if isinstance(e, JudgeFinished)]
    assert judge.regressed == ()
    (recorded,) = [e for e in events if isinstance(e, IterationRecorded)]
    assert (recorded.seq, recorded.outcome) == (result.record.seq, "improved")


# ---------------------------------------------------------------------------
# the iteration record carries elapsed milliseconds (duration_ms)
# ---------------------------------------------------------------------------


async def test_iterate_session_when_measuring_does_record_the_elapsed_milliseconds(
    settled: str,
    samples_mock: CollectSamplesRecorder,
    monkeypatch: pytest.MonkeyPatch,
):
    # The clock stands still except where the test moves it: the bench takes 500 ms.
    clock = install_monotonic_clock(monkeypatch)

    async def bench_taking_500_ms(_options: SamplingOptions) -> None:
        clock.tick(500.0)

    run_before_each_call(monkeypatch, samples_mock, bench_taking_500_ms)

    result = await iterate_session(settled, resolved_config())

    assert result.record.duration_ms == 500


# ---------------------------------------------------------------------------
# the iteration record carries the experiment-tree fingerprint (measured_tree)
# ---------------------------------------------------------------------------


async def test_iterate_session_when_experiment_worktree_missing_does_omit_measured_tree_warning_the_sink(
    settled: str,
):
    # The session names an experiment worktree that was never created, so git
    # has no tree there to fingerprint.
    warnings: list[str] = []

    result = await iterate_session(
        settled, resolved_config(), options=IterateOptions(warn=warnings.append)
    )

    assert result.record.measured_tree is None
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# the config declares a command for a stage (hooks)
# ---------------------------------------------------------------------------


def _hook_events(events: list[ProgressEvent]) -> list[tuple[type[HookStarted | HookFinished], str]]:
    """Each hook event's type and stage, in the order they were emitted."""
    return [(type(e), e.stage) for e in events if isinstance(e, (HookStarted, HookFinished))]


def _capturing_payload(hooks: HookScripts, stage: str) -> str:
    """A hook command filing the payload it was handed away where assertions can read it."""
    body = (
        "import sys, pathlib\n"
        "data = sys.stdin.buffer.read()\n"
        f"pathlib.Path({json.dumps(stage + '.json')}).write_bytes(data)\n"
    )
    return hooks.hook_command(body)


def _iteration_fields(experiment_dir: str, stage: str) -> tuple[object, ...]:
    """The iteration-level fields of the payload the ``stage`` hook was handed.

    Args:
        experiment_dir: The experiment worktree the hook wrote its payload into.
        stage: The hook stage whose payload file to read.

    Returns:
        The payload's seq, last iteration, and session iteration count, in that
        order.
    """
    payload = json.loads((Path(experiment_dir) / f"{stage}.json").read_text(encoding="utf-8"))
    return (payload["seq"], payload["last_iteration"], payload["session"]["iteration_count"])


async def test_iterate_session_when_hooks_configured_does_tell_each_which_iteration(
    hooks_setup: tuple[str, str, HookScripts],
):
    repo, experiment_dir, hooks = hooks_setup
    config = resolved_config(
        hooks=HooksConfig(
            before=_capturing_payload(hooks, "before"), after=_capturing_payload(hooks, "after")
        )
    )

    result = await iterate_session(repo, config)

    assert _iteration_fields(experiment_dir, "before") == (
        2,
        as_logged(iteration_record(seq=1)),
        1,
    )
    assert _iteration_fields(experiment_dir, "after") == (2, as_logged(result.record), 2)


async def test_iterate_session_when_before_stage_absent_does_run_nothing_for_it(
    hooks_setup: tuple[str, str, HookScripts],
):
    repo, _experiment_dir, hooks = hooks_setup
    config = resolved_config(hooks=HooksConfig(after=hooks.printing("bye")))
    events: list[ProgressEvent] = []

    await iterate_session(repo, config, options=IterateOptions(on_progress=events.append))

    assert [record.stage for record in records_of_type(repo, HookRecord)] == ["after"]
    assert _hook_events(events) == [(HookStarted, "after"), (HookFinished, "after")]


# ---------------------------------------------------------------------------
# budget refusal: live budget + known estimate > remaining
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("history", "computed"),
    [
        pytest.param(
            settled_history(duration_ms=870_000),
            ("1m 30s", "14m 30s"),
            id="estimate-from-last-iteration",
        ),
        pytest.param(
            (baseline_record(duration_ms=435_000),),
            ("1m 30s", "7m 15s", "14m 30s"),
            id="estimate-from-baseline",
        ),
    ],
)
@pytest.mark.usefixtures("samples_mock")
async def test_iterate_session_when_budget_exceeded_does_refuse_naming_the_estimate(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    history: tuple[SessionLogRecord, ...],
    computed: tuple[str, ...],
):
    write_iterate_session(repo, history)
    install_budget(repo, monkeypatch, deadline_ms=90_000.0, frozen_now_ms=0)

    with pytest.raises(LoopStopError) as exc:
        await iterate_session(repo, resolved_config())

    assert [part for part in computed if part not in str(exc.value)] == []


async def test_iterate_session_when_budget_fits_the_estimate_does_measure(
    repo: str, monkeypatch: pytest.MonkeyPatch, samples_mock: CollectSamplesRecorder
):
    write_iterate_session(repo, settled_history(duration_ms=870_000))
    stub_improved_samples(samples_mock, repo)
    install_budget(repo, monkeypatch, deadline_ms=870_000.0, frozen_now_ms=0)

    result = await iterate_session(repo, resolved_config())

    assert result.record.seq == 2


async def test_iterate_session_when_deadline_passed_does_refuse_naming_zero_time_left_before_sampling(
    repo: str, monkeypatch: pytest.MonkeyPatch, samples_mock: CollectSamplesRecorder
):
    write_iterate_session(repo, settled_history(duration_ms=870_000))
    install_budget(repo, monkeypatch, deadline_ms=90_000.0, frozen_now_ms=100_000)

    with pytest.raises(LoopStopError) as exc:
        await iterate_session(repo, resolved_config())

    assert "14m 30s" in str(exc.value)
    assert re.search(r"(?<!\d)0s", str(exc.value))
    assert samples_mock.call_count == 0


# ---------------------------------------------------------------------------
# adapter warnings: a bench line the adapter cannot read
# ---------------------------------------------------------------------------


def _warnings_about(warnings: list[str], metric: str) -> list[str]:
    return [warning for warning in warnings if warning.startswith(f"warning: {metric}: ")]


async def test_iterate_session_when_time_readings_look_quantized_does_warn_the_sink_once_across_the_confirmation(
    open_repo: str, samples_mock: CollectSamplesRecorder
):
    time_metric = f"bench{TIME_SUFFIX}"
    base = 333.0
    quantized_slower = PairedRun(
        experiment=[{time_metric: base + QUANTIZED_STEP_NS}] * 9
        + [{time_metric: base + 2 * QUANTIZED_STEP_NS}],
        baseline=[{time_metric: base}] * 9 + [{time_metric: base + QUANTIZED_STEP_NS}],
    )
    stub_runs(samples_mock, open_repo, [quantized_slower, quantized_slower])
    warnings: list[str] = []

    await iterate_session(
        open_repo, resolved_config(), options=IterateOptions(warn=warnings.append)
    )

    metric_warnings = _warnings_about(warnings, time_metric)
    assert samples_mock.call_count == 2
    assert [
        is_quantized_warning(warning, time_metric, QUANTIZED_GAP) for warning in metric_warnings
    ] == [True]
