"""How ``iterate_session`` judges an edit, and ``derive_outcome`` beneath it.

Covers gating and the confirmation rerun (including how its bench command is
scoped and how metric names are shell-quoted into it), metrics whose delta is
undefined, the primary and what it reads when there is no change, whether the
judged primary reaches a configured target, and the outcome the verdicts add up
to.

The one boundary these tests mock is the bench process; everything around it —
sampling, verdicts, the confirmation rerun, aggregation, the record, the report —
runs against a throwaway repository. The suite is order-independent and safe under
``pytest-xdist`` / ``pytest-randomly``.
"""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from gymrat.config import MetricEntry, ResolvedConfig, StopConfig
from gymrat.loop.iterate import IterateOptions, derive_outcome, iterate_session
from gymrat.loop.judge import scoped_bench
from gymrat.progress_events import (
    ConfirmFinished,
    ConfirmStarted,
    JudgeFinished,
    JudgeStarted,
    PassFinished,
    PassStarted,
    ProgressEvent,
)
from gymrat.report.loop import (
    GeomeanPrimary,
    MetricPrimary,
    RerunConfirmation,
    format_verdict_block,
)
from gymrat.session.records import (
    Confirm,
    IterationPrimary,
    PairedSamples,
)
from tests._config import resolved_config
from tests.loop.iterate._fixtures import (
    BASELINE_BYTES,
    BASELINE_MS,
    COMMANDS_PER_RUN,
    FILTER,
    PairedRun,
    assert_metric_verdict,
    baseline_rounds,
    improved_rounds,
    regressed_rounds,
    regressed_run,
    rounds,
    scaled,
    stub_runs,
    stub_samples,
    trimmed_report_lines,
)
from tests.report._assertions import render_plain
from tests.report._comparisons import permutation_metric

if TYPE_CHECKING:
    from pathlib import Path

    from gymrat.model import Direction
    from gymrat.report.loop import LoopPrimary
    from gymrat.report.types import MetricComparison, MetricComparisons
    from gymrat.session.schema import Outcome
    from tests.loop.iterate._fixtures import FakeBench


def _filtered_rounds(name: str, values: list[float]) -> list[dict[str, float]]:
    """Rounds reporting ``name`` alone, the shape a bench filtered to that metric reports."""
    return [{name: value} for value in values]


def _total_ms_gating_config() -> ResolvedConfig:
    """A config reran through the filter with ``alloc_bytes`` excused from gating."""
    return resolved_config(filter=FILTER, metrics={"alloc_bytes": MetricEntry(gating=False)})


# ---------------------------------------------------------------------------
# a gating metric comes back regressed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filter_template", "filtered_metrics"),
    [
        pytest.param(FILTER, ("total_ms", "alloc_bytes"), id="through-the-filter"),
        pytest.param(None, None, id="whole-bench-without-a-filter"),
    ],
)
async def test_iterate_session_when_gating_regression_does_confirm_it_on_a_rerun(
    open_repo: str,
    fake_bench: FakeBench,
    filter_template: str | None,
    filtered_metrics: tuple[str, ...] | None,
):
    stub_runs(fake_bench, open_repo, [regressed_run(), regressed_run()])
    events: list[ProgressEvent] = []

    result = await iterate_session(
        open_repo,
        resolved_config(filter=filter_template),
        options=IterateOptions(on_progress=events.append),
    )

    assert [set(e.regressed) for e in events if isinstance(e, JudgeFinished)] == [
        {"total_ms", "alloc_bytes"}
    ]
    assert [e.filtered_metrics for e in events if isinstance(e, ConfirmStarted)] == [
        filtered_metrics
    ]
    assert [e.answer for e in events if isinstance(e, ConfirmFinished)] == ["confirmed"]
    assert [type(e) for e in events].count(JudgeStarted) == 1
    assert [
        type(e)
        for e in events
        if isinstance(e, (PassStarted, PassFinished)) and e.phase == "confirm"
    ] == [PassStarted, PassFinished] * COMMANDS_PER_RUN
    assert result.record.confirm == Confirm(
        ran=True,
        filtered=("total_ms", "alloc_bytes"),
        samples=PairedSamples(
            experiment=tuple(regressed_rounds()), baseline=tuple(baseline_rounds())
        ),
    )
    assert_metric_verdict(
        result.record.metrics["total_ms"], delta=10, verdict="regressed", confirmed=True
    )


async def test_iterate_session_when_rerun_disagrees_does_demote_to_no_signal(
    open_repo: str, fake_bench: FakeBench
):
    stub_runs(
        fake_bench,
        open_repo,
        [
            regressed_run(),
            PairedRun(
                _filtered_rounds("total_ms", scaled(BASELINE_MS, 0.9)),
                _filtered_rounds("total_ms", BASELINE_MS),
            ),
        ],
    )
    resolved = _total_ms_gating_config()

    result = await iterate_session(open_repo, resolved)

    assert_metric_verdict(
        result.record.metrics["total_ms"], delta=10, verdict="no-signal", confirmed=False
    )
    assert result.record.primary.delta_pct == pytest.approx(10, abs=1e-6)
    assert result.record.outcome == "no-signal"


@pytest.mark.parametrize(
    ("rerun", "answer"),
    [
        pytest.param(
            PairedRun(
                _filtered_rounds("total_ms", scaled(BASELINE_MS, 1.2)),
                _filtered_rounds("total_ms", BASELINE_MS),
            ),
            "confirmed",
            id="one-confirmed-one-absent",
        ),
        pytest.param(
            PairedRun(
                _filtered_rounds("total_ms", scaled(BASELINE_MS, 0.9)),
                _filtered_rounds("total_ms", BASELINE_MS),
            ),
            "absent",
            id="one-disagreed-one-absent",
        ),
        pytest.param(
            PairedRun(improved_rounds(), baseline_rounds()), "disagreed", id="all-disagreed"
        ),
    ],
)
async def test_iterate_session_when_rerun_finishes_does_report_its_overall_answer(
    open_repo: str, fake_bench: FakeBench, rerun: PairedRun, answer: str
):
    stub_runs(fake_bench, open_repo, [regressed_run(), rerun])
    events: list[ProgressEvent] = []

    await iterate_session(
        open_repo,
        resolved_config(filter=FILTER),
        options=IterateOptions(on_progress=events.append),
    )

    assert [e.answer for e in events if isinstance(e, ConfirmFinished)] == [answer]


# ---------------------------------------------------------------------------
# the rerun never measures some or all of the regressed metrics
# ---------------------------------------------------------------------------


def _rerun_lines(*reruns: RerunConfirmation) -> list[str]:
    """The plain rerun lines the verdict block opens with for ``reruns``, in order."""
    block = format_verdict_block(
        outcome="regressed", primary=GeomeanPrimary(None), next_step="", reruns=reruns
    )
    return trimmed_report_lines(render_plain(*block[: len(reruns)]))


async def test_iterate_session_when_rerun_skips_a_metric_does_keep_it_regressed_as_absent(
    open_repo: str, fake_bench: FakeBench
):
    rerun = PairedRun(
        experiment=_filtered_rounds("total_ms", scaled(BASELINE_MS, 1.2)),
        baseline=_filtered_rounds("total_ms", BASELINE_MS),
    )
    absent = ("alloc_bytes",)
    rerun_lines = _rerun_lines(
        RerunConfirmation("total_ms", "confirmed"),
        RerunConfirmation("alloc_bytes", "absent"),
    )
    stub_runs(fake_bench, open_repo, [regressed_run(), rerun])
    expected_confirm = Confirm(
        ran=True,
        filtered=("total_ms", "alloc_bytes"),
        samples=PairedSamples(experiment=tuple(rerun.experiment), baseline=tuple(rerun.baseline)),
        absent=absent,
    )

    result = await iterate_session(open_repo, resolved_config(filter=FILTER))

    assert result.record.confirm == expected_confirm
    assert result.record.samples == PairedSamples(
        experiment=tuple(regressed_rounds()), baseline=tuple(baseline_rounds())
    )
    assert {name: metric.verdict for name, metric in result.record.metrics.items()} == {
        "total_ms": "regressed",
        "alloc_bytes": "regressed",
    }
    assert result.record.metrics["alloc_bytes"].confirmed is False
    assert [
        line for line in trimmed_report_lines(result.report) if line.endswith("on rerun")
    ] == rerun_lines


# ---------------------------------------------------------------------------
# a regressed metric a rerun cannot inform
# ---------------------------------------------------------------------------


async def test_iterate_session_when_only_exact_gating_metrics_regress_does_gate_on_the_first_run_alone(
    open_repo: str, fake_bench: FakeBench
):
    stub_samples(fake_bench, open_repo, regressed_rounds(), baseline_rounds())
    resolved = resolved_config(
        metrics={"total_ms": MetricEntry(exact=True), "alloc_bytes": MetricEntry(gating=False)}
    )
    events: list[ProgressEvent] = []

    result = await iterate_session(
        open_repo, resolved, options=IterateOptions(on_progress=events.append)
    )

    assert len(fake_bench.commands) == COMMANDS_PER_RUN
    assert [e.regressed for e in events if isinstance(e, JudgeFinished)] == [("total_ms",)]
    assert result.record.outcome == "regressed"


async def test_iterate_session_when_a_non_exact_gating_metric_regresses_does_rerun_it_alone(
    open_repo: str, fake_bench: FakeBench
):
    stub_runs(
        fake_bench,
        open_repo,
        [
            regressed_run(),
            PairedRun(
                _filtered_rounds("alloc_bytes", scaled(BASELINE_BYTES, 1.2)),
                _filtered_rounds("alloc_bytes", BASELINE_BYTES),
            ),
        ],
    )
    resolved = resolved_config(filter=FILTER, metrics={"total_ms": MetricEntry(exact=True)})

    await iterate_session(open_repo, resolved)

    assert (
        fake_bench.commands[COMMANDS_PER_RUN:]
        == ["npm run bench -- --filter alloc_bytes"] * COMMANDS_PER_RUN
    )


# ---------------------------------------------------------------------------
# a metric's delta ratio is undefined: zero baseline
# ---------------------------------------------------------------------------


async def test_iterate_session_when_primary_delta_undefined_does_record_no_signal_with_only_that_delta_null(
    open_repo: str, fake_bench: FakeBench
):
    zero_total_ms_baseline = rounds([0.0 for _ in BASELINE_MS], BASELINE_BYTES)
    stub_samples(fake_bench, open_repo, improved_rounds(), zero_total_ms_baseline)

    result = await iterate_session(open_repo, resolved_config(primary="total_ms"))

    assert result.record.metrics["total_ms"].delta_pct is None
    assert result.record.metrics["alloc_bytes"].delta_pct == pytest.approx(-20, abs=1e-6)
    assert result.record.primary == IterationPrimary(kind="metric", name="total_ms", delta_pct=None)
    assert result.record.outcome == "no-signal"


# ---------------------------------------------------------------------------
# the primary has no change to read: never reported, no qualifying input, or flat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("run", "config", "primary"),
    [
        pytest.param(
            PairedRun(improved_rounds(), baseline_rounds()),
            resolved_config(primary="startup_ms"),
            IterationPrimary(kind="metric", name="startup_ms", delta_pct=None),
            id="named-primary-never-reported",
        ),
        pytest.param(
            PairedRun(improved_rounds(), baseline_rounds()),
            resolved_config(
                metrics={
                    "total_ms": MetricEntry(gating=False),
                    "alloc_bytes": MetricEntry(gating=False),
                }
            ),
            IterationPrimary(kind="geomean", delta_pct=None),
            id="geomean-over-only-non-gating-metrics",
        ),
        pytest.param(
            PairedRun(baseline_rounds(), baseline_rounds()),
            resolved_config(primary="total_ms"),
            IterationPrimary(kind="metric", name="total_ms", delta_pct=0),
            id="named-primary-flat-reads-zero",
        ),
    ],
)
async def test_iterate_session_when_primary_has_no_change_to_read_does_record_no_signal(
    open_repo: str,
    fake_bench: FakeBench,
    run: PairedRun,
    config: ResolvedConfig,
    *,
    primary: IterationPrimary,
):
    stub_samples(fake_bench, open_repo, run.experiment, run.baseline)

    result = await iterate_session(open_repo, config)

    assert result.record.primary == primary
    assert result.record.outcome == "no-signal"


# ---------------------------------------------------------------------------
# a configured target: whether the judged primary reached it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "reached"),
    [
        pytest.param(
            resolved_config(primary="total_ms", stop=StopConfig(target_value=85)),
            False,
            id="target-ahead",
        ),
        pytest.param(
            resolved_config(primary="total_ms", stop=StopConfig(target_value=95)),
            True,
            id="target-met",
        ),
        pytest.param(
            resolved_config(
                primary="total_ms",
                stop=StopConfig(target_value=85),
                metrics={"total_ms": MetricEntry(direction="higher")},
            ),
            True,
            id="higher-is-better-reads-the-other-side",
        ),
    ],
)
async def test_iterate_session_when_target_configured_does_record_whether_the_judged_primary_reached_it(
    open_repo: str,
    fake_bench: FakeBench,
    config: ResolvedConfig,
    *,
    reached: bool,
):
    stub_samples(fake_bench, open_repo, improved_rounds(), baseline_rounds())

    result = await iterate_session(open_repo, config)

    assert result.record.target_reached is reached


async def test_iterate_session_when_experiment_stops_reporting_the_targeted_primary_does_not_reach_the_target(
    open_repo: str, fake_bench: FakeBench
):
    experiment = [
        {name: value for name, value in sample.items() if name != "total_ms"}
        for sample in improved_rounds()
    ]
    stub_samples(fake_bench, open_repo, experiment, baseline_rounds())
    config = resolved_config(primary="total_ms", stop=StopConfig(target_value=95))

    result = await iterate_session(open_repo, config)

    assert result.record.target_reached is False


# ---------------------------------------------------------------------------
# the rerun's bench command: scoping and shell quoting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filter_template", "names", "expected"),
    [
        pytest.param(
            FILTER,
            ("total_ms", "alloc_bytes"),
            "npm run bench -- --filter total_ms alloc_bytes",
            id="names-through-the-filter",
        ),
        pytest.param(FILTER, (), "npm run bench", id="no-names"),
        pytest.param(None, ("total_ms",), "npm run bench", id="no-filter"),
    ],
)
def test_scoped_bench_when_names_and_filter_vary_does_scope_only_with_both(
    filter_template: str | None, names: tuple[str, ...], expected: str
):
    config = resolved_config(filter=filter_template)

    command = scoped_bench(config, names)

    assert command == expected


# The filter command reaches a POSIX shell, which is what decides where one
# argument ends and the next begins.
_ARGS_SCRIPT = '#!/bin/sh\nfor arg in "$@"; do\n  echo "$arg"\ndone\n'
_ARGS_FILTER = "sh args.sh {names}"


def _shell_args(directory: str, command: str) -> list[str]:
    """The arguments a POSIX shell hands the stand-in bench when it runs ``command``.

    The rerun's bench string is handed to a shell verbatim, so running it through
    one is the only assertion that speaks to what the bench is really given — a
    string comparison would pass for a command the shell refuses outright.

    Args:
        directory: The directory the shell runs in.
        command: The bench command string to hand the shell.

    Returns:
        Each non-empty line the stand-in bench printed, one per argument.
    """
    printed = subprocess.run(  # noqa: S603 -- argv is a fixed shell plus a test-built command
        ["sh", "-c", command],  # noqa: S607 -- the POSIX shell is resolved from PATH on purpose
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line for line in printed.split("\n") if line]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell argument splitting only")
def test_scoped_bench_when_metric_name_needs_quoting_does_pass_it_as_one_argument(
    tmp_path: Path,
):
    name = "sort(n=1000)/time"
    (tmp_path / "args.sh").write_text(_ARGS_SCRIPT, encoding="utf-8")

    command = scoped_bench(resolved_config(filter=_ARGS_FILTER), (name, "total_ms"))

    assert _shell_args(str(tmp_path), command) == [name, "total_ms"]


def test_scoped_bench_when_win32_and_name_has_spaces_does_double_quote_it(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(sys, "platform", "win32")

    command = scoped_bench(resolved_config(filter=FILTER), ("decode large payload", "total_ms"))

    assert '"decode large payload"' in command


@pytest.mark.parametrize(
    ("name", "quoted"),
    [
        pytest.param("decode\tlarge", '"decode\tlarge"', id="tab"),
        pytest.param("decode&large", '"decode&large"', id="ampersand"),
        pytest.param("decode|large", '"decode|large"', id="pipe"),
        pytest.param("decode<large", '"decode<large"', id="less-than"),
        pytest.param("decode>large", '"decode>large"', id="greater-than"),
        pytest.param("decode^large", '"decode^large"', id="caret"),
        pytest.param("decode%large", '"decode%large"', id="percent"),
        pytest.param("decode!large", '"decode!large"', id="exclamation"),
        pytest.param("decode(large", '"decode(large"', id="opening-parenthesis"),
        pytest.param("decode)large", '"decode)large"', id="closing-parenthesis"),
        pytest.param("decode=large", '"decode=large"', id="equals"),
        pytest.param('decode"large', r'"decode\"large"', id="double-quote"),
        pytest.param("decode&large\\", r'"decode&large\\"', id="trailing-backslash"),
    ],
)
def test_scoped_bench_when_win32_and_name_holds_a_cmd_character_does_double_quote_only_that_name(
    monkeypatch: pytest.MonkeyPatch, name: str, quoted: str
):
    monkeypatch.setattr(sys, "platform", "win32")

    command = scoped_bench(resolved_config(filter=FILTER), (name, "total_ms"))

    assert command == f"npm run bench -- --filter {quoted} total_ms"


# ---------------------------------------------------------------------------
# derive_outcome
# ---------------------------------------------------------------------------


def _directed_metric(direction: Direction, *, gating: bool = True) -> MetricComparison:
    """A metric judged in ``direction`` with no signal of its own."""
    return permutation_metric(verdict="no-signal", delta=0, direction=direction, gating=gating)


def _regressed_metrics(*, gating: bool) -> MetricComparisons:
    """A run whose single metric regressed, gating or not."""
    return {"decode/time": permutation_metric(verdict="regressed", delta=4, gating=gating)}


def _outcome_of(metrics: MetricComparisons, primary: LoopPrimary) -> Outcome:
    """The outcome ``metrics`` add up to, read off each metric's experiment verdict."""
    verdicts = {
        name: candidate.verdict
        for name, metric in metrics.items()
        for candidate in metric.candidates[:1]
        if candidate.verdict is not None
    }
    metric_meta = {name: metric.meta for name, metric in metrics.items()}
    return derive_outcome(verdicts, metric_meta, primary)


@pytest.mark.parametrize(
    ("gating", "expected"),
    [
        pytest.param(True, "regressed", id="gating-regression-overrides-the-primary"),
        pytest.param(False, "improved", id="non-gating-regression-left-out"),
    ],
)
def test_derive_outcome_when_a_metric_regressed_does_count_it_only_when_gating(
    *, gating: bool, expected: str
):
    outcome = _outcome_of(_regressed_metrics(gating=gating), GeomeanPrimary(-9))

    assert outcome == expected


@pytest.mark.parametrize(
    ("primary", "expected"),
    [
        pytest.param(MetricPrimary("higher/time", 3), "improved", id="higher-positive-improves"),
        pytest.param(MetricPrimary("absent/time", -30), "no-signal", id="primary-never-measured"),
    ],
)
def test_derive_outcome_when_no_gating_regression_does_read_the_primary(
    primary: LoopPrimary, expected: str
):
    metrics: MetricComparisons = {
        "lower/time": _directed_metric("lower"),
        "higher/time": _directed_metric("higher"),
    }

    outcome = _outcome_of(metrics, primary)

    assert outcome == expected
