"""Measure one revision or directory, and build a baseline record from a measurement.

:func:`measure` mirrors :func:`~gymrat.compare.compare`'s worktree and signal
discipline for a single variant: its target is resolved (a ref into a throwaway
worktree, a directory benched where it sits), ``prepare`` runs once, ``bench``
runs ``samples`` times, and the adapter turns each run's stdout into metrics.
Worktree cleanup and signal handling belong to
:func:`~gymrat.worktree_sweep.run_with_worktrees`.

:func:`measure_baseline` keeps the loop layer free of CLI imports: callers wire
the progress reporter and config resolution themselves, hand in a ``RunOptions``,
and get back both the measurement result and a ready-to-append baseline record.
Nothing is written to disk beyond the worktree: appending to the session log is
the caller's responsibility, so a measurement without ``--record`` never touches
the log.
"""

import asyncio
from dataclasses import dataclass
from functools import partial

from gymrat import utils
from gymrat.adapters.registry import get_adapter
from gymrat.metric_meta import resolve_metric_meta_from_samples
from gymrat.metric_stats import compute_metric_stats
from gymrat.model import ResolvedMetricMeta
from gymrat.report.types import MeasurementResult, MetricMeasurement
from gymrat.sampling import RunOptions, VariantSpec, WorktreeInfo, collect_samples, to_context
from gymrat.session.records import BaselineRecord
from gymrat.targets import resolve_target
from gymrat.utils import own_values
from gymrat.worktree_sweep import CleanupResult, run_with_worktrees


@dataclass(frozen=True, slots=True)
class _Measurement:
    """Everything the measurement phase produced that the result is built from.

    Bundling these lets the whole set outlive the phase, so the result can be
    assembled after worktree cleanup has already run.
    """

    label: str
    samples: list[dict[str, float]]
    metric_meta: dict[str, ResolvedMetricMeta]


async def _measure_phase(
    run: RunOptions,
    spec: VariantSpec,
    repo_dir: str,
    worktrees: list[WorktreeInfo],
    abort: asyncio.Event,
) -> _Measurement:
    """Resolve the variant's target, sample it, and resolve its metric metadata."""
    adapter = get_adapter(run.adapter)
    target = resolve_target(spec.target, repo_dir)

    ctx = to_context(spec, target, repo_dir, worktrees)

    (collected,) = await collect_samples(adapter, [ctx], run.sampling, abort)

    return _Measurement(
        label=ctx.label,
        samples=collected.samples,
        metric_meta=resolve_metric_meta_from_samples(
            [collected],
            run.config_metrics,
            run.config_kinds,
            warn=run.sampling.warn,
        ),
    )


def _build_measurement_result(
    measurement: _Measurement,
    cleanup: CleanupResult,
    *,
    run: RunOptions,
) -> MeasurementResult:
    """Assemble the rendered result from the measurement and the cleanup outcome."""
    metrics: dict[str, MetricMeasurement] = {}
    for metric_name, meta in measurement.metric_meta.items():
        stats = compute_metric_stats(metric_name, own_values(measurement.samples, metric_name))
        metrics[metric_name] = MetricMeasurement(
            median=stats.median, spread=stats.spread, meta=meta
        )

    return MeasurementResult(
        label=measurement.label,
        samples=run.sampling.samples,
        adapter=run.adapter,
        metrics=metrics,
        rounds=tuple(measurement.samples),
        cleanup=cleanup,
        config_kinds=run.config_kinds,
    )


async def measure(*, run: RunOptions, variant: VariantSpec) -> MeasurementResult:
    """Measure one revision or directory.

    Resolves the variant's target, runs the bench ``samples`` times,
    and parses each run with the configured adapter. No verdicts are computed and
    nothing is recorded — that is the caller's job.

    One variant, no baseline: nothing is judged, so there is no noise band to set
    and no verdict to gate on.

    Args:
        run: The bench, sampling, adapter, and config-override settings of the run.
        variant: The revision or directory to measure.

    Returns:
        The assembled measurement, ready for a renderer.

    Raises:
        GymratError: When the adapter is unknown or the target is neither a
            directory nor a resolvable ref. When the worktree cleanup also
            failed, the message carries its diagnostics.
        CommandError: When a prepare or bench command times out or exits
            non-zero, or a bench run's stdout overran the capture cap.
        AdapterError: When a bench run's output yields no usable metric or an
            unacceptable metric name.
    """
    return await run_with_worktrees(
        partial(_measure_phase, run, variant),
        partial(_build_measurement_result, run=run),
    )


async def measure_baseline(
    variant: VariantSpec,
    run_options: RunOptions,
) -> tuple[MeasurementResult, BaselineRecord]:
    """Measure ``variant`` once and return the result with a baseline record.

    Args:
        variant: The revision or directory to measure.
        run_options: Bench command, adapter, sample count, and config overrides.

    Returns:
        A ``(result, record)`` pair. The record carries the measurement's label,
        every round it collected, and the wall-clock duration of the engine call.
        Nothing is appended to a session log.

    Raises:
        GymratError: When the adapter is unknown or the target is neither a
            directory nor a resolvable ref. When the worktree cleanup also
            failed, the message carries its diagnostics.
        CommandError: When a prepare or bench command times out or exits
            non-zero, or a bench run's stdout overran the capture cap.
        AdapterError: When a bench run's output yields no usable metric or an
            unacceptable metric name.
    """
    start = utils.monotonic_ms()
    result = await measure(run=run_options, variant=variant)
    duration_ms = int(utils.monotonic_ms() - start)

    record = BaselineRecord(
        type="baseline",
        at=utils.now_ns(),
        label=result.label,
        samples=tuple(result.rounds),
        duration_ms=duration_ms,
    )
    return result, record
