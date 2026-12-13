"""Compare one baseline revision against one or more candidate revisions.

The topology is a star: every candidate is judged against the same baseline
samples and never against another candidate. Reusing one set of baseline samples
is what keeps that affordable, and it is also why the resulting verdicts are
statistically correlated — a baseline round that ran slow inflates every
candidate's delta at once. Each verdict is still sound evidence about its own
candidate; the gap between two candidates' deltas is not a quantity this test
measured.

Variants can share one env or run under several, told apart by name. Several envs are
refused before any command runs when two of them give equal environments, or when one
would run prepare in a directory benched in place.

Rendering is the caller's job. Worktree cleanup and signal handling belong to
:func:`~gymrat.worktree_sweep.run_with_worktrees`.
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import combinations

from gymrat.adapters.registry import get_adapter
from gymrat.config import KindEntry
from gymrat.errors import GymratError
from gymrat.exec import NESTING_DEPTH_ENV
from gymrat.metric_meta import resolve_metric_meta_from_samples
from gymrat.metric_stats import compute_metric_stats
from gymrat.model import MetricVerdict, ResolvedMetricMeta, pair_metric
from gymrat.report.types import (
    CandidateComparison,
    CandidateMetric,
    ComparisonResult,
    MeasuredVariant,
    MetricComparison,
)
from gymrat.sample_balance import require_balanced_samples
from gymrat.sampling import (
    RunOptions,
    VariantSamples,
    VariantSpec,
    WorktreeInfo,
    collect_samples,
    to_context,
)
from gymrat.targets import InPlaceTarget, Target, resolve_target
from gymrat.utils import env_with, own_values, platform_env
from gymrat.verdict import compute_kind_aggregates, compute_verdicts
from gymrat.worktree_sweep import CleanupResult, run_with_worktrees


@dataclass(frozen=True, slots=True, kw_only=True)
class CompareOptions:
    """Caller-facing configuration for a single comparison run.

    One baseline, one or more candidates: every candidate is compared with the
    baseline and never with another candidate.

    Attributes:
        run: The bench, sampling, adapter, and config-override settings of the run.
        baseline: The revision every candidate is judged against.
        candidates: The revisions judged against ``baseline``, reported in order.
        unstable_noise_pct: Noise band width, in percent, above which a metric is
            reported unstable.
    """

    run: RunOptions
    baseline: VariantSpec
    candidates: list[VariantSpec]
    unstable_noise_pct: float


# ---------------------------------------------------------------------------
# Env refusals
# ---------------------------------------------------------------------------


def _command_env(variables: Mapping[str, str]) -> dict[str, str]:
    """The environment commands run under an env see, less the variable gymrat overwrites."""
    env = env_with(variables)
    # Every command's environment has this variable overwritten when it starts, so a
    # value an env gives it never reaches the command.
    env.pop(NESTING_DEPTH_ENV, None)
    return env


def _refuse_equal_envs(specs: Sequence[VariantSpec]) -> None:
    """Refuse two differently named envs that give commands equal environments."""
    envs = [(spec.env, _command_env(spec.env.vars)) for spec in specs if spec.env is not None]
    for (env, environment), (other_env, other_environment) in combinations(envs, 2):
        if env.name == other_env.name or environment != other_environment:
            continue
        message = f"Envs '{env.name}' and '{other_env.name}' give commands equal environments"
        # A variable only one of them declares can leave them equal only when the
        # inherited environment already holds the declared value.
        one_sided = platform_env(env.vars).keys() ^ platform_env(other_env.vars).keys()
        held = sorted(one_sided - {NESTING_DEPTH_ENV})
        if held:
            message += f": the inherited environment already holds {', '.join(held)}"
        raise GymratError(
            message,
            hint="give them different values for a variable the bench command reads",
        )


def _refuse_in_place_prepare(variants: Sequence[tuple[VariantSpec, Target]]) -> None:
    """Refuse several envs where a prepare benched in place could overwrite another's setup."""
    if len({None if spec.env is None else spec.env.name for spec, _ in variants}) == 1:
        return
    for spec, target in variants:
        if spec.env is not None and isinstance(target, InPlaceTarget):
            message = (
                f"Env '{spec.env.name}' cannot run prepare in '{target.dir}': "
                "envs benched in place could overwrite each other's setup"
            )
            raise GymratError(
                message,
                hint=(
                    "pass HEAD as the target to give each env its own worktree; "
                    "HEAD leaves out uncommitted edits"
                ),
            )


# ---------------------------------------------------------------------------
# Measurement and result assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateMeasurement:
    """One candidate's samples and the verdicts they earned against the baseline.

    Attributes:
        variant: The candidate's label, env and versions.
        samples: Per-round metric samples collected for the candidate.
        verdicts: The candidate's verdicts keyed by metric name.
    """

    variant: MeasuredVariant
    samples: list[dict[str, float]]
    verdicts: dict[str, MetricVerdict]


@dataclass(frozen=True, slots=True)
class ComparisonMeasurement:
    """Everything the measurement phase produces that the report is built from.

    Bundling these lets the whole set outlive the phase, so the report can be
    assembled after worktree cleanup has already run.

    Attributes:
        baseline: The baseline's label, env and versions.
        baseline_samples: Per-round metric samples collected for the baseline.
        candidates: Measured candidates, each with its own verdicts.
        metric_meta: Resolved metric metadata keyed by metric name.
    """

    baseline: MeasuredVariant
    baseline_samples: list[dict[str, float]]
    candidates: list[CandidateMeasurement]
    metric_meta: dict[str, ResolvedMetricMeta]


def _baseline_paired_values(
    baseline_samples: list[dict[str, float]],
    candidate_sample_sets: list[list[dict[str, float]]],
    metric_name: str,
) -> list[float]:
    """The baseline's values for a metric, restricted to candidate-paired rounds.

    A round counts only when at least one candidate also reported the metric at
    the same index — the same rounds a verdict's delta can be drawn from for at
    least one candidate. A baseline-only metric has no verdict to stay consistent
    with, so its displayed median is the baseline's own.

    Args:
        baseline_samples: The baseline's per-round samples.
        candidate_sample_sets: Each candidate's per-round samples.
        metric_name: The metric whose values to collect.

    Returns:
        The baseline float values paired with at least one candidate, or all
        baseline values when no candidate reported the metric.
    """
    paired = [
        sample[metric_name]
        for index, sample in enumerate(baseline_samples)
        if metric_name in sample
        and any(
            index < len(samples) and metric_name in samples[index]
            for samples in candidate_sample_sets
        )
    ]
    return paired or own_values(baseline_samples, metric_name)


def _variant_figures(
    metric_name: str, values: Sequence[float]
) -> tuple[float | None, float | None]:
    """A variant's median and spread, both ``None`` when it never reported the metric."""
    if not values:
        return None, None
    stats = compute_metric_stats(metric_name, values)
    return stats.median, stats.spread


def build_comparison_result(
    measurement: ComparisonMeasurement,
    cleanup: CleanupResult,
    *,
    samples: int,
    adapter: str,
    config_kinds: dict[str, KindEntry] | None,
) -> ComparisonResult:
    """Build a comparison result from measured candidates and a cleanup outcome.

    Args:
        measurement: The baseline samples, the measured candidates, and the
            resolved metric metadata.
        cleanup: Outcome of the worktree cleanup, reported as given; zeroed when the
            caller judges without sweeping its worktrees, as a loop iteration does.
        samples: Number of samples requested per variant.
        adapter: Name of the adapter used to parse bench output.
        config_kinds: Kind entries from the config, or ``None`` when not set.

    Returns:
        The assembled :class:`ComparisonResult` with per-metric baselines,
        candidate verdicts, each variant's env and versions, and worktree
        cleanup status.
    """
    baseline_samples = measurement.baseline_samples
    candidates = measurement.candidates
    candidate_sample_sets = [c.samples for c in candidates]

    metrics: dict[str, MetricComparison] = {}
    for metric_name, meta in measurement.metric_meta.items():
        baseline_median, baseline_spread = _variant_figures(
            metric_name,
            _baseline_paired_values(baseline_samples, candidate_sample_sets, metric_name),
        )
        candidate_metrics: list[CandidateMetric] = []
        for candidate in candidates:
            paired = pair_metric(baseline_samples, candidate.samples, metric_name).right
            median, spread = _variant_figures(
                metric_name, paired or own_values(candidate.samples, metric_name)
            )
            candidate_metrics.append(
                CandidateMetric(
                    median=median,
                    spread=spread,
                    verdict=candidate.verdicts.get(metric_name),
                )
            )
        metrics[metric_name] = MetricComparison(
            baseline_median=baseline_median,
            baseline_spread=baseline_spread,
            candidates=tuple(candidate_metrics),
            meta=meta,
        )

    return ComparisonResult(
        baseline=measurement.baseline,
        candidates=tuple(
            CandidateComparison(
                variant=c.variant,
                kinds=tuple(compute_kind_aggregates(c.verdicts, measurement.metric_meta)),
            )
            for c in candidates
        ),
        samples=samples,
        adapter=adapter,
        metrics=metrics,
        cleanup=cleanup,
        config_kinds=config_kinds,
    )


def _measured_variant(collected: VariantSamples) -> MeasuredVariant:
    return MeasuredVariant(
        label=collected.ctx.label, env=collected.ctx.env, versions=collected.versions
    )


async def _compare_phase(
    options: CompareOptions,
    repo_dir: str,
    worktrees: list[WorktreeInfo],
    abort: asyncio.Event,
) -> ComparisonMeasurement:
    run = options.run
    adapter = get_adapter(run.adapter)

    baseline_target = resolve_target(options.baseline.target, repo_dir)
    candidate_targets = [
        (spec, resolve_target(spec.target, repo_dir)) for spec in options.candidates
    ]

    if run.sampling.prepare is not None:
        _refuse_in_place_prepare([(options.baseline, baseline_target), *candidate_targets])

    baseline_context = to_context(
        options.baseline, baseline_target, repo_dir, worktrees, "baseline"
    )
    candidate_contexts = [
        to_context(spec, target, repo_dir, worktrees, "candidate")
        for spec, target in candidate_targets
    ]

    baseline, *candidates = await collect_samples(
        adapter,
        [baseline_context, *candidate_contexts],
        run.sampling,
        abort,
    )

    metric_meta = resolve_metric_meta_from_samples(
        [baseline, *candidates],
        run.config_metrics,
        run.config_kinds,
        warn=run.sampling.warn,
    )

    return ComparisonMeasurement(
        baseline=_measured_variant(baseline),
        baseline_samples=baseline.samples,
        candidates=[
            CandidateMeasurement(
                variant=_measured_variant(candidate),
                samples=candidate.samples,
                verdicts=compute_verdicts(
                    baseline.samples,
                    candidate.samples,
                    metric_meta,
                    unstable_noise_pct=options.unstable_noise_pct,
                    warn=run.sampling.warn,
                ),
            )
            for candidate in candidates
        ],
        metric_meta=metric_meta,
    )


async def compare(options: CompareOptions) -> ComparisonResult:
    """Compare one baseline revision against one or more candidate revisions.

    Resolves every variant's target, runs the bench round-robin across
    all of them, parses each run with the configured adapter, and computes each
    candidate's verdicts against the shared baseline.

    Args:
        options: Fully resolved comparison options, including baseline and
            candidate variants, sampling settings, and the adapter to use.

    Returns:
        The :class:`ComparisonResult` containing every candidate's verdicts
        against the shared baseline.

    Raises:
        GymratError: When the sample count cannot balance the variants' run order
            or two envs give commands equal environments (both refused before
            any worktree is created), prepare would run under one of several
            envs in a directory benched in place, the adapter is unknown, or a
            target is neither a directory nor a resolvable ref.
        CommandError: When a prepare or bench command times out or exits
            non-zero, or a bench run's stdout overran the capture cap.
        AdapterError: When a bench run's output yields no usable metric or an
            unacceptable metric name.
    """
    run = options.run
    require_balanced_samples(run.sampling.samples, 1 + len(options.candidates))
    _refuse_equal_envs([options.baseline, *options.candidates])
    return await run_with_worktrees(
        partial(_compare_phase, options),
        partial(
            build_comparison_result,
            samples=run.sampling.samples,
            adapter=run.adapter,
            config_kinds=run.config_kinds,
        ),
    )
