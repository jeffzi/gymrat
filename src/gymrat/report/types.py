"""Rendering input contracts for the report package.

These frozen dataclasses are the shape a renderer draws from. A comparison run
produces a :class:`ComparisonResult`; a single-target run a
:class:`MeasurementResult`. Both carry the worktree cleanup outcome the run
managed and the ``kinds`` section of the config it resolved, so a renderer can
name where a gating decision was made rather than guess.

Field names are snake_case here; the JSON keys the report serializes to are a
serializer's concern, not this contract's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gymrat.config import KindEntry
    from gymrat.model import MetricVerdict, ResolvedMetricMeta
    from gymrat.sampling import Env
    from gymrat.verdict import KindAggregate
    from gymrat.worktree_sweep import CleanupResult


@dataclass(frozen=True, slots=True)
class CandidateMetric:
    """One candidate's figures for a metric, and the verdict it earned against the baseline.

    Attributes:
        median: The candidate's median measurement, or ``None`` when the
            candidate never reported this metric.
        spread: The half-range around the median, or ``None`` when a lone sample
            left no run-to-run jitter to report.
        verdict: The verdict the candidate earned against the baseline, or
            ``None`` when there was nothing to compare.
    """

    median: float | None = None
    spread: float | None = None
    verdict: MetricVerdict | None = None


@dataclass(frozen=True, slots=True)
class MetricComparison:
    """One metric across the run: the baseline once, then a candidate entry per candidate.

    ``candidates`` is positional — entry *i* belongs to
    ``ComparisonResult.candidates[i]``.

    Attributes:
        baseline_median: The baseline's median measurement, or ``None`` when it
            reported none.
        baseline_spread: The half-range around the baseline median, or ``None``.
        candidates: One entry per candidate, in candidate order.
        meta: The metadata that shaped this metric's readings.
    """

    baseline_median: float | None
    baseline_spread: float | None
    candidates: tuple[CandidateMetric, ...]
    meta: ResolvedMetricMeta


type MetricComparisons = dict[str, MetricComparison]
"""Every metric a comparison produced, keyed by metric name."""


@dataclass(frozen=True, slots=True)
class MeasuredVariant:
    """What identifies one variant of a comparison, the baseline or a candidate.

    No field has a default, so code that builds one states each one.

    Attributes:
        label: The variant's display label.
        env: The env the variant's commands ran under, or ``None`` when they ran
            with the inherited environment alone.
        versions: Each distinct version the variant's runs named, such as
            ``node 26.12.1``, in first-seen order; empty when the report names none.
    """

    label: str
    env: Env | None
    versions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateComparison:
    """One candidate's run-level results, judged against the shared baseline.

    Attributes:
        variant: The candidate's label, env and versions.
        kinds: One entry per kind the run reported, in first-appearance order.
    """

    variant: MeasuredVariant
    kinds: tuple[KindAggregate, ...]


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Everything a renderer needs to draw a comparison — the rendering input contract.

    The shape is a star, not a mesh: every candidate is compared with the
    baseline and never with another candidate. Those comparisons all reuse the
    same baseline samples, so the candidate verdicts of one metric are
    statistically correlated. Read a candidate's verdict as evidence about that
    candidate alone; the difference between two candidates' deltas is not itself
    a tested quantity.

    Attributes:
        baseline: The variant every candidate is judged against.
        candidates: The candidates, in command-line order.
        samples: How many samples the run collected.
        adapter: The adapter that produced the measurements.
        metrics: Every metric the comparison produced, keyed by name.
        cleanup: What the worktree cleanup after sampling removed and left behind.
        config_kinds: The ``kinds`` section of the resolved config, when it had
            one, so the report can name the config line behind a gating decision.
    """

    baseline: MeasuredVariant
    candidates: tuple[CandidateComparison, ...]
    samples: int
    adapter: str
    metrics: MetricComparisons
    cleanup: CleanupResult
    config_kinds: dict[str, KindEntry] | None = None

    @property
    def variants(self) -> tuple[MeasuredVariant, ...]:
        """Every variant of the comparison, the baseline first."""
        return (self.baseline, *(candidate.variant for candidate in self.candidates))


@dataclass(frozen=True, slots=True)
class MetricMeasurement:
    """One metric of a single-target run: what it measured, and how steady it was.

    ``spread`` is the same half-range figure a comparison prints beside a variant's
    median, and is absent for the same reasons — a lone sample has no
    run-to-run jitter, and a zero median has no scale to be a percentage of.

    Attributes:
        median: The metric's median measurement.
        spread: The half-range around the median, or ``None``.
        meta: The metadata that shaped the reading.
    """

    median: float
    spread: float | None
    meta: ResolvedMetricMeta


@dataclass(frozen=True, slots=True)
class MeasurementResult:
    """Everything a single-target run measured — the rendering input contract for a measurement.

    There is nothing to judge against, so no verdicts and no aggregates: a
    measurement states what the target reported and how steady it was.

    Attributes:
        label: The variant's explicit label, or its ref name / directory base
            name.
        samples: How many samples the run collected.
        adapter: The adapter that produced the measurements.
        metrics: Every metric the measurement produced, keyed by name.
        rounds: What each round reported, in the order the rounds ran, so a
            reader can compute statistics the report never printed.
        cleanup: What the worktree cleanup after sampling removed and left behind.
        config_kinds: The ``kinds`` section of the resolved config, when it had
            one.
    """

    label: str
    samples: int
    adapter: str
    metrics: dict[str, MetricMeasurement]
    rounds: tuple[dict[str, float], ...]
    cleanup: CleanupResult
    config_kinds: dict[str, KindEntry] | None = None


@dataclass(frozen=True, slots=True)
class RegressedFailOn:
    """A ``--fail-on`` condition that trips on any regression."""

    def __str__(self) -> str:
        """The condition as the user writes it on the command line."""
        return "regressed"


@dataclass(frozen=True, slots=True)
class GeomeanFailOn:
    """A ``--fail-on`` condition that trips when a geomean crosses a threshold.

    Attributes:
        pct: The percentage threshold the geomean must cross to trip the gate.
        text: The flag value exactly as the user typed it, e.g. ``geomean:2.50``.
    """

    pct: float
    text: str

    def __str__(self) -> str:
        """The condition as the user writes it on the command line."""
        # Echo the typed text: formatting `pct` back loses digits (`2.1234567`
        # becomes `2.12346`) or switches notation (`1000000` becomes `1e+06`).
        return self.text


type FailOnCondition = RegressedFailOn | GeomeanFailOn
"""A parsed ``--fail-on`` condition: a regression check or a geomean threshold.

Shared by the gate that decides the exit code and the report that echoes which
gate a candidate tripped, so both read the conditions the user wrote.
"""


@dataclass(frozen=True, slots=True)
class ReportOptions:
    """What the human-readable renderers print beyond the report itself.

    The JSON renderer takes none of these: its consumers parse fields rather
    than read prose, so its output must not vary with a presentation flag.

    Attributes:
        verbose: Name the statistical method behind each verdict in the footer.
            Off by default — the glyphs and the summary line carry the reading.
        color: Force ANSI color on (``True``) or off (``False``) rather than
            detecting it. Left ``None``, the renderers defer to detection.
        fail_on: The ``--fail-on`` conditions the run is gated on, so the report
            can say which gate a candidate tripped. Display only.
        header: A run header to open the report with, printed verbatim, in place
            of the one the renderer would build for itself.
        command: The subcommand the report is printed under, so a hint suggesting
            a re-run names the invocation the reader would repeat. Defaults to
            the ``compare`` the renderer is named for; a command borrowing the
            renderer — ``iterate`` — names itself.
    """

    verbose: bool = False
    color: bool | None = None
    fail_on: tuple[FailOnCondition, ...] = ()
    header: str | None = None
    command: str = "compare"


DEFAULT_REPORT_OPTIONS = ReportOptions()
"""The options a renderer uses when its caller passes none.

Detect color, no header override. Immutable, so one shared instance is safe as a
default argument.
"""
