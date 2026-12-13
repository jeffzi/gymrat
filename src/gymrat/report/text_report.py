"""The human-readable text reports: the compare report and the measure report.

A compare report is the run header, the versions each variant reported, the
comparison table, a one-line verdict summary per candidate, a highlights block,
the ``--fail-on`` gate trips, the footer of method lines and hints, and the
worktree-cleanup footer. A measure report is the run header, the measurement
table, and the worktree-cleanup footer — it carries no verdict machinery, since
a single run has nothing to compare against.

The comparison tables come from :mod:`gymrat.report.single_table` and
:mod:`gymrat.report.comparison_table`. The measurement table, the selection of
the metrics a compare report highlights, and the footer lines naming how each
verdict was decided are built here.

The table renderers return lines already resolved to text (ANSI or plain) for the
run's color choice; the summary, highlights, and footer blocks are built as rich
markup here and resolved the same way, so color is decided once per block through
:func:`gymrat.report.style.render_line_list`.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, assert_never

from rich.cells import cell_len, set_cell_size
from rich.markup import escape
from rich.text import Text

from gymrat.metric_name import escape_literal, format_inline
from gymrat.metric_name import parse as parse_metric_name
from gymrat.model import PERMUTATION_MIN_N, PERMUTATION_P_THRESHOLD
from gymrat.report.comparison_table import render_comparison_table
from gymrat.report.display import GLYPHS, DisplayClass, display_class
from gymrat.report.format import (
    PLUS_MINUS,
    format_evidence,
    format_pair_count,
    format_percent_delta,
    format_verdict_delta,
    is_noise_percentage_undefined,
)
from gymrat.report.labels import truncate_labels
from gymrat.report.measure_table import (
    measured_cells,
    measured_header_cells,
    measured_row,
)
from gymrat.report.run_header import run_header, target_run_header
from gymrat.report.single_table import render_table
from gymrat.report.style import (
    SCOPE_SEPARATOR,
    VARIANT_NAME_STYLE,
    VERDICT_STYLES,
    format_hint,
    markup,
    render_line_list,
    render_lines,
)
from gymrat.report.table_cells import group_metric_cell, scope_label
from gymrat.report.table_grid import (
    build_cell_dispatcher,
    plan_sections,
    plan_table_skeleton,
    render_body,
)
from gymrat.report.tally import CandidateVerdict, each_candidate_verdict, verdict_summary_parts
from gymrat.report.types import (
    DEFAULT_REPORT_OPTIONS,
    GeomeanFailOn,
    RegressedFailOn,
    ReportOptions,
)
from gymrat.utils import balancing_cycle, collapse_whitespace, pluralize

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gymrat.model import GeomeanResult, MetricVerdict, ResolvedMetricMeta
    from gymrat.report.table_grid import SectionedMetric
    from gymrat.report.types import (
        CandidateComparison,
        ComparisonResult,
        FailOnCondition,
        MeasurementResult,
        MetricComparisons,
    )
    from gymrat.worktree_sweep import WorktreeRemovalFailure

GATED_GEOMEAN_LABEL = "gated geomean"

# Gap between the longest highlighted metric name and the delta that follows it.
_HIGHLIGHT_NAME_GUTTER = 2

# Width the highlights block right-aligns its deltas in — the length of a `±NN.N%`.
_HIGHLIGHT_DELTA_WIDTH = 6

_HIGHLIGHTS_HEADING = "highlights"

# The glyph flagging a gate the run's own `--fail-on` conditions would trip.
_GATE_TRIP_GLYPH = "⚑"


def spans_many_kinds(metrics: Mapping[str, SectionedMetric]) -> bool:
    """Whether the run spans several kinds, and so is reported in sections.

    Read straight off the metrics rather than off a :class:`SectionLayout`, so the
    parts of a report drawn outside the table can ask without building rows they
    have no use for.

    Args:
        metrics: The run's metrics, keyed by name.

    Returns:
        Whether the metrics span more than one kind.
    """
    return len({metric.meta.kind for metric in metrics.values()}) > 1


def with_display_labels(result: ComparisonResult) -> ComparisonResult:
    """``result`` with every variant label replaced by the name the report prints.

    The baseline and candidate labels are shortened together, so a label prints
    the same way wherever the report names it — the header, the column it heads,
    the geomean row. Metric names are left whole; only the variant labels shorten.

    Args:
        result: The comparison to relabel.

    Returns:
        A copy with shortened variant labels.
    """
    labels = truncate_labels([variant.label for variant in result.variants])
    baseline, *candidate_variants = (
        replace(variant, label=label)
        for variant, label in zip(result.variants, labels, strict=True)
    )
    return replace(
        result,
        baseline=baseline,
        candidates=tuple(
            replace(candidate, variant=variant)
            for candidate, variant in zip(result.candidates, candidate_variants, strict=True)
        ),
    )


def paired_samples(samples: int) -> str:
    """The ``N paired samples`` label the comparison report header carries."""
    return pluralize(samples, "paired sample")


def _shared_env_part(display: ComparisonResult) -> list[str]:
    """The header part naming the env every variant ran under, empty when they share none."""
    names = {None if variant.env is None else variant.env.name for variant in display.variants}
    shared = names.pop() if len(names) == 1 else None
    return [] if shared is None else [f"env: {escape_literal(shared, before_tag=False)}"]


def _compare_header(display: ComparisonResult) -> str:
    """The compare report's run header as markup: the variants, the run, the env they share."""
    candidate_names = ", ".join(
        markup(candidate.variant.label, VARIANT_NAME_STYLE) for candidate in display.candidates
    )
    return run_header(
        "compare",
        f"baseline {markup(display.baseline.label, VARIANT_NAME_STYLE)} ↔ {candidate_names}",
        paired_samples(display.samples),
        display.adapter,
        _shared_env_part(display),
    )


def _version_lines(display: ComparisonResult) -> list[str]:
    """One markup line per variant that reported a version, the baseline first."""
    return [
        f"{markup(variant.label, VARIANT_NAME_STYLE)}: "
        f"{escape_literal(', '.join(variant.versions), before_tag=False)}"
        for variant in display.variants
        if variant.versions
    ]


# ---------------------------------------------------------------------------
# Verdict summary
# ---------------------------------------------------------------------------


def _render_summary(metrics: MetricComparisons, candidate_index: int) -> str:
    """One markup line tallying every verdict class one candidate earned."""
    return "   ".join(verdict_summary_parts(metrics, candidate_index))


def _render_summaries(result: ComparisonResult) -> list[str]:
    """One markup summary line per candidate, each behind that candidate's bold label."""
    label_width = max(cell_len(candidate.variant.label) for candidate in result.candidates)
    return [
        f"{markup(set_cell_size(candidate.variant.label, label_width), 'bold')}  "
        f"{_render_summary(result.metrics, index)}"
        for index, candidate in enumerate(result.candidates)
    ]


# ---------------------------------------------------------------------------
# Highlights and gate trips
# ---------------------------------------------------------------------------


_HIGHLIGHT_RANK: dict[DisplayClass, int | None] = {
    "regressed": 0,
    "improved": 1,
    "unstable": 2,
    "identical": None,
    "within-noise": None,
    "inconclusive": None,
}


def _highlight_weight(
    verdict: MetricVerdict, baseline_median: float | None, candidate_median: float | None
) -> float:
    """How loud a highlight is within its class: noise for unstable, delta magnitude otherwise."""
    if verdict.verdict == "unstable":
        # Scatter with no finite percentage of a median is unbounded relative to
        # it: its noise_pct is only the floor, so it would otherwise rank as the
        # quietest.
        if is_noise_percentage_undefined(verdict.noise_abs, baseline_median, candidate_median):
            return math.inf
        return verdict.noise_pct
    magnitude = abs(verdict.delta)
    return 0.0 if math.isnan(magnitude) else magnitude


def select_highlights(
    metrics: MetricComparisons,
    candidate_index: int,
) -> list[CandidateVerdict]:
    """The metrics worth calling out for one candidate, ordered by class then loudness.

    Regressions come first (by delta magnitude, descending), then improvements
    the same way, then unstable metrics by noise. Ranking is per candidate
    because the verdicts are. Metrics that sat within the noise, measured
    identical, or were never reported carry no news and are left out. Ties keep
    the order the metrics were measured in.

    Args:
        metrics: Every metric of the run, keyed by name.
        candidate_index: Which candidate's verdicts to rank.

    Returns:
        The highlights in report order.
    """
    ranked: list[tuple[int, float, CandidateVerdict]] = []
    for judged in each_candidate_verdict(metrics, candidate_index):
        rank = _HIGHLIGHT_RANK[display_class(judged.verdict)]
        if rank is None:
            continue
        weight = _highlight_weight(
            judged.verdict, judged.metric.baseline_median, judged.candidate.median
        )
        ranked.append((rank, -weight, judged))

    ranked.sort(key=operator.itemgetter(0, 1))
    return [highlight for _, _, highlight in ranked]


UNSTABLE_FUTILITY_NOTE = "unstable metrics won't stabilize with more samples"


def highlight_label(name: str, meta: ResolvedMetricMeta, *, qualify: bool) -> str:
    """The name a highlighted metric is reported under, its kind named ahead of it when qualified.

    The highlights sit below the table, away from the section titles that told the
    reader which kind a row belonged to, so a multi-kind run has to carry the kind
    on the line itself. A single-kind run would say the same word on every line,
    which tells the reader nothing and only pushes the deltas right, so it stays
    with the bare metric name.

    Args:
        name: The metric's full name.
        meta: The metric's metadata, which carries its kind and short name.
        qualify: Whether to prefix the metric's kind and short name, as a run
            spanning several kinds does.

    Returns:
        The reported name.
    """
    if qualify:
        return scope_label(
            escape_literal(meta.kind, before_tag=False),
            escape_literal(meta.short_name, before_tag=False),
        )
    return format_inline(parse_metric_name(name))


@dataclass(frozen=True, slots=True)
class HighlightBlock:
    """One candidate's highlight entries, and whether the noise swamped any of them.

    Attributes:
        entries: The rendered highlight lines, gate trips included.
        unstable: Whether any entry is an unstable metric, so the block earns the
            futility note.
        label: The candidate sub-label the block sits under, or ``None`` for a
            single-candidate report that lists its entries directly.
    """

    entries: tuple[str, ...]
    unstable: bool
    label: str | None = None


def _highlight_entries(metrics: MetricComparisons, candidate_index: int) -> HighlightBlock:
    """The highlight entries one candidate earned, and whether the noise swamped any."""
    highlights = select_highlights(metrics, candidate_index)
    if not highlights:
        return HighlightBlock(entries=(), unstable=False)

    qualify = spans_many_kinds(metrics)
    labels = [
        highlight_label(highlight.name, highlight.metric.meta, qualify=qualify)
        for highlight in highlights
    ]
    # Measure the text the capture console prints: it leaves `:word:` codes as typed.
    label_widths = [cell_len(Text.from_markup(label, emoji=False).plain) for label in labels]
    name_width = max(label_widths) + _HIGHLIGHT_NAME_GUTTER

    entries: list[str] = []
    unstable = False
    for highlight, label, width in zip(highlights, labels, label_widths, strict=True):
        verdict = highlight.verdict
        shown = display_class(verdict)
        unstable = unstable or shown == "unstable"
        style = VERDICT_STYLES[shown]
        delta = format_verdict_delta(verdict)
        evidence = format_evidence(
            verdict,
            highlight.metric.meta.unit,
            highlight.metric.baseline_median,
            highlight.metric.candidates[candidate_index].median,
        )

        label_field = f"{label}{' ' * (name_width - width)}"
        delta_field = (
            f"{' ' * max(0, _HIGHLIGHT_DELTA_WIDTH - cell_len(delta))}{markup(delta, style)}"
        )
        suffix = "" if evidence == "" else f"  {markup(evidence, 'dim')}"
        entries.append(f"  {markup(GLYPHS[shown], style)} {label_field}{delta_field}{suffix}")

    return HighlightBlock(entries=tuple(entries), unstable=unstable)


def gated_geomean_trips(geomean: GeomeanResult | None, pct: float) -> bool:
    """Whether a kind's gated geomean trips a ``--fail-on geomean:<pct>`` threshold.

    A kind with no gated geomean, or one aggregating nothing, never trips: an
    informational kind cannot fail a gate it does not stand behind.

    Args:
        geomean: The kind's gated geomean, or ``None`` when the kind does not gate.
        pct: The threshold, in percent.

    Returns:
        Whether the geomean reached the threshold.
    """
    return geomean is not None and geomean.n > 0 and geomean.value >= pct


def _gate_trip_lines(
    candidate: CandidateComparison,
    conditions: Sequence[FailOnCondition],
) -> list[str]:
    """The gate-trip lines for a candidate whose gated geomean cleared a ``--fail-on`` threshold.

    Only the geomean conditions gate here; the regressed condition's lines come
    from :func:`_hidden_regression_lines`. A kind with no gated geomean, or one
    aggregating nothing, never trips — an informational kind cannot fail a gate it
    does not stand behind.

    Args:
        candidate: The candidate to check.
        conditions: The run's ``--fail-on`` conditions.

    Returns:
        One markup line per kind whose gated geomean exceeded a threshold.
    """
    thresholds = [condition for condition in conditions if isinstance(condition, GeomeanFailOn)]
    style = VERDICT_STYLES["regressed"]

    lines: list[str] = []
    for kind in candidate.kinds:
        geomean = kind.gated_geomean
        tripped = [
            condition for condition in thresholds if gated_geomean_trips(geomean, condition.pct)
        ]
        if geomean is None or not tripped:
            continue
        delta = format_percent_delta(geomean.value)
        lines.extend(
            f"  {markup(_GATE_TRIP_GLYPH, style)} {escape(kind.kind)} "
            f"{GATED_GEOMEAN_LABEL} {markup(delta, style)} "
            f"exceeded --fail-on {condition}"
            for condition in tripped
        )
    return lines


def _hidden_regression_lines(
    metrics: MetricComparisons,
    candidate_index: int,
    conditions: Sequence[FailOnCondition],
) -> list[str]:
    """The gate-trip lines for gating regressions the report does not show as regressed.

    ``--fail-on regressed`` judges the stored verdict, so a gating metric that
    regressed on fewer pairs than the permutation test needs trips the gate while
    the report shows it as inconclusive. Naming it here keeps every exit 1
    explained; a regression the highlights already show needs no line.

    Args:
        metrics: Every metric of the run, keyed by name.
        candidate_index: Which candidate's verdicts to check.
        conditions: The run's ``--fail-on`` conditions.

    Returns:
        One markup line per gating metric whose hidden regression tripped the gate.
    """
    regressed = next(
        (condition for condition in conditions if isinstance(condition, RegressedFailOn)), None
    )
    if regressed is None:
        return []
    style = VERDICT_STYLES["regressed"]
    qualify = spans_many_kinds(metrics)

    lines: list[str] = []
    for judged in each_candidate_verdict(metrics, candidate_index):
        verdict = judged.verdict
        if not judged.metric.meta.gating:
            continue
        if verdict.verdict != "regressed" or display_class(verdict) == "regressed":
            continue
        label = highlight_label(judged.name, judged.metric.meta, qualify=qualify)
        delta = format_percent_delta(verdict.delta)
        lines.append(
            f"  {markup(_GATE_TRIP_GLYPH, style)} {label} regressed {markup(delta, style)} "
            f"on {pluralize(verdict.n, 'pair')} tripped --fail-on {regressed}"
        )
    return lines


def _highlight_section(blocks: Sequence[HighlightBlock]) -> list[str]:
    """The highlights block: a heading, each candidate's entries, and the futility note.

    A block with a label heads its entries with the bold label and indents them
    under it; a block with no label lists its entries directly.

    Args:
        blocks: One highlight block per candidate.

    Returns:
        The heading, highlight entries, and futility note, or an empty list
        when nothing highlighted.
    """
    non_empty = [block for block in blocks if block.entries]
    if not non_empty:
        return []

    lines = [markup(_HIGHLIGHTS_HEADING, "bold")]
    for block in non_empty:
        if block.label is None:
            lines.extend(block.entries)
        else:
            lines.append(f"  {markup(block.label, 'bold')}")
            lines.extend(f"  {entry}" for entry in block.entries)
    if any(block.unstable for block in non_empty):
        lines.append(f"  {markup(UNSTABLE_FUTILITY_NOTE, 'dim')}")
    return lines


def _render_highlights(
    result: ComparisonResult,
    conditions: Sequence[FailOnCondition],
) -> list[str]:
    """The highlights block, gate trips folded in: one labeled subsection per candidate.

    A single-candidate report lists its entries directly, with no sub-label.

    Args:
        result: The comparison whose candidates to highlight.
        conditions: The run's ``--fail-on`` conditions.

    Returns:
        The highlights block lines, or an empty list when nothing highlighted.
    """
    multi = len(result.candidates) > 1
    blocks: list[HighlightBlock] = []
    for index, candidate in enumerate(result.candidates):
        block = _highlight_entries(result.metrics, index)
        blocks.append(
            HighlightBlock(
                entries=(
                    *block.entries,
                    *_hidden_regression_lines(result.metrics, index, conditions),
                    *_gate_trip_lines(candidate, conditions),
                ),
                unstable=block.unstable,
                label=candidate.variant.label if multi else None,
            )
        )
    return _highlight_section(blocks)


# ---------------------------------------------------------------------------
# Footers
# ---------------------------------------------------------------------------


_DROPPED_ROUNDS_HINT = (
    "some rounds were dropped — not all samples produced paired measurements for every metric"
)

_NO_VERSION_HINT = (
    "the bench output names no version, so gymrat cannot tell whether the env took effect"
)

_BAND_METHOD = f"noise band {PLUS_MINUS}(half-range × K)"


@dataclass(frozen=True, slots=True)
class _FooterData:
    """The pair counts the footer sorts by the cause that forced each fallback.

    Attributes:
        permutation: The pair counts of every permutation verdict.
        shortage: The pair counts of the band-method verdicts that had too few
            total pairs.
        ties: The pair counts of the band-method verdicts that had too many
            pairs tied away.
    """

    permutation: list[int]
    shortage: list[int]
    ties: list[int]


def _collect_footer_data(metrics: MetricComparisons) -> _FooterData:
    """Sort every verdict's pair count into the cause it belongs to, in one pass.

    The method union is discriminated exhaustively: exact verdicts contribute
    nothing to the footer by decision, an explicit arm rather than a fall-through
    a new method could slip past unnoticed.

    Args:
        metrics: The comparisons whose verdicts to sort.

    Returns:
        The pair counts, grouped by footer cause.
    """
    data = _FooterData(permutation=[], shortage=[], ties=[])
    for metric in metrics.values():
        for candidate in metric.candidates:
            verdict = candidate.verdict
            if verdict is None:
                continue
            match verdict.method:
                case "permutation":
                    data.permutation.append(verdict.n)
                case "band":
                    if verdict.n < PERMUTATION_MIN_N:
                        data.shortage.append(verdict.n)
                    else:
                        data.ties.append(verdict.usable_n)
                case "exact":
                    pass
                # Unreachable: the match over MetricVerdict.method is exhaustive.
                case _ as unreachable:  # pragma: no cover
                    assert_never(unreachable)
    return data


def _method_lines(data: _FooterData) -> list[str]:
    """The verbose method lines naming how each verdict was decided, each dimmed.

    A band fallback gets one line per cause: the highest total pair count for a
    shortage — even the best-off metric fell this far short — and the lowest
    usable pair count for ties, so each line stays true of every metric behind
    it.

    Args:
        data: The pair counts sorted by the cause that forced each fallback.

    Returns:
        One dimmed line per method that contributed a verdict.
    """
    lines: list[str] = []
    if data.permutation:
        desc = (
            f"verdicts: sign-flip permutation test on pairs "
            f"({format_pair_count(min(data.permutation))} ≥ {PERMUTATION_MIN_N}) "
            f"{SCOPE_SEPARATOR} ~ = no signal at α={PERMUTATION_P_THRESHOLD}"
        )
        lines.append(markup(desc, "dim"))
    if data.shortage:
        desc = (
            f"{_BAND_METHOD} — {format_pair_count(max(data.shortage))} "
            f"below permutation floor ({PERMUTATION_MIN_N} pairs)"
        )
        lines.append(markup(desc, "dim"))
    if data.ties:
        desc = (
            f"{_BAND_METHOD} — ties left {format_pair_count(min(data.ties))} "
            f"usable pairs ({PERMUTATION_MIN_N} needed)"
        )
        lines.append(markup(desc, "dim"))
    return lines


def _shortage_hint(
    shortage: Sequence[int], samples: int, command: str, variant_count: int
) -> str | None:
    """The hint for metrics that fell to the band because their paired count was short.

    When the run's own sample count is below the floor, more samples are the
    fix, and the count suggested is the smallest at or above the floor that
    balances the run's variants, so the re-run is not refused. When it had
    enough samples but rounds were dropped during pairing, suggesting more
    samples is misleading.

    The suggested command is stated whole and backtick-marked so
    :func:`gymrat.report.style.format_hint` sets it apart from the prose: a
    reader copies the line rather than assembling the invocation themselves.

    Args:
        shortage: The pair counts of verdicts that fell to the band method
            for lack of pairs.
        samples: The run's own sample count.
        command: The subcommand name to embed in the suggested re-run.
        variant_count: How many variants the run compared, baseline included.

    Returns:
        The samples hint, the dropped-rounds hint, or ``None`` when the
        shortage list is empty.
    """
    if not shortage:
        return None
    if samples >= PERMUTATION_MIN_N:
        return _DROPPED_ROUNDS_HINT
    cycle = balancing_cycle(variant_count)
    suggested = cycle * math.ceil(PERMUTATION_MIN_N / cycle)
    return f"re-run with `gymrat {command} --samples {suggested}` or more for statistical verdicts"


def footer_lines(
    metrics: MetricComparisons,
    *,
    verbose: bool,
    command: str,
    samples: int,
    variant_count: int,
) -> list[str]:
    """The footer: how each verdict was decided when verbose, and the samples hint.

    Args:
        metrics: Every metric of the run, keyed by name.
        verbose: Whether to include the method lines naming each verdict's basis.
        command: The subcommand the report was produced by, so a hint suggesting
            a re-run names the whole invocation.
        samples: The run's sample count, to distinguish shortage from dropped
            rounds.
        variant_count: How many variants the run compared, baseline included, so
            a suggested sample count balances them.

    Returns:
        The footer lines, method lines (when verbose) first, then the hint.
    """
    data = _collect_footer_data(metrics)
    hint = _shortage_hint(data.shortage, samples, command, variant_count)
    lines = _method_lines(data) if verbose else []
    if hint is not None:
        lines.append(format_hint(hint))
    return lines


def _env_hints(result: ComparisonResult) -> list[str]:
    """The hint that nothing shows the envs took effect, when no variant named a version."""
    if all(variant.env is None for variant in result.variants):
        return []
    if any(variant.versions for variant in result.variants):
        return []
    return [format_hint(_NO_VERSION_HINT)]


def format_cleanup_failures(
    left_behind: Sequence[WorktreeRemovalFailure],
    prune_error: str | None,
) -> list[str]:
    """Format worktree removal failures and a prune error into indented diagnostic lines.

    Each git diagnostic is collapsed onto one line. The lines carry no styling, so
    a caller outside the report — the worktree sweep that logs a dirty cleanup —
    can print them as they are.

    Args:
        left_behind: The worktrees the run could not remove, with git's reason.
        prune_error: git's reason the prune step failed, or ``None`` when it did
            not.

    Returns:
        One line per left-behind worktree, then the prune-failure line when
        present.
    """
    lines = [
        f"  left behind: {failure.dir} ({collapse_whitespace(failure.error)})"
        for failure in left_behind
    ]
    if prune_error is not None:
        lines.append(f"  worktree prune failed: {collapse_whitespace(prune_error)}")
    return lines


def _render_worktree_footer(result: ComparisonResult | MeasurementResult) -> list[str]:
    """The worktree-cleanup footer as markup.

    The lines are plain text escaped for markup rendering: the cleanup footer is
    the same color on or off.

    Args:
        result: The comparison or measurement result to draw the footer from.

    Returns:
        Markup lines describing the cleanup failures, or an empty list when
        the cleanup was clean.
    """
    cleanup = result.cleanup
    details = format_cleanup_failures(cleanup.failures, cleanup.prune_error)
    if not details:
        return []
    removed = f"{pluralize(cleanup.removed, 'worktree')} removed"
    header = f"{removed} {SCOPE_SEPARATOR} {len(cleanup.failures)} left behind"
    return [escape(line) for line in (header, *details)]


# ---------------------------------------------------------------------------
# Measurement table
# ---------------------------------------------------------------------------


def render_measure_table(
    result: MeasurementResult,
    label: str,
    *,
    color: bool | None,
) -> list[str]:
    """Render a single-revision measurement table with a median and spread per metric.

    Args:
        result: The measurement to draw.
        label: The target's display label, already truncated, heading the value
            column.
        color: The explicit color choice, or ``None`` to defer to the environment.

    Returns:
        The rendered table lines.
    """
    layout = plan_sections(result.metrics, measured_row)
    skeleton = plan_table_skeleton(layout, None, result.config_kinds, lambda row: row.value, label)
    widths = [skeleton.metric_width, skeleton.value_width]

    to_cells = build_cell_dispatcher(
        header=lambda title: measured_header_cells(title, label),
        group=lambda group_label: (group_metric_cell(group_label), ""),
        metric=partial(measured_cells, skeleton),
    )

    return render_body(skeleton.body, widths, to_cells, color=color)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_report(result: ComparisonResult, options: ReportOptions = DEFAULT_REPORT_OPTIONS) -> str:
    """Render a full comparison report.

    The report is the run header, one line per variant that reported a version, the
    comparison table (single- or multi-candidate), a one-line verdict summary per
    candidate, the highlights block with any ``--fail-on`` gate trips, and — when
    non-empty — the footer of method lines and hints and the worktree-cleanup
    footer. The run header names an env that every variant ran under. An env's
    variables are never printed: they can hold secrets.

    Args:
        result: The comparison to draw.
        options: The presentation flags. ``options.header`` replaces the run
            header verbatim; ``options.color`` forces color on or off, or defers
            to the environment when ``None``; ``options.verbose`` adds the method
            footer; ``options.fail_on`` names the gate conditions;
            ``options.command`` names the subcommand a re-run hint suggests.

    Returns:
        The rendered report.
    """
    color = options.color
    display = with_display_labels(result)

    if options.header is not None:
        lines = [options.header]
    else:
        lines = [render_lines(_compare_header(display), color=color)]
    lines.extend(render_line_list(*_version_lines(display), color=color))

    if len(display.candidates) > 1:
        lines.extend(render_comparison_table(display, color=color))
        lines.append("")
        lines.extend(render_line_list(*_render_summaries(display), color=color))
    elif len(display.candidates) == 1:
        lines.extend(render_table(display, color=color))
        lines.append("")
        lines.extend(render_line_list(_render_summary(display.metrics, 0), color=color))

    highlights = _render_highlights(display, options.fail_on)
    if highlights:
        lines.append("")
        lines.extend(render_line_list(*highlights, color=color))

    footer = [
        *footer_lines(
            display.metrics,
            verbose=options.verbose,
            command=options.command,
            samples=display.samples,
            variant_count=len(display.candidates) + 1,
        ),
        *_env_hints(display),
        *_render_worktree_footer(display),
    ]
    if footer:
        lines.append("")
        lines.extend(render_line_list(*footer, color=color))

    return "\n".join(lines)


def render_measure_report(
    result: MeasurementResult,
    options: ReportOptions = DEFAULT_REPORT_OPTIONS,
) -> str:
    """Render a single-target measurement report.

    The report is the run header, the measurement table, and — when the cleanup
    left something behind — the worktree-cleanup footer. A single run has nothing
    to compare against, so it carries no verdict summary, highlights, or geomean.

    Args:
        result: The measurement to draw.
        options: The presentation flags. ``options.color`` forces color on or off,
            or defers to the environment when ``None``.

    Returns:
        The rendered report.
    """
    color = options.color
    label = truncate_labels([result.label])[0]
    header = target_run_header("measure", label, result.samples, result.adapter)

    lines = [render_lines(header, color=color)]
    lines.extend(render_measure_table(result, label, color=color))

    footer = _render_worktree_footer(result)
    if footer:
        lines.append("")
        lines.extend(render_line_list(*footer, color=color))

    return "\n".join(lines)
