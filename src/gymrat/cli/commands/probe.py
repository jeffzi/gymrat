"""The ``gymrat probe`` command: a spot check of the session's experiment worktree.

The action holds the repository lock for the length of the bench. Inside the
lock it refuses a shell-typed probe while a supervised run is live, then warns
about an over-budget run before the progress reporter starts. It stops the
progress reporter before any report or error text, and renders the probe to
stdout once the lock is released. It never gates the exit code.

The bench comes from ``gymrat.toml`` alone — a probe reads the session's own
configuration rather than taking a one-off bench, so there is no ``--bench``,
``--prepare``, ``--adapter``, or ``--timeout`` here.

The text report is the measurement table plus two columns — the median the newest
baseline record came to for each metric, and the signed percentage between the
two. It stops there. One unpaired run supports no verdict, no geomean and no
significance test, so the table states the gap and leaves the reading to the
reader.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import typer
from rich.cells import cell_len
from rich.text import Text

from gymrat.cli.budget_report import emit_report, warn_duration_over_budget
from gymrat.cli.console import apply_command_flags
from gymrat.cli.exit import run_cli
from gymrat.cli.options import (
    ColorOption,
    ConfigOption,
    DebugOption,
    FormatOption,
    OutputFormat,
    SamplesOption,
)
from gymrat.cli.run_setup import SharedFlags, begin_run, run_with_signal_abort
from gymrat.cli.supervised import guard_supervised_origin
from gymrat.command_run import with_repo_lock
from gymrat.config import config_trace_args, resolve_config
from gymrat.loop.judge import EXPERIMENT_LABEL
from gymrat.loop.probe import ProbeOptions, ProbeResult, probe_session
from gymrat.metric_name import escape_literal
from gymrat.model import is_improvement
from gymrat.report.format import (
    ZERO_PERCENT_DELTA,
    format_metric_cell_parts,
    format_percent_delta,
)
from gymrat.report.json_doc import render_probe_json
from gymrat.report.labels import truncate_labels
from gymrat.report.measure_table import (
    MeasuredRow,
    measured_cells,
    measured_header_cells,
    measured_row,
)
from gymrat.report.run_header import target_run_header
from gymrat.report.style import (
    VERDICT_STYLES,
    render_lines,
)
from gymrat.report.table_cells import VERDICT_COLUMN_MIN, group_metric_cell
from gymrat.report.table_grid import (
    VALUE_COLUMN_MIN,
    build_cell_dispatcher,
    compute_column_width,
    join_value_cell,
    plan_sections,
    plan_table_skeleton,
    render_body,
    value_widths,
)
from gymrat.report.types import DEFAULT_REPORT_OPTIONS, ReportOptions
from gymrat.session.paths import repo_root

if TYPE_CHECKING:
    from gymrat.loop.probe import ProbeMetric
    from gymrat.model import Direction
    from gymrat.report.format import MetricCellParts

_REFERENCE_COLUMN_HEADER = "baseline"

_DELTA_COLUMN_HEADER = "delta"

# What the delta column states for a metric the baseline never reported. A zero
# reference leaves the cell blank instead: the baseline exists, but no percentage
# of zero is defined.
NO_REFERENCE = "no reference"

# Deltas the report refuses to paint: nothing measured, or a figure that rounds to
# zero and so points in no direction to call good or bad.
_UNPAINTED_DELTAS = frozenset({"", ZERO_PERCENT_DELTA})


@dataclass(frozen=True, slots=True)
class _ProbeRow:
    """One probed metric's measured cells, plus its baseline value and the delta between."""

    measured: MeasuredRow
    reference: MetricCellParts
    delta: str
    delta_style: str | None

    @property
    def name(self) -> str:
        """The metric's bare name."""
        return self.measured.name

    @property
    def label(self) -> str:
        """The metric's section label, indented under its group."""
        return self.measured.label


def _delta_style(delta: str, delta_pct: float | None, direction: Direction) -> str | None:
    """The style a rendered delta wears.

    Args:
        delta: The delta as :func:`~gymrat.report.format.format_percent_delta` rendered
            it, so the paint agrees with the digits on screen.
        delta_pct: The signed percentage behind that text, or ``None`` when the
            probe has no delta to state.
        direction: Whether the metric is better lower or better higher.

    Returns:
        The improved or regressed style, or ``None`` for a delta with no
        reference behind it, none to state, or one that rounds to zero.
    """
    if delta_pct is None or delta in _UNPAINTED_DELTAS:
        return None
    return VERDICT_STYLES["improved" if is_improvement(delta_pct, direction) else "regressed"]


def _probe_row(name: str, group: str | None, metric: ProbeMetric) -> _ProbeRow:
    """The row one probed metric draws as."""
    if metric.reference_median is None:
        delta = NO_REFERENCE
    elif metric.delta_pct is None:
        delta = ""
    else:
        delta = format_percent_delta(metric.delta_pct)
    return _ProbeRow(
        measured=measured_row(name, group, metric),
        reference=format_metric_cell_parts(metric.reference_median, None, metric.meta.unit),
        delta=delta,
        delta_style=_delta_style(delta, metric.delta_pct, metric.meta.direction),
    )


def _probe_header(result: ProbeResult, label: str) -> str:
    """The probe report's run header as markup: the worktree, the run, and any scope."""
    scope = (
        [f"scoped: {escape_literal(', '.join(result.names), before_tag=False)}"]
        if result.names
        else []
    )
    return target_run_header("probe", label, result.samples, result.adapter, scope)


def _render_probe_table(result: ProbeResult, label: str, *, color: bool | None) -> list[str]:
    """Render the metric rows: measured value, baseline value, and the delta between them."""
    layout = plan_sections(
        {metric.name: metric for metric in result.metrics},
        _probe_row,
    )
    skeleton = plan_table_skeleton(layout, None, None, lambda row: row.measured.value, label)
    reference_fields = value_widths([row.reference for row in layout.ordered])

    def reference_cell(row: _ProbeRow) -> str:
        return join_value_cell(row.reference, reference_fields)

    widths = [
        skeleton.metric_width,
        skeleton.value_width,
        compute_column_width(
            cell_len(_REFERENCE_COLUMN_HEADER),
            [cell_len(reference_cell(row)) for row in layout.ordered],
            VALUE_COLUMN_MIN,
        ),
        compute_column_width(
            cell_len(_DELTA_COLUMN_HEADER),
            [cell_len(row.delta) for row in layout.ordered],
            VERDICT_COLUMN_MIN,
        ),
    ]

    def metric_cells(row: _ProbeRow) -> tuple[Text, Text, Text, Text]:
        return (
            *measured_cells(skeleton, row),
            Text(reference_cell(row)),
            Text().append(row.delta, row.delta_style),
        )

    to_cells = build_cell_dispatcher(
        header=lambda title: (
            *measured_header_cells(title, label),
            Text(_REFERENCE_COLUMN_HEADER),
            Text(_DELTA_COLUMN_HEADER),
        ),
        group=lambda group_label: (group_metric_cell(group_label), "", "", ""),
        metric=metric_cells,
    )

    return render_body(skeleton.body, widths, to_cells, color=color)


def render_probe_report(
    result: ProbeResult, options: ReportOptions = DEFAULT_REPORT_OPTIONS
) -> str:
    """Render a probe as the run header followed by the probe table.

    Args:
        result: The probe to draw.
        options: The presentation flags. ``options.color`` forces color on or off,
            or defers to the environment when ``None``.

    Returns:
        The rendered report.
    """
    color = options.color
    label = truncate_labels([result.label])[0]
    header = render_lines(_probe_header(result, label), color=color)
    return "\n".join([header, *_render_probe_table(result, label, color=color)])


_NamesArgument = Annotated[
    list[str] | None,
    typer.Argument(
        metavar="[NAMES]...",
        help="metric names to narrow the bench to, via the configured filter template",
    ),
]


async def _probe_body(root: str, flags: SharedFlags, names: list[str]) -> ProbeResult:
    guard_supervised_origin(root, "probe")
    # Warn before the progress reporter starts, or the warning prints under a live display.
    warn_duration_over_budget(halve=True)
    progress = begin_run(flags, 1, command="probe", target_labels=[EXPERIMENT_LABEL])
    try:
        resolved = resolve_config(flags, root)
        # ProbeOptions takes no abort event, so the one handed out here goes
        # unused: the value of the wrapper is its cleanup, which kills the live
        # bench process group before the signal handler exits the process.
        return await run_with_signal_abort(
            lambda _abort: probe_session(
                root,
                resolved,
                ProbeOptions(
                    names=names,
                    samples=flags.samples,
                    on_progress=progress.report,
                    warn=progress.warn,
                ),
            )
        )
    finally:
        progress.stop()


def probe(  # noqa: PLR0913 -- one parameter per CLI flag, mirroring the shared option surface
    names: _NamesArgument = None,
    *,
    samples: SamplesOption = None,
    config: ConfigOption = None,
    output_format: FormatOption = OutputFormat.text,
    color: ColorOption = None,
    debug: DebugOption = False,
) -> None:
    """Bench the session's experiment worktree against its newest recorded baseline."""
    apply_command_flags(debug=debug, color=color)
    probed = list(names or [])
    flags = SharedFlags(samples=samples, config=config, format=output_format)

    async def run() -> None:
        root = repo_root()
        result = await with_repo_lock(
            "probe",
            lambda _trace: _probe_body(root, flags, probed),
            args=config_trace_args(flags, names=probed),
            root=root,
        )
        emit_report(
            result,
            flags,
            DEFAULT_REPORT_OPTIONS,
            text=render_probe_report,
            json=render_probe_json,
        )

    run_cli(run)
