"""Tests for the multi-candidate comparison text report.

These cover the candidate-per-column table: how each cell is colored, bracketed
metric names and candidate labels, and the per-candidate summary lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from rich.cells import cell_len

from gymrat.model import Exclusion
from gymrat.report.style import VERDICT_STYLES
from gymrat.report.table_cells import NO_STABLE_METRICS
from gymrat.report.text_report import render_report
from gymrat.report.types import CandidateMetric, ReportOptions
from tests._ansi import (
    strip_ansi,
)
from tests.report._assertions import (
    line_containing,
    line_starting_with,
    sgr_for,
    stripped_cells,
    styles_at,
)
from tests.report._comparisons import (
    create_candidate,
    create_comparison_result,
    multi_candidate_result,
    other_kind,
    permutation_candidate,
    shared_baseline_metric,
)
from tests.report._verdicts import permutation_verdict

if TYPE_CHECKING:
    from collections.abc import Callable

    from gymrat.model import ApproximateVerdict
    from gymrat.report.types import ComparisonResult


# ---------------------------------------------------------------------------
# candidate columns
# ---------------------------------------------------------------------------


def test_render_report_when_candidate_labels_carry_brackets_does_print_them_literally():
    result = multi_candidate_result(labels=("[bold]fast", "[dim]slow"))

    report = strip_ansi(render_report(result))

    assert stripped_cells(line_starting_with(report, "metric"))[1:] == [
        "main",
        "[bold]fast",
        "[dim]slow",
    ]


def test_render_report_when_metric_name_carries_brackets_does_print_it_literally():
    result = multi_candidate_result(name="[italic]decode/time")

    report = strip_ansi(render_report(result))

    assert stripped_cells(line_starting_with(report, "[italic]decode/time"))[0] == (
        "[italic]decode/time"
    )


# ---------------------------------------------------------------------------
# candidate column color
# ---------------------------------------------------------------------------


def _dimming_result() -> ComparisonResult:
    """A two-candidate run whose ``flat/time`` row is quiet for its first candidate."""
    return create_comparison_result(
        candidates=[
            create_candidate(label="candidate-a"),
            create_candidate(label="candidate-b"),
        ],
        metrics={
            "flat/time": shared_baseline_metric(
                [
                    permutation_candidate(verdict="no-signal", delta=0.3, median=100),
                    permutation_candidate(verdict="unstable", delta=-50, median=50),
                ]
            ),
        },
    )


@pytest.mark.parametrize(
    ("make_result", "row", "token", "codes"),
    [
        pytest.param(
            _dimming_result,
            "flat/time",
            "~",
            sgr_for(VERDICT_STYLES["within-noise"]),
            id="quiet-glyph-dim",
        ),
        pytest.param(
            multi_candidate_result,
            "decode/time",
            "-10.0%",
            sgr_for(VERDICT_STYLES["improved"]),
            id="improved-delta-green",
        ),
    ],
)
def test_render_report_when_colored_does_style_each_cell_verdict_on_its_own(
    make_result: Callable[[], ComparisonResult], row: str, token: str, codes: list[str]
):
    line = line_containing(render_report(make_result(), ReportOptions(color=True)), row)

    assert styles_at(line, token) == codes


def _word_and_percentage_result() -> ComparisonResult:
    """A two-candidate run whose second candidate shows a percentage on one row, a word on the next.

    Both of the second candidate's cells carry a four-pair ``n=`` field.
    """

    def short_run(verdict: ApproximateVerdict, delta: float) -> CandidateMetric:
        return CandidateMetric(
            median=100 + delta,
            spread=1.0,
            verdict=permutation_verdict(verdict=verdict, delta=delta, n=4),
        )

    steady = permutation_candidate(verdict="improved", delta=-10, median=90)
    return create_comparison_result(
        candidates=[
            create_candidate(label="candidate-a"),
            create_candidate(label="candidate-b"),
        ],
        metrics={
            "x/time": shared_baseline_metric([steady, short_run("no-signal", 4)], name="x"),
            "y/time": shared_baseline_metric([steady, short_run("unstable", -50)], name="y"),
        },
    )


def test_render_report_when_a_candidate_column_mixes_a_word_and_a_percentage_does_align_their_pair_counts():
    report = strip_ansi(render_report(_word_and_percentage_result()))

    rows = [line_starting_with(report, name) for name in ("x/time", "y/time")]
    assert "unstable" in rows[1]
    assert len({cell_len(row[: row.index("n=4")]) for row in rows}) == 1


def test_render_report_when_cjk_label_is_widest_does_start_every_summary_at_one_column():
    labels = ("fast", "测试指标")

    report = strip_ansi(render_report(multi_candidate_result(labels=labels)))

    summaries = [line_starting_with(report, label) for label in labels]
    assert [cell_len(line[: line.index("✓")]) for line in summaries] == [10, 10]


# ---------------------------------------------------------------------------
# geomean row
# ---------------------------------------------------------------------------


def test_render_report_when_a_candidate_geomean_covers_no_metric_does_show_the_no_stable_metrics_stand_in():
    excluded = [
        Exclusion(metric="decode/time", reason="unstable"),
        Exclusion(metric="encode/time", reason="unstable"),
    ]
    result = create_comparison_result(
        metrics=multi_candidate_result().metrics,
        candidates=[
            create_candidate(label="candidate-a", kinds=[other_kind(-10, 2)]),
            create_candidate(label="candidate-b", kinds=[other_kind(0, 0, excluded=excluded)]),
        ],
    )

    report = strip_ansi(render_report(result))

    assert NO_STABLE_METRICS in stripped_cells(line_starting_with(report, "geomean"))[-1]
