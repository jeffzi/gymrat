"""Whole-report tests for the comparison and measurement reports.

Representative layouts are pinned byte for byte as plain golden outputs, so a
change to how the table is drawn cannot shift a padding space or a rule dash
unnoticed. Footer and worktree lines are pinned in ``test_verdicts``.

Color is pinned per element with ``styles_at`` rather than as escape bytes, so
a change in how rich encodes a style does not read as a regression. An
improving geomean row is styled here; verdict-cell colors live in
``test_verdicts``.

The comparison table's run header override and label truncation, the versions
listed under that header, the shared env the header names, the hint for envs
whose runs name no version, and the measurement report's golden output are
pinned here too.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

import pytest

from gymrat.config import KindEntry
from gymrat.model import Exclusion
from gymrat.report.labels import truncate_labels
from gymrat.report.style import EMPHASIZED_DIRECTION_STYLES
from gymrat.report.table_cells import METRIC_COLUMN_HEADER
from gymrat.report.text_report import render_measure_report, render_report
from gymrat.report.types import CandidateMetric, MetricComparison, ReportOptions
from gymrat.sampling import Env
from tests.report._assertions import (
    line_containing,
    line_starting_with,
    sgr_for,
    stripped_cells,
    styles_at,
    table_region,
)
from tests.report._comparisons import (
    create_candidate,
    create_comparison_result,
    entity_time_metrics,
    exact_metric,
    gating_kind,
    grouped_comparison,
    informational_kind,
    mixed_methods_result,
    n_way_kind_metric,
    other_kind,
    permutation_candidate,
    two_kind_result,
)
from tests.report._measurements import two_kind_measurement
from tests.report._verdicts import (
    band_verdict,
    exact_verdict,
    geomean_of,
    metric_meta,
    permutation_verdict,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from syrupy.assertion import SnapshotAssertion

    from gymrat.report.types import ComparisonResult

# ---------------------------------------------------------------------------
# flat single-kind layout
# ---------------------------------------------------------------------------


def _one_kind_result() -> ComparisonResult:
    """A single gating ``time`` kind whose two metrics share the ``entity`` group."""
    geomean = geomean_of(-3.2, 2)
    return create_comparison_result(
        metrics=entity_time_metrics(),
        candidates=[create_candidate(kinds=[gating_kind("time", geomean, {"entity": geomean})])],
    )


def _non_gating_two_candidate_result() -> ComparisonResult:
    """Two candidates over one ``time`` kind that gates nothing."""
    return create_comparison_result(
        metrics={
            "warmup#time": n_way_kind_metric(
                kind="time",
                short_name="warmup",
                candidates=[
                    permutation_candidate(verdict="improved", delta=-10, median=90),
                    permutation_candidate(verdict="regressed", delta=4, median=104),
                ],
                gating=False,
            ),
        },
        candidates=[
            create_candidate(label=label, kinds=[informational_kind("time", geomean)])
            for label, geomean in (
                ("candidate-a", geomean_of(-10, 1)),
                ("candidate-b", geomean_of(4, 1)),
            )
        ],
    )


# ---------------------------------------------------------------------------
# geomean color scenarios (styled in the element styling table)
# ---------------------------------------------------------------------------


def _per_candidate_geomean_result() -> ComparisonResult:
    """Two candidates over a grouped ``time`` kind: one within noise, one improved."""
    return create_comparison_result(
        metrics={
            "entity/alive_check#time": n_way_kind_metric(
                kind="time",
                short_name="entity.alive_check",
                candidates=[
                    permutation_candidate(verdict="no-signal", delta=-9, median=91),
                    permutation_candidate(verdict="improved", delta=-12, median=88),
                ],
            ),
            "encode#memory": n_way_kind_metric(
                kind="memory",
                short_name="encode",
                gating=False,
                candidates=[
                    permutation_candidate(verdict="no-signal", delta=-1, median=99),
                    permutation_candidate(verdict="improved", delta=-2, median=98),
                ],
            ),
        },
        candidates=[
            create_candidate(
                label="candidate-a",
                kinds=[
                    gating_kind("time", geomean_of(-9, 1), {"entity": geomean_of(-9, 1)}),
                    informational_kind("memory", geomean_of(-1, 1)),
                ],
            ),
            create_candidate(
                label="candidate-b",
                kinds=[
                    gating_kind("time", geomean_of(-12, 1), {"entity": geomean_of(-12, 1)}),
                    informational_kind("memory", geomean_of(-2, 1)),
                ],
            ),
        ],
        config_kinds={"memory": KindEntry(gating=False)},
    )


# ---------------------------------------------------------------------------
# byte-for-byte golden outputs
# ---------------------------------------------------------------------------


def _degenerate_result() -> ComparisonResult:
    return create_comparison_result(
        samples=4,
        adapter="metric-lines",
        metrics={
            "zero-median/time": exact_metric(
                delta=0, n=4, unit="ns", baseline_median=0, short_name="zero-median/time"
            ),
            # A unitless exact metric whose zero baseline leaves its delta undefined.
            "nan-delta/count": exact_metric(
                delta=math.nan,
                n=4,
                unit=None,
                baseline_median=0,
                median=120,
                short_name="nan-delta/count",
            ),
            "old-side-only/time": MetricComparison(
                baseline_median=2048,
                baseline_spread=2,
                candidates=(CandidateMetric(),),
                meta=metric_meta("old-side-only/time", unit="ns"),
            ),
            "throughput/ops": MetricComparison(
                baseline_median=1200,
                baseline_spread=5,
                candidates=(
                    CandidateMetric(
                        median=1560,
                        spread=4,
                        verdict=band_verdict(verdict="improved", delta=30, n=4, usable_n=4),
                    ),
                ),
                meta=metric_meta("throughput/ops", direction="higher", gating=False),
            ),
        },
        candidates=[
            create_candidate(
                kinds=[
                    other_kind(
                        0,
                        1,
                        excluded=[Exclusion(metric="nan-delta/count", reason="undefined-ratio")],
                    )
                ]
            )
        ],
    )


def _two_candidate_result() -> ComparisonResult:
    return create_comparison_result(
        candidates=[
            create_candidate(label="perf/simd-decode", kinds=[other_kind(-12.4, 3, band=30)]),
            create_candidate(
                label="perf/lut-decode",
                kinds=[
                    other_kind(
                        1.2,
                        2,
                        band=30,
                        excluded=[Exclusion(metric="encode#time", reason="unstable")],
                    )
                ],
            ),
        ],
        metrics={
            "decode/text=digits#time": MetricComparison(
                baseline_median=1735,
                baseline_spread=1,
                candidates=(
                    CandidateMetric(
                        median=1425,
                        spread=1,
                        verdict=permutation_verdict(verdict="improved", delta=-17.9, p=0.002),
                    ),
                    CandidateMetric(
                        median=1698,
                        spread=2,
                        verdict=permutation_verdict(verdict="no-signal", delta=-2.1, p=0.32),
                    ),
                ),
                meta=metric_meta("decode/text=digits#time", unit="ns"),
            ),
            "encode#time": MetricComparison(
                baseline_median=914,
                baseline_spread=1,
                candidates=(
                    CandidateMetric(
                        median=934,
                        spread=1,
                        verdict=permutation_verdict(verdict="regressed", delta=2.2, p=0.002),
                    ),
                    CandidateMetric(
                        median=1200,
                        spread=12,
                        verdict=band_verdict(
                            verdict="unstable",
                            delta=31.3,
                            n=4,
                            usable_n=4,
                            noise_pct=30,
                            noise_abs=30,
                        ),
                    ),
                ),
                meta=metric_meta("encode#time", unit="ns"),
            ),
            "encode#memory": MetricComparison(
                baseline_median=49152,
                baseline_spread=0,
                candidates=(
                    CandidateMetric(
                        median=45261,
                        spread=0,
                        verdict=exact_verdict(verdict="improved", delta=-7.9),
                    ),
                    CandidateMetric(),
                ),
                meta=metric_meta("encode#memory", exact=True, unit="bytes"),
            ),
        },
    )


@pytest.mark.parametrize(
    "make_result",
    [
        pytest.param(_one_kind_result, id="flat-grouped-plain"),
        pytest.param(_degenerate_result, id="flat-degenerate-plain"),
        pytest.param(_two_candidate_result, id="flat-two-candidates-plain"),
        pytest.param(two_kind_result, id="sectioned-single-candidate-plain"),
        pytest.param(grouped_comparison, id="sectioned-multi-candidate-plain"),
        pytest.param(
            _non_gating_two_candidate_result, id="flat-two-candidates-informational-plain"
        ),
        pytest.param(partial(mixed_methods_result, n=10), id="flat-mixed-methods-plain"),
    ],
)
def test_render_report_when_rendered_does_match_its_golden(
    make_result: Callable[[], ComparisonResult], snapshot: SnapshotAssertion
):
    report = render_report(make_result(), ReportOptions(color=False))

    assert report.split("\n") == snapshot


# ---------------------------------------------------------------------------
# element styling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make_result", "needle", "marker", "expected"),
    [
        pytest.param(
            two_kind_result,
            "geomean · entity",
            "-3.1%",
            sgr_for(EMPHASIZED_DIRECTION_STYLES["improved"]),
            id="improving-group-geomean",
        ),
        pytest.param(
            _per_candidate_geomean_result,
            "geomean · time",
            "-12.0%",
            sgr_for(EMPHASIZED_DIRECTION_STYLES["improved"]),
            id="improving-candidate-geomean",
        ),
    ],
)
def test_render_report_when_colored_does_style_an_improving_geomean_as_improved(
    make_result: Callable[[], ComparisonResult], needle: str, marker: str, expected: list[str]
):
    line = line_containing(render_report(make_result(), ReportOptions(color=True)), needle)

    assert styles_at(line, marker) == expected


# ---------------------------------------------------------------------------
# run header and column labels
# ---------------------------------------------------------------------------


def test_render_report_when_header_override_given_does_replace_the_compare_header():
    result = create_comparison_result()

    report = render_report(result, ReportOptions(header="iteration 3 · experiment vs baseline"))

    assert table_region(report)[:2] == [
        "iteration 3 · experiment vs baseline",
        METRIC_COLUMN_HEADER,
    ]


_OVERFLOWING_LABEL = "feature/entity-spawn-fastpath"


def test_render_report_when_variant_label_overflows_does_truncate_it():
    result = create_comparison_result(
        baseline_label="main",
        candidates=[create_candidate(label=_OVERFLOWING_LABEL)],
    )
    shown = truncate_labels(["main", _OVERFLOWING_LABEL])[1]

    output = render_report(result)

    header = output.split("\n")[0]
    assert shown in header
    assert shown in stripped_cells(line_starting_with(output, METRIC_COLUMN_HEADER))


# ---------------------------------------------------------------------------
# versions
# ---------------------------------------------------------------------------


def test_render_report_when_variants_report_versions_does_list_each_under_the_header():
    result = create_comparison_result(
        baseline_versions=["node 26.12.1", "bun 1.3.0"],
        candidates=[
            create_candidate(label="silent"),
            create_candidate(label="newer", versions=["node 26.15.0"]),
        ],
    )

    report = render_report(result, ReportOptions(header="run header"))

    assert table_region(report)[:4] == [
        "run header",
        "main: node 26.12.1, bun 1.3.0",
        "newer: node 26.15.0",
        METRIC_COLUMN_HEADER,
    ]


def test_render_report_when_variant_with_version_has_long_label_does_shorten_it_as_the_table_does():
    result = create_comparison_result(
        candidates=[create_candidate(label=_OVERFLOWING_LABEL, versions=["node 26.12.1"])]
    )
    shown = truncate_labels(["main", _OVERFLOWING_LABEL])[1]

    report = render_report(result)

    assert report.split("\n")[1] == f"{shown}: node 26.12.1"


def test_render_report_when_label_or_version_holds_markup_does_print_it_literally():
    result = create_comparison_result(
        baseline_label="a\\[1]", baseline_versions=["[bold]node", "bun\\"]
    )

    report = render_report(result)

    assert report.split("\n")[1] == "a\\[1]: [bold]node, bun\\"


# ---------------------------------------------------------------------------
# envs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", [pytest.param("release", id="plain"), pytest.param("[bold]lts\\[1]", id="markup")]
)
def test_render_report_when_variants_share_one_env_does_name_it_once_in_the_header(name: str):
    env = Env(name=name, vars={})
    result = create_comparison_result(
        baseline_env=env,
        baseline_versions=["node 26.12.1"],
        candidates=[create_candidate(label=label, env=env) for label in ("first", "second")],
    )

    report = render_report(result)

    assert report.split("\n")[0].count(name) == 1
    assert report.count(name) == 1


@pytest.mark.parametrize(
    "candidate_env",
    [
        pytest.param(Env(name="bare", vars={}), id="shared-env"),
        pytest.param(Env(name="other", vars={}), id="several-envs"),
        pytest.param(None, id="only-baseline-has-one"),
    ],
)
def test_render_report_when_no_variant_under_an_env_names_a_version_does_end_with_a_hint_about_it(
    candidate_env: Env | None,
):
    result = create_comparison_result(
        baseline_env=Env(name="bare", vars={}), candidates=[create_candidate(env=candidate_env)]
    )
    _, body_without_envs = render_report(create_comparison_result()).split("\n", maxsplit=1)

    _, body = render_report(result).split("\n", maxsplit=1)

    hint = body.removeprefix(body_without_envs).strip()
    assert body.startswith(body_without_envs)
    assert hint
    assert "\n" not in hint


@pytest.mark.parametrize(
    ("baseline_versions", "candidate_versions"),
    [
        pytest.param(["node 26.12.1"], [], id="only-baseline-names-one"),
        pytest.param([], ["node 26.12.1"], id="only-candidate-names-one"),
    ],
)
def test_render_report_when_a_variant_under_an_env_names_a_version_does_render_as_without_envs(
    baseline_versions: list[str], candidate_versions: list[str]
):
    def result_for(baseline_env: Env | None, candidate_env: Env | None) -> ComparisonResult:
        return create_comparison_result(
            baseline_env=baseline_env,
            baseline_versions=baseline_versions,
            candidates=[create_candidate(env=candidate_env, versions=candidate_versions)],
        )

    without_envs = render_report(result_for(None, None))

    report = render_report(
        result_for(
            Env(name="release", vars={"NODE_ENV": "production"}),
            Env(name="debug", vars={"NODE_ENV": "development"}),
        )
    )

    assert report == without_envs


@pytest.mark.parametrize(
    "candidate_env",
    [
        pytest.param(Env(name="old", vars={"API_TOKEN": "maple"}), id="shared-env"),
        pytest.param(Env(name="new", vars={"API_TOKEN": "cedar"}), id="several-envs"),
    ],
)
def test_render_report_when_no_variant_under_an_env_names_a_version_does_not_print_their_variables(
    candidate_env: Env,
):
    result = create_comparison_result(
        baseline_env=Env(name="old", vars={"API_TOKEN": "maple"}),
        candidates=[create_candidate(env=candidate_env)],
    )

    report = render_report(result, ReportOptions(verbose=True))

    assert [text for text in ("API_TOKEN", "maple", "cedar") if text in report] == []


# ---------------------------------------------------------------------------
# measurement report — golden
# ---------------------------------------------------------------------------


def test_render_measure_report_when_rendered_does_match_its_golden(snapshot: SnapshotAssertion):
    report = render_measure_report(two_kind_measurement(), ReportOptions(color=False))

    assert report.split("\n") == snapshot
