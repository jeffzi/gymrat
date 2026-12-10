"""Tests for the ``gymrat probe`` command wiring.

These drive the command through :class:`typer.testing.CliRunner` against a real
scratch repository, a real session log, and the real ``probe_session`` engine.
The one seam replaced is the measurement engine — it shells out to the
consumer's bench script, which no test here can run — so the command trace is
exercised end to end. The engine's own refusals and scoping are pinned in
``tests/loop/test_probe.py``; the budget trailer and tight-budget warning in
``tests/cli/test_budget_report.py``; the shared session and supervised-run
guards in ``tests/session/test_store.py`` and ``tests/cli/test_supervised.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gymrat.cli.app import app
from gymrat.cli.commands.probe import render_probe_report
from gymrat.report.style import VERDICT_STYLES
from gymrat.report.types import ReportOptions
from tests._ansi import strip_ansi
from tests.cli._runner import (
    runner,
)
from tests.cli._session import (
    open_probe_session,
)
from tests.loop._probe import (
    MeasureRecorder,
    install_measure,
    measurement,
)
from tests.report._assertions import (
    delta_cell,
    line_containing,
    sgr_for,
    styles_at,
)
from tests.report._probes import golden_probe, probe_metric, probe_result
from tests.session.records._fixtures import (
    last_command_record,
)

if TYPE_CHECKING:
    from syrupy.assertion import SnapshotAssertion

    from gymrat.loop.probe import ProbeResult
    from gymrat.model import Direction


@pytest.fixture
def measure(monkeypatch: pytest.MonkeyPatch) -> MeasureRecorder:
    """The stubbed measurement engine, answering a canned result."""
    return install_measure(monkeypatch, measurement(adapter="metric-lines"))


@pytest.fixture
def probe_repo(repo: str) -> str:
    """A scratch repo with an open session and a recorded baseline."""
    open_probe_session(repo)
    return repo


# ---------------------------------------------------------------------------
# command trace
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("measure")
def test_probe_command_when_run_bare_does_trace_no_names(probe_repo: str):
    result = runner.invoke(app, ["probe"])

    assert result.exit_code == 0
    assert last_command_record(probe_repo).args == {"names": []}


# ---------------------------------------------------------------------------
# run header
# ---------------------------------------------------------------------------


def test_render_probe_report_when_names_given_does_reflect_scope_in_the_header():
    result = probe_result(names=("total_ms", "decode large payload"))

    header = line_containing(render_probe_report(result), "gymrat probe")

    assert strip_ansi(header).endswith("total_ms, decode large payload")


@pytest.mark.parametrize(
    "names",
    [
        pytest.param(("total\\[1]",), id="backslash-before-bracket"),
        pytest.param(("decode", "total_ms\\"), id="name-ending-in-backslash"),
    ],
)
def test_render_probe_report_when_name_holds_backslash_does_print_it_exactly_in_the_header(
    names: tuple[str, ...],
):
    result = probe_result(names=names)

    header = line_containing(render_probe_report(result), "gymrat probe")

    assert strip_ansi(header).endswith(", ".join(names))


# ---------------------------------------------------------------------------
# color
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "delta_pct", "rendered", "codes"),
    [
        pytest.param(
            "higher",
            -10.0,
            "-10.0%",
            sgr_for(VERDICT_STYLES["regressed"]),
            id="higher-less-is-regressed",
        ),
        pytest.param(
            "lower",
            -10.0,
            "-10.0%",
            sgr_for(VERDICT_STYLES["improved"]),
            id="lower-faster-is-improved",
        ),
    ],
)
def test_render_probe_report_when_colored_does_paint_the_delta_by_its_direction(
    direction: Direction, delta_pct: float, rendered: str, codes: list[str]
):
    result = probe_result(
        metrics=[probe_metric("decode/time", delta_pct=delta_pct, direction=direction, unit="ns")]
    )

    row = line_containing(render_probe_report(result, ReportOptions(color=True)), "decode/time")

    assert styles_at(row, rendered) == codes


def _zero_reference_result(median: float, delta_pct: float | None) -> ProbeResult:
    """A probe of ``decode/time`` against a zero reference median."""
    return probe_result(
        metrics=[
            probe_metric(
                "decode/time", median=median, reference_median=0.0, delta_pct=delta_pct, unit="ns"
            )
        ]
    )


def test_render_probe_report_when_reference_zero_and_candidate_not_does_leave_the_delta_blank():
    result = _zero_reference_result(90.0, None)

    row = line_containing(render_probe_report(result, ReportOptions(color=True)), "decode/time")

    assert strip_ansi(delta_cell(row)).strip() == ""


def test_render_probe_report_when_reference_and_candidate_zero_does_show_an_unstyled_zero_delta():
    result = _zero_reference_result(0.0, 0.0)

    row = line_containing(render_probe_report(result, ReportOptions(color=True)), "decode/time")

    assert delta_cell(row).strip() == "0.0%"


# ---------------------------------------------------------------------------
# whole report — golden
# ---------------------------------------------------------------------------


def test_render_probe_report_when_rendered_does_match_its_golden(snapshot: SnapshotAssertion):
    report = render_probe_report(golden_probe(), ReportOptions(color=False))

    assert report.split("\n") == snapshot
