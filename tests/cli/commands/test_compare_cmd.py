"""Tests for the ``gymrat compare`` command wiring.

These drive the command through :class:`typer.testing.CliRunner` against refs of
a scratch repository whose bench script differs per branch, so config
resolution and the compare engine run for real. They cover the fail-on gate
tripping to exit 1, the empty-geomean warning, and the command trace. The
fail-on gate evaluation is also driven directly. The budget time-left line and
the tight-budget warning come from the shared ``emit_report`` path, pinned in
``tests/cli/test_budget_report.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gymrat.cli.app import app
from gymrat.cli.commands.compare import should_fail_gate
from gymrat.report.types import (
    GeomeanFailOn,
    RegressedFailOn,
)
from tests._ansi import warning_lines
from tests._git import emit_bench, run_git
from tests.cli._runner import (
    runner,
)
from tests.cli._session import (
    open_session,
)
from tests.config._toml import write_config
from tests.report._comparisons import (
    create_candidate,
    create_comparison_result,
    other_kind,
    permutation_metric,
)
from tests.session.records._fixtures import last_command_record

#: A bench whose readings alternate between 1 and 19 around the baseline's 10, so
#: the metric is too noisy to judge under the tight unstable threshold below.
_NOISY_BENCH = (
    "#!/bin/sh\n"
    "n=$(cat .n 2>/dev/null || echo 0); n=$((n + 1)); echo $n > .n\n"
    "if [ $((n % 2)) = 0 ]; then echo 'METRIC x=1'; else echo 'METRIC x=19'; fi\n"
)


def _commit_bench(repo: str, script: str, message: str) -> None:
    """Commit ``script`` as ``bench.sh`` on the branch checked out in ``repo``."""
    Path(repo, "bench.sh").write_text(script, encoding="utf-8")
    run_git(["add", "bench.sh"], repo)
    run_git(["commit", "-m", message], repo)


def _branch_with_bench(repo: str, branch: str, script: str) -> None:
    """Create ``branch`` from ``main`` carrying ``script`` as its bench, then return to ``main``."""
    run_git(["switch", "-c", branch], repo)
    _commit_bench(repo, script, branch)
    run_git(["switch", "main"], repo)


@pytest.fixture
def compare_repo(repo: str) -> str:
    """A repo whose ``main`` reports 10, with ``slower`` (20), ``noisy`` and ``cand`` (10) branches.

    The session is open so the command has a log to trace into, and the config
    names the bench and a tight unstable threshold.
    """
    _commit_bench(repo, emit_bench(10), "bench")
    run_git(["branch", "cand"], repo)
    _branch_with_bench(repo, "slower", emit_bench(20))
    _branch_with_bench(repo, "noisy", _NOISY_BENCH)
    open_session(repo)
    write_config(Path(repo), {"bench": "sh bench.sh", "unstable_noise_pct": 10})
    return repo


# ---------------------------------------------------------------------------
# fail-on gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fail_on", "named"),
    [
        pytest.param("geomean:2", ["empty"], id="geomean-gate-names-the-empty-candidate"),
        pytest.param("regressed", [], id="no-geomean-gate-stays-silent"),
    ],
)
@pytest.mark.usefixtures("compare_repo")
def test_compare_when_a_candidate_has_no_stable_gating_metric_does_warn_only_under_a_geomean_gate(
    fail_on: str, named: list[str]
):
    result = runner.invoke(app, ["compare", "main", "empty=noisy", "ok=main", "--fail-on", fail_on])

    warnings = warning_lines(result.stderr)
    assert all(label in warning for label, warning in zip(named, warnings, strict=True))


# ---------------------------------------------------------------------------
# should_fail_gate
# ---------------------------------------------------------------------------


_REGRESSED_GATING = {"m/time": permutation_metric(verdict="regressed", delta=4, gating=True)}


@pytest.mark.parametrize(
    ("conditions", "result_args", "expected"),
    [
        pytest.param(
            (),
            {"metrics": _REGRESSED_GATING, "candidates": [create_candidate()]},
            False,
            id="no-conditions",
        ),
        pytest.param(
            (RegressedFailOn(),),
            {"metrics": _REGRESSED_GATING, "candidates": [create_candidate()]},
            True,
            id="regressed-gating-metric",
        ),
        pytest.param(
            (RegressedFailOn(),),
            {
                "metrics": {
                    "m/time": permutation_metric(verdict="regressed", delta=4, gating=False)
                },
                "candidates": [create_candidate()],
            },
            False,
            id="regression-non-gating",
        ),
        pytest.param(
            (GeomeanFailOn(pct=2.0, text="geomean:2"),),
            {"candidates": [create_candidate(kinds=[other_kind(5.0, 3)])]},
            True,
            id="geomean-above-threshold",
        ),
        pytest.param(
            (GeomeanFailOn(pct=99.0, text="geomean:99"), RegressedFailOn()),
            {
                "metrics": _REGRESSED_GATING,
                "candidates": [create_candidate(kinds=[other_kind(1.0, 3)])],
            },
            True,
            id="tripping-condition-after-a-quiet-one",
        ),
    ],
)
def test_should_fail_gate_when_evaluated_does_trip_only_on_a_matching_gating_condition(
    conditions: tuple[RegressedFailOn | GeomeanFailOn, ...],
    result_args: dict[str, Any],
    expected: bool,
):
    result = create_comparison_result(**result_args)

    assert should_fail_gate(conditions, result) is expected


# ---------------------------------------------------------------------------
# command trace — args and exit recording
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "traced"),
    [
        pytest.param(
            ["main", "cand", "--fail-on", "regressed", "--fail-on", "geomean:99.5"],
            {
                "baseline": "main",
                "candidates": ["cand"],
                "fail_on": "regressed,geomean:99.5",
            },
            id="regressed-and-geomean-fail-on",
        ),
        pytest.param(
            ["main", "cand", "--fail-on", "geomean:1000000"],
            {"baseline": "main", "candidates": ["cand"], "fail_on": "geomean:1000000"},
            id="geomean-fail-on-as-typed",
        ),
        pytest.param(
            ["before=main", "after=cand"],
            {"baseline": "before", "candidates": ["after"]},
            id="labeled-targets",
        ),
    ],
)
def test_compare_when_success_does_record_trace_with_only_the_args_given(
    *,
    argv: list[str],
    traced: dict[str, object],
    compare_repo: str,
):
    result = runner.invoke(app, ["compare", *argv])

    assert result.exit_code == 0
    cmd = last_command_record(compare_repo)
    assert (cmd.exit_code, cmd.reason) == (0, None)
    assert cmd.args == traced


def test_compare_when_fail_on_trips_does_exit_one_as_a_fail_on_gate_trip(compare_repo: str):
    result = runner.invoke(app, ["compare", "main", "slower", "--fail-on", "regressed"])

    assert result.exit_code == 1
    cmd = last_command_record(compare_repo)
    assert (cmd.exit_code, cmd.reason) == (1, "fail-on")
