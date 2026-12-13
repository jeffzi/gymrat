"""Tests for the ``gymrat compare`` command wiring.

These drive the command through :class:`typer.testing.CliRunner` against refs of
a scratch repository whose bench script differs per branch, so config
resolution and the compare engine run for real. They cover the fail-on gate
tripping to exit 1, the refusal of a candidate it had nothing to judge, the
empty-geomean warning, what ``--env`` compares and refuses, the missing
positionals, and the command trace. The fail-on gate evaluation is
also driven directly. The budget time-left line and
the tight-budget warning come from the shared ``emit_report`` path, pinned in
``tests/cli/test_budget_report.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gymrat.cli.app import app
from gymrat.cli.commands.compare import should_fail_gate
from gymrat.report.types import (
    GeomeanFailOn,
    RegressedFailOn,
)
from tests._ansi import strip_ansi, warning_lines
from tests._git import emit_bench, run_git
from tests._rich import unwrap_panel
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

#: A bench that reports only ``y``, a metric ``main`` never reports, so nothing pairs.
_RENAMED_BENCH = "#!/bin/sh\necho 'METRIC y=10'\n"

#: A bench that reports ``main``'s metric beside one ``main`` never reports.
_WIDER_BENCH = emit_bench(10) + "echo 'METRIC y=10'\n"

#: The envs the config of ``envs_repo`` defines, each one's ``LEVEL`` by its name.
_LEVELS = {"small": "1", "medium": "2", "large": "3"}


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


def _messages(stderr: str) -> str:
    """The text of ``stderr`` outside its ``[HH:MM:SS]`` progress lines, which name every target."""
    lines = strip_ansi(stderr).splitlines()
    return unwrap_panel("\n".join(line for line in lines if not line.startswith("[")))


@pytest.fixture
def compare_repo(repo: str) -> str:
    """A repo whose ``main`` reports ``x`` as 10, with one branch per way a candidate compares to it.

    ``cand`` reports the same reading, ``slower`` reports 20, ``noisy`` is too
    unstable to judge, ``renamed`` reports only the metric ``y``, and ``wider``
    reports both ``x`` and ``y``.

    The session is open so the command has a log to trace into, and the config
    names the bench and a tight unstable threshold.
    """
    _commit_bench(repo, emit_bench(10), "bench")
    run_git(["branch", "cand"], repo)
    _branch_with_bench(repo, "slower", emit_bench(20))
    _branch_with_bench(repo, "noisy", _NOISY_BENCH)
    _branch_with_bench(repo, "renamed", _RENAMED_BENCH)
    _branch_with_bench(repo, "wider", _WIDER_BENCH)
    open_session(repo)
    write_config(Path(repo), {"bench": "sh bench.sh", "unstable_noise_pct": 10})
    return repo


@pytest.fixture
def envs_repo(repo: str) -> str:
    """A repo with an open session, whose bench reports an env's ``LEVEL`` as ``x``."""
    unclosed = '#!/bin/sh\necho "METRIC x=${LEVEL:-7'
    _commit_bench(repo, unclosed + '}"\n', "bench")
    # ``main`` reports the level as is. The uncommitted edit reports ten times the
    # level, so a reading tells which of the two ran.
    Path(repo, "bench.sh").write_text(unclosed + '}0"\n', encoding="utf-8")
    open_session(repo)
    envs = {name: {"vars": {"LEVEL": level}} for name, level in _LEVELS.items()}
    write_config(Path(repo), {"bench": "sh bench.sh", "env": envs})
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
    assert result.exit_code == 0
    assert all(label in warning for label, warning in zip(named, warnings, strict=True))


# ---------------------------------------------------------------------------
# fail-on gate with nothing to judge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_on", ["regressed", "geomean:2"])
@pytest.mark.usefixtures("compare_repo")
def test_compare_when_fail_on_has_nothing_to_judge_does_exit_two_naming_only_those_candidates(
    fail_on: str,
):
    targets = ["main", "gone1=renamed", "judged=wider", "gone2=renamed"]

    result = runner.invoke(app, ["compare", *targets, "--fail-on", fail_on])

    messages = _messages(result.stderr)
    assert result.exit_code == 2
    assert [label for label in ("gone1", "judged", "gone2") if label in messages] == [
        "gone1",
        "gone2",
    ]


@pytest.mark.parametrize("output_format", ["text", "json"])
@pytest.mark.usefixtures("compare_repo")
def test_compare_when_fail_on_has_nothing_to_judge_does_print_the_report_of_a_run_without_it(
    output_format: str,
):
    argv = ["compare", "main", "slower", "renamed", "--format", output_format]
    without_flag = runner.invoke(app, argv)

    result = runner.invoke(app, [*argv, "--fail-on", "regressed", "--fail-on", "geomean:2"])

    assert result.exit_code == 2
    assert result.stdout == without_flag.stdout != ""


def test_compare_when_only_informational_metrics_paired_does_exit_two_under_fail_on(
    compare_repo: str,
):
    write_config(Path(compare_repo), {"bench": "sh bench.sh", "metrics": {"x": {"gating": False}}})

    result = runner.invoke(app, ["compare", "main", "slower", "--fail-on", "regressed"])

    assert result.exit_code == 2
    assert "slower" in _messages(result.stderr)


def test_compare_when_another_candidate_regressed_does_record_the_refusal_over_the_gate_trip(
    compare_repo: str,
):
    result = runner.invoke(
        app, ["compare", "main", "slower", "gone=renamed", "--fail-on", "regressed"]
    )

    assert result.exit_code == 2
    cmd = last_command_record(compare_repo)
    assert (cmd.exit_code, cmd.reason) == (2, "nothing-compared")


@pytest.mark.usefixtures("compare_repo")
def test_compare_when_geomean_gate_refuses_a_candidate_does_warn_only_about_the_unstable_one():
    result = runner.invoke(
        app, ["compare", "main", "gone=renamed", "empty=noisy", "--fail-on", "geomean:2"]
    )

    warnings = warning_lines(result.stderr)
    assert result.exit_code == 2
    assert [("empty" in line, "gone" in line) for line in warnings] == [(True, False)]


@pytest.mark.usefixtures("compare_repo")
def test_compare_when_nothing_paired_without_fail_on_does_exit_zero_silently():
    result = runner.invoke(app, ["compare", "main", "gone=renamed"])

    assert result.exit_code == 0
    assert _messages(result.stderr) == ""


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
# --env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "medians"),
    [
        pytest.param([], [30, 10, 20], id="current-directory-by-default"),
        pytest.param(["main"], [3, 1, 2], id="given-target"),
    ],
)
@pytest.mark.usefixtures("envs_repo")
def test_compare_when_envs_given_does_compare_them_on_one_target_in_flag_order(
    target: list[str], medians: list[int]
):
    flags = ["--env", "large", "--env", "small", "--env", "medium"]

    result = runner.invoke(app, ["compare", *target, *flags, "--format", "json"])

    assert result.exit_code == 0, result.stderr
    doc = json.loads(result.stdout)
    metric = doc["metrics"]["x"]
    assert [variant["label"] for variant in (doc["baseline"], *doc["candidates"])] == [
        "large",
        "small",
        "medium",
    ]
    assert [variant["median"] for variant in (metric["baseline"], *metric["candidates"])] == medians


def test_compare_when_targets_share_one_env_does_judge_each_against_the_first_under_it(
    envs_repo: str,
):
    argv = ["compare", "main", ".", "edited=.", "--env", "large", "--format", "json"]

    result = runner.invoke(app, argv)

    assert result.exit_code == 0, result.stderr
    doc = json.loads(result.stdout)
    metric = doc["metrics"]["x"]
    assert [variant["label"] for variant in (doc["baseline"], *doc["candidates"])] == [
        "main",
        Path(envs_repo).name,
        "edited",
    ]
    assert [variant["median"] for variant in (metric["baseline"], *metric["candidates"])] == [
        3,
        30,
        30,
    ]


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        pytest.param(["--env", "small"], ["small"], id="single-env-without-a-target"),
        pytest.param(["main", "--env", "small"], ["small"], id="single-env-on-one-target"),
        pytest.param(
            ["main", "HEAD", "--env", "small", "--env", "large"],
            ["small", "large"],
            id="several-envs-on-several-targets",
        ),
        pytest.param(
            ["main", "--env", "small", "--env", "large", "--env", "small"],
            ["small"],
            id="repeated-env",
        ),
        pytest.param(
            ["main", "HEAD", "--env", "small", "--env", "small"],
            ["small"],
            id="repeated-env-on-several-targets",
        ),
        pytest.param(
            ["old=main", "--env", "small", "--env", "large"],
            ["old=main"],
            id="labeled-target",
        ),
    ],
)
def test_compare_when_envs_misused_does_exit_two_naming_the_culprits(
    argv: list[str], named: list[str], envs_repo: str
):
    # A ref of that very name would bench if the label were not refused.
    run_git(["branch", "old=main"], envs_repo)

    result = runner.invoke(app, ["compare", *argv])

    messages = _messages(result.stderr)
    assert result.exit_code == 2
    assert [name for name in named if name not in messages] == []


@pytest.mark.usefixtures("envs_repo")
def test_compare_when_env_undefined_does_exit_two_listing_the_defined_ones():
    result = runner.invoke(app, ["compare", "--env", "small", "--env", "banana"])

    messages = _messages(result.stderr)
    assert result.exit_code == 2
    assert [name for name in ("banana", *_LEVELS) if name not in messages] == []


@pytest.mark.parametrize(
    ("name", "table"),
    [
        pytest.param("banana", "[env.banana]", id="bare-name"),
        pytest.param("node-26.15", '[env."node-26.15"]', id="name-with-a-dot"),
        pytest.param("a\x7fb", '[env."a\\u007fb"]', id="name-with-a-delete-character"),
    ],
)
def test_compare_when_config_defines_no_env_does_exit_two_naming_the_table_to_add(
    name: str, table: str, repo: str
):
    write_config(Path(repo), {"bench": "sh bench.sh"})

    result = runner.invoke(app, ["compare", "--env", name, "--env", "cherry"])

    assert result.exit_code == 2
    assert table in _messages(result.stderr)


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        pytest.param("NODE_VERSION=26", "NODE_VERSION=26", id="assignment"),
        pytest.param(" ", '" "', id="blank"),
        pytest.param("maple\ncedar", '"maple\\ncedar"', id="line-break"),
    ],
)
@pytest.mark.usefixtures("envs_repo")
def test_compare_when_env_value_cannot_be_a_name_does_exit_two_naming_it_not_the_defined_ones(
    value: str, shown: str
):
    result = runner.invoke(app, ["compare", "--env", value, "--env", "cherry"])

    messages = _messages(result.stderr)
    assert result.exit_code == 2
    assert shown in messages
    # An undefined env lists the defined ones; a value no config can define must not.
    assert [name for name in _LEVELS if name in messages] == []


# ---------------------------------------------------------------------------
# missing positionals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "missing"),
    [
        pytest.param([], "'BASELINE'", id="no-target"),
        pytest.param(["main"], "'CANDIDATES", id="baseline-alone"),
    ],
)
@pytest.mark.usefixtures("envs_repo")
def test_compare_when_a_side_is_missing_without_envs_does_exit_two_naming_it(
    argv: list[str], missing: str
):
    result = runner.invoke(app, ["compare", *argv])

    assert result.exit_code == 2
    # ``missing`` keeps its quote: the usage line also holds the bare name.
    assert missing in _messages(result.stderr)


# ---------------------------------------------------------------------------
# command trace — args and exit recording
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "traced"),
    [
        pytest.param(
            ["main", "--env", "large", "--env", "small"],
            {"target": "main", "envs": ["large", "small"]},
            id="several-envs-on-one-target",
        ),
        pytest.param(
            ["main", "edited=.", "--env", "large"],
            {"baseline": "main", "candidates": ["edited"], "envs": ["large"]},
            id="one-env-shared-by-targets",
        ),
    ],
)
def test_compare_when_envs_given_does_record_their_names_without_variables(
    argv: list[str], traced: dict[str, object], envs_repo: str
):
    result = runner.invoke(app, ["compare", *argv])

    assert result.exit_code == 0, result.stderr
    assert last_command_record(envs_repo).args == traced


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
