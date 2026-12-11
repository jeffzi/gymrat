"""Tests for the ``gymrat measure`` command wiring.

These drive the command through :class:`typer.testing.CliRunner` on a real bench
script: config resolution and the measurement engine run for real. They cover
the optional target defaulting to ``.``, the ``--record`` flag that appends the
run to an open session log as a baseline, and the command trace.
The budget time-left line and the tight-budget warning come from the shared
``emit_report`` path, pinned in ``tests/cli/test_budget_report.py``.
"""

import json
from pathlib import Path

import pytest

from gymrat.cli.app import app
from gymrat.session.records import BaselineRecord, CommandRecord
from tests._git import EMIT_ONE_BENCH, write_committed_bench
from tests.cli._runner import (
    runner,
)
from tests.cli._session import (
    close_session_with_one_keep,
    open_session,
    write_bench_config,
)
from tests.loop._settle import CHECKS
from tests.session.records._fixtures import (
    SESSION_ID,
    last_command_record,
    records_of_type,
    session_record,
)

# ---------------------------------------------------------------------------
# target defaulting
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_in_non_repo")
def test_measure_when_no_target_given_does_measure_the_current_directory():
    Path("bench.sh").write_text(EMIT_ONE_BENCH, encoding="utf-8")

    result = runner.invoke(
        app, ["measure", "--bench", "sh bench.sh", "--samples", "2", "--format", "json"]
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["label"] == Path.cwd().name


# ---------------------------------------------------------------------------
# --record
# ---------------------------------------------------------------------------


@pytest.fixture
def record_repo(repo: str) -> str:
    """A scratch git repo, chdir'd into, with a committed bench and an open session."""
    write_committed_bench(repo, EMIT_ONE_BENCH)
    open_session(repo)
    return repo


def test_measure_when_record_and_open_session_does_record_the_run_as_a_baseline(
    record_repo: str,
):
    result = runner.invoke(
        app, ["measure", "build=main", "--bench", "sh bench.sh", "--samples", "2", "--record"]
    )

    assert result.exit_code == 0
    assert len(records_of_type(record_repo, BaselineRecord)) == 1


@pytest.mark.usefixtures("record_repo")
def test_measure_when_record_and_text_format_does_print_note_on_stdout():
    result = runner.invoke(
        app, ["measure", "build=main", "--bench", "sh bench.sh", "--samples", "2", "--record"]
    )

    assert result.exit_code == 0
    assert SESSION_ID in result.stdout


@pytest.mark.usefixtures("record_repo")
def test_measure_when_record_and_json_format_does_route_note_to_stderr():
    result = runner.invoke(
        app,
        [
            "measure",
            "main",
            "--bench",
            "sh bench.sh",
            "--samples",
            "2",
            "--record",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0
    assert SESSION_ID not in result.stdout
    assert SESSION_ID in result.stderr


def test_measure_when_no_record_flag_does_leave_open_session_untouched(record_repo: str):
    result = runner.invoke(app, ["measure", "main", "--bench", "sh bench.sh", "--samples", "2"])

    assert result.exit_code == 0
    non_command = records_of_type(record_repo, CommandRecord, matching=False)
    assert non_command == [session_record()]


def test_measure_when_record_and_session_finalized_does_refuse_as_finalized(repo: str):
    close_session_with_one_keep(repo)
    write_bench_config(repo, checks=CHECKS)

    result = runner.invoke(app, ["measure", "main", "--bench", "sh bench.sh", "--record"])

    assert result.exit_code == 2
    assert last_command_record(repo).reason == "finalized"


# ---------------------------------------------------------------------------
# command trace — args and exit recording
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "traced"),
    [
        pytest.param(["main"], {"target": "main"}, id="bare-ref"),
        pytest.param(
            ["build=main", "--record"],
            {"target": "build", "record": True},
            id="recorded",
        ),
    ],
)
def test_measure_when_success_does_record_the_resolved_target_with_only_the_flags_given(
    argv: list[str],
    traced: dict[str, object],
    record_repo: str,
):
    write_bench_config(record_repo, bench="sh bench.sh", samples=2)

    result = runner.invoke(app, ["measure", *argv])

    assert result.exit_code == 0
    assert last_command_record(record_repo).args == traced
