"""Tests for the ``gymrat doctor`` command wiring.

These drive the assembled app through :class:`typer.testing.CliRunner`, so the
report is built from the real config and rendered for real; doctor validates the
bench without running it. The exit-zero and JSON tests run from a scratch
directory whose ``gymrat.toml`` names a bench; the exit-one test runs from an
empty one, where no bench is configured. They cover the exit-code contract and
the JSON path. Color
precedence is pinned by the ``stderr_console`` and ``apply_command_flags`` tests
in ``tests/cli/test_console.py``.
"""

import json
from pathlib import Path

import pytest

from gymrat.cli.app import app
from tests.cli._runner import (
    runner,
)
from tests.config._toml import write_config


@pytest.fixture
def benched_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A non-repo directory, chdir'd into, whose ``gymrat.toml`` names a bench on PATH."""
    write_config(tmp_path, {"bench": "sh bench.sh"})
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# exit-code contract
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("benched_dir")
def test_doctor_when_no_check_fails_does_exit_zero():
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0


@pytest.mark.usefixtures("_in_non_repo")
def test_doctor_when_a_check_fails_does_exit_one():
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("benched_dir")
def test_doctor_when_format_json_does_write_the_json_document_once():
    result = runner.invoke(app, ["doctor", "--format", "json"])

    assert result.exit_code == 0
    assert isinstance(json.loads(result.stdout), dict)
