"""Tests for the ``gymrat probe`` command wiring.

These drive the command through :class:`typer.testing.CliRunner` against a real
scratch repository, a real session log, a real bench script and the real
``probe_session`` engine, so the command trace is exercised end to end. The
engine's own refusals and scoping are pinned in ``tests/loop/test_probe.py``; the
budget trailer and tight-budget warning in ``tests/cli/test_budget_report.py``;
the shared session and supervised-run guards in ``tests/session/test_store.py``
and ``tests/cli/test_supervised.py``.
"""

import pytest

from gymrat.cli.app import app
from tests._git import EMIT_ONE_BENCH, write_committed_bench
from tests.cli._runner import runner
from tests.cli._session import write_bench_config
from tests.loop._probe import BASELINE_SAMPLES
from tests.loop._settle import start_with
from tests.session.records._fixtures import baseline_record, last_command_record


@pytest.fixture
def probe_repo(repo: str) -> str:
    """A scratch repo with a committed bench, an open session and a recorded baseline."""
    write_committed_bench(repo, EMIT_ONE_BENCH)
    start_with(repo, (baseline_record(samples=BASELINE_SAMPLES),))
    write_bench_config(repo, bench="sh bench.sh", samples=2)
    return repo


# ---------------------------------------------------------------------------
# command trace
# ---------------------------------------------------------------------------


def test_probe_command_when_run_bare_does_trace_no_names(probe_repo: str):
    result = runner.invoke(app, ["probe"])

    assert result.exit_code == 0
    assert last_command_record(probe_repo).args == {"names": []}
