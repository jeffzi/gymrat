"""Command-level tests for stop and for session commands writing to a closed stdout.

Each command is driven through :class:`typer.testing.CliRunner` against a
throwaway repository from the shared ``create_scratch_repo`` factory, so the
suite is order-independent and safe under ``pytest-xdist`` / ``pytest-randomly``.

The closed-stdout tests drive ``measure --record``, which runs a real bench
script against a real config, and ``supervise`` with the stdout reader gone.
The ``supervise`` test replaces one seam: the Claude driver, scripted to finish
the session in one turn (see :mod:`tests.cli.commands.supervise._seams`).
"""

import errno
import re

import pytest

from gymrat.cli.app import app
from tests._git import EMIT_ONE_BENCH, write_committed_bench
from tests.cli._runner import (
    FailingStdoutRunner,
    runner,
)
from tests.cli._session import (
    open_session,
)
from tests.cli.commands.supervise._seams import finishing_script, install_driver, ready_session

# ---------------------------------------------------------------------------
# the stop command
# ---------------------------------------------------------------------------


def test_stop_command_when_message_blank_does_exit_two(stop_repo: str):
    result = runner.invoke(app, ["stop", "-m", "   "])

    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# a closed stdout reader
# ---------------------------------------------------------------------------


#: A plain-mode progress line of the two-sample ``measure`` run below.
_MEASURE_PROGRESS_LINE = re.compile(r"\[\d{2}:\d{2}:\d{2}\] pass [12]/2 · main \(\d+s\)")

_PIPE_ERROR = "Broken pipe"

_CLOSED_STDOUT = FailingStdoutRunner(BrokenPipeError(errno.EPIPE, _PIPE_ERROR))


def test_measure_record_when_stdout_reader_closed_does_exit_zero_writing_only_its_progress(
    repo: str,
):
    write_committed_bench(repo, EMIT_ONE_BENCH)
    open_session(repo)

    result = _CLOSED_STDOUT.invoke(
        app, ["measure", "main", "--bench", "sh bench.sh", "--samples", "2", "--record"]
    )

    assert result.exit_code == 0
    stray = [
        line for line in result.stderr.splitlines() if not _MEASURE_PROGRESS_LINE.fullmatch(line)
    ]
    assert stray == []


def test_supervise_when_stdout_reader_closed_does_exit_zero_reporting_no_pipe_error(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    install_driver(monkeypatch, finishing_script(repo))

    result = _CLOSED_STDOUT.invoke(app, ["supervise", "optimize it", "--max-minutes", "10"])

    assert result.exit_code == 0
    assert _PIPE_ERROR not in result.stderr
