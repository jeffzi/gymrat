"""Behavioral tests for ``stop_session``.

Appending a stop record to the session log, with refusals for a gating block
and an already-stopped session, and the commands a refusal's hint points to.
The no-session, finalized, and unsettled refusals come from the shared session
guards, pinned in ``tests/session/test_store.py``.

Every test drives the real ``stop_session`` against a throwaway repository from
the shared ``create_scratch_repo`` factory, so the suite is order-independent
and safe under ``pytest-xdist`` / ``pytest-randomly``.
"""

import re

import pytest

from gymrat.loop.stop import stop_session
from gymrat.session.records import SessionLogRecord, StopRecord
from tests.loop._settle import (
    capture_error,
    gating_blocked_history,
    settling_record_of,
    start_with,
)
from tests.session.records._fixtures import (
    gate_block,
    iteration_record,
    log_records,
    settled_history,
    stop_record,
)


def _record_count(repo: str) -> int:
    """How many records the session log at ``repo`` currently holds."""
    return len(log_records(repo))


# ---------------------------------------------------------------------------
# when the session is open and settled
# ---------------------------------------------------------------------------


def test_stop_session_when_open_does_append_a_stop_record(repo: str):
    start_with(repo, settled_history())

    stop_session(repo, "switched to a different approach\nsecond line")

    record = settling_record_of(repo)
    assert isinstance(record, StopRecord)
    assert record.message == "switched to a different approach\nsecond line"


def test_stop_session_when_message_multiline_does_report_only_its_first_line(repo: str):
    start_with(repo, settled_history())

    result = stop_session(repo, "switched to a different approach\nsecond line")

    assert "switched to a different approach" in result.report
    assert "second line" not in result.report


# ---------------------------------------------------------------------------
# when the session cannot be stopped: blocked or already stopped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("history", "reason"),
    [
        pytest.param(gating_blocked_history(), "gating-block", id="gating-block-stands"),
        pytest.param((*settled_history(), stop_record()), "already-stopped", id="already-stopped"),
    ],
)
def test_stop_session_when_session_cannot_be_stopped_does_refuse_writing_no_record(
    repo: str, history: tuple[SessionLogRecord, ...], reason: str
):
    start_with(repo, history)
    before = _record_count(repo)

    error = capture_error(lambda: stop_session(repo, "done"))

    assert error.reason == reason
    assert _record_count(repo) == before


def test_stop_session_when_nothing_measured_follows_block_does_name_blocked_iteration(repo: str):
    start_with(repo, (*gating_blocked_history(), gate_block(2, "nothing-measured")))

    error = capture_error(lambda: stop_session(repo, "done"))

    assert "Iteration 1 " in str(error)


@pytest.mark.parametrize(
    ("history", "commands"),
    [
        pytest.param(gating_blocked_history(), {"discard", "iterate"}, id="gating-block-stands"),
        pytest.param((iteration_record(seq=1),), {"keep", "discard"}, id="iteration-unsettled"),
    ],
)
def test_stop_session_when_refused_does_hint_only_the_commands_that_clear_the_refusal(
    repo: str, history: tuple[SessionLogRecord, ...], commands: set[str]
):
    start_with(repo, history)

    error = capture_error(lambda: stop_session(repo, "done"))

    assert set(re.findall(r"gymrat (\w+)", error.hint or "")) == commands
