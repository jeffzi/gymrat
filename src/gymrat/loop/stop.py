"""Stop the current session: append a stop record without reverting or committing anything.

A stop records a closing report and marks the session as stopped. The session
stays open and the worktree is untouched. A stop needs a settled session, so
nothing is left to keep or discard: ``iterate`` continues the session and clears
the stopped state, and ``finalize`` after a stop is allowed.

Five states refuse a stop:

1. **No session** — ``require_open_session`` raises.
2. **Finalized** — ``require_open_session`` raises.
3. **Unsettled iteration** — the edit must be kept or discarded first.
4. **Standing gating block** — the blocked edit must be discarded, or fixed and
   measured again; a keep is refused while the block stands.
5. **Already stopped** — the log already ends on a stop; iterate to continue.
"""

from __future__ import annotations

from dataclasses import dataclass

from gymrat import utils
from gymrat.errors import GymratError
from gymrat.session.records import StopRecord
from gymrat.session.store import append_record, require_open_session, require_settled
from gymrat.utils import first_line

_SETTLE_VERB = "stopping"
"""What a stop refusal says the user was about to do."""


@dataclass(frozen=True, slots=True)
class StopResult:
    """What a stop produced: the log record and a human-readable report."""

    record: StopRecord
    report: str


def stop_session(root: str, message: str) -> StopResult:
    """Append a stop record to the open session's log.

    Args:
        root: The repository root containing the session.
        message: The reason to record for stopping the session.

    Returns:
        The appended stop record (carrying its timestamp) and its one-line
        report.

    Raises:
        GymratError: When no session is open, when the session is finalized,
            when an iteration is unsettled, when a gating block stands, or
            when the log already ends on a stop.
    """
    required = require_open_session(root, "stopping the session")
    state = required.state

    require_settled(state, _SETTLE_VERB)

    if state.ends_on_gating_block:
        # A nothing-measured refusal after the block claims a later number but leaves the
        # block standing, so last_seq can point past the iteration the block refused.
        blocked = state.last_iteration
        blocked_seq = state.last_seq if blocked is None else blocked.seq
        msg = f"Iteration {blocked_seq} is blocked by a gating regression"
        raise GymratError(
            msg,
            hint=(
                "Fix the regression and run gymrat iterate, or run gymrat discard, "
                f"before {_SETTLE_VERB}."
            ),
            reason="gating-block",
        )

    if state.ends_on_stop:
        msg = "Already stopped"
        raise GymratError(
            msg,
            hint="Run iterate to continue the session.",
            reason="already-stopped",
        )

    at = utils.now_ns()
    record = StopRecord(type="stop", at=at, message=message)
    append_record(required.jsonl_path, record)

    return StopResult(
        record=record,
        report=f"Stopped: {first_line(message)}",
    )
