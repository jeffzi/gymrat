"""Tests for the Rich-free loop-summary text of the supervise dashboard."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gymrat.cli.supervise.text import loop_segments
from tests.cli.supervise._fixtures import read_result
from tests.session.records._fixtures import make_iteration, session_state

if TYPE_CHECKING:
    from gymrat.cli.supervise.text import LoopStyle
    from gymrat.session.schema import Outcome


# ---------------------------------------------------------------------------
# loop_segments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "expected_role"),
    [
        pytest.param("improved", "done", id="improved"),
        pytest.param("regressed", "regressed", id="regressed"),
        pytest.param("no-signal", "meta", id="no-signal"),
    ],
)
def test_loop_segments_when_last_iteration_has_an_outcome_does_style_its_delta_and_outcome_by_it(
    outcome: Outcome, expected_role: LoopStyle
):
    state = session_state(iteration_count=1, last_iteration=make_iteration(-3.2, outcome))

    segments = loop_segments(read_result(state), None)

    delta, _space, word = segments[-3:]
    assert (delta.text, delta.role, word.text, word.role) == (
        "-3.2%",
        expected_role,
        outcome,
        expected_role,
    )
