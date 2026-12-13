"""Tests for the baseline-measurement helper.

``measure_baseline`` runs one measurement through the engine and returns both
the measurement result and a baseline record built from it, without appending
anything to a session log. Only the bench process is faked: it prints the same
metric lines every round.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import create_autospec

from gymrat.loop.baseline import measure_baseline
from gymrat.sampling import VariantSpec
from gymrat.session.records import BaselineRecord
from gymrat.utils import now_ns
from tests._clock import install_monotonic_clock
from tests._exec_fixtures import SAMPLING_EXEC, expected_result, install_exec
from tests._pipeline import run_options

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from gymrat.exec import ExecResult


def test_measure_baseline_when_measured_does_build_the_record_from_the_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The clock stands still except while a bench command runs, which takes 250 ms.
    clock = install_monotonic_clock(monkeypatch)

    def bench_taking_250_ms(_call: int) -> ExecResult:
        clock.tick(250.0)
        return expected_result("METRIC latency=5\nMETRIC heap=6\n")

    install_exec(monkeypatch, SAMPLING_EXEC, bench_taking_250_ms)
    stamp_ns = 1_700_000_000_123_456_789
    monkeypatch.setattr("gymrat.utils.now_ns", create_autospec(now_ns, return_value=stamp_ns))

    _measured, record = asyncio.run(
        measure_baseline(
            VariantSpec(label="v1.2.0", target=str(tmp_path)), run_options(samples=2, prepare=None)
        )
    )

    rounds = ({"latency": 5.0, "heap": 6.0},) * 2
    assert record == BaselineRecord(
        type="baseline", at=stamp_ns, label="v1.2.0", samples=rounds, duration_ms=500
    )
