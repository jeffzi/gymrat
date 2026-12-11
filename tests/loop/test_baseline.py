"""Tests for the baseline-measurement helper.

``measure_baseline`` runs one measurement through the engine and returns both
the measurement result and a baseline record built from it, without appending
anything to a session log. The bench is a real script printing fixed metric
lines, so the record is checked against what the measurement reported.
"""

from __future__ import annotations

import asyncio
import shlex
import sys
from typing import TYPE_CHECKING
from unittest.mock import create_autospec

from gymrat.loop.baseline import measure_baseline
from gymrat.sampling import TargetSpec
from gymrat.session.records import BaselineRecord
from gymrat.utils import monotonic_ms, now_ns
from tests._pipeline import run_options

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


#: What the bench prints each round: one fixed reading per metric.
_BENCH_SOURCE = 'print("METRIC latency=5")\nprint("METRIC heap=6")\n'


def test_measure_baseline_when_measured_does_build_the_record_from_the_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "bench.py").write_text(_BENCH_SOURCE, encoding="utf-8")
    options = run_options(
        samples=2, bench=f"{shlex.quote(sys.executable)} bench.py", prepare=None, timeout_seconds=60
    )
    monkeypatch.setattr(
        "gymrat.utils.monotonic_ms", create_autospec(monotonic_ms, side_effect=[1_000.0, 1_500.0])
    )
    stamp_ns = 1_700_000_000_123_456_789
    monkeypatch.setattr("gymrat.utils.now_ns", create_autospec(now_ns, return_value=stamp_ns))

    measured, record = asyncio.run(
        measure_baseline(TargetSpec(label="v1.2.0", target=str(tmp_path)), options)
    )

    rounds = ({"latency": 5.0, "heap": 6.0},) * 2
    assert measured.rounds == rounds
    assert record == BaselineRecord(
        type="baseline", at=stamp_ns, label="v1.2.0", samples=rounds, duration_ms=500
    )
