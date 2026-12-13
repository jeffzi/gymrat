"""Behavioral tests for the progress sidecar file (write / read).

The sidecar carries a JSON snapshot that a dashboard or supervisor polls via
``read_progress``.  ``write_progress`` writes atomically so readers never see a
partial file.  ``SidecarWriter`` is a callback that translates ``PassStarted`` /
``PassFinished`` events into sidecar writes.
"""

import os
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from gymrat.progress_events import (
    PassFinished,
    PassStarted,
    PrepareStarted,
)
from gymrat.session.paths import progress_path, session_dir
from gymrat.session.progress_file import (
    ProgressSnapshot,
    SidecarWriter,
    read_progress,
    write_progress,
)
from tests._mode_bits import needs_mode_bits

_SNAPSHOT = ProgressSnapshot(passes_completed=3, passes_total=10, last_pass_duration_ms=1234.5)


def _progress_file(root: str) -> Path:
    return Path(progress_path(root))


# ---------------------------------------------------------------------------
# read_progress
# ---------------------------------------------------------------------------


def test_read_progress_when_written_a_day_ago_does_return_the_snapshot(root: str):
    write_progress(root, _SNAPSHOT)
    sidecar = _progress_file(root)
    day_old_s = sidecar.stat().st_mtime - timedelta(days=1).total_seconds()
    os.utime(sidecar, (day_old_s, day_old_s))

    result = read_progress(root)

    assert result == _SNAPSHOT


def test_read_progress_when_sidecar_exists_does_report_when_it_was_written_in_whole_ms(root: str):
    write_progress(root, _SNAPSHOT)
    modified_ns = 1_700_000_000_123_900_000
    os.utime(_progress_file(root), ns=(modified_ns, modified_ns))

    result = read_progress(root)

    assert result is not None
    assert result.written_at_ms == 1_700_000_000_123


@pytest.fixture
def unsearchable_sidecar(root: str) -> Iterator[str]:
    """A written sidecar whose session directory denies search, so the file cannot be read."""
    write_progress(root, _SNAPSHOT)
    session = Path(session_dir(root))
    session.chmod(0o600)
    yield root
    session.chmod(0o700)


@needs_mode_bits
def test_read_progress_when_sidecar_cannot_be_read_does_return_none(unsearchable_sidecar: str):
    result = read_progress(unsearchable_sidecar)

    assert result is None


def test_read_progress_when_sidecar_does_not_parse_does_return_none(root: str):
    write_progress(root, _SNAPSHOT)
    _progress_file(root).write_text("banana", encoding="utf-8")

    result = read_progress(root)

    assert result is None


# ---------------------------------------------------------------------------
# write_progress
# ---------------------------------------------------------------------------


def test_write_progress_when_snapshot_has_a_write_time_does_leave_it_out_of_the_file(root: str):
    write_progress(root, _SNAPSHOT)
    without_write_time = _progress_file(root).read_text(encoding="utf-8")
    stamped = ProgressSnapshot(
        passes_completed=3, passes_total=10, last_pass_duration_ms=1234.5, written_at_ms=2000
    )

    write_progress(root, stamped)

    assert _progress_file(root).read_text(encoding="utf-8") == without_write_time


# ---------------------------------------------------------------------------
# SidecarWriter
# ---------------------------------------------------------------------------


_FIRST_PASS = PassStarted(
    round=1, total_rounds=5, variant_count=2, label="baseline", at_ms=100.0, phase="measure"
)


def test_sidecar_writer_when_pass_started_does_total_rounds_times_targets(root: str):
    writer = SidecarWriter(root)

    writer(_FIRST_PASS)

    snapshot = read_progress(root)
    assert snapshot is not None
    assert snapshot.passes_total == 10


def _start_and_finish_pass(
    writer: SidecarWriter,
    *,
    round_number: int,
    total_rounds: int,
    variant_count: int,
    started_ms: float,
    finished_ms: float,
) -> None:
    writer(
        PassStarted(
            round=round_number,
            total_rounds=total_rounds,
            variant_count=variant_count,
            label="experiment",
            at_ms=started_ms,
            phase="measure",
        )
    )
    writer(
        PassFinished(
            round=round_number,
            total_rounds=total_rounds,
            variant_count=variant_count,
            label="experiment",
            at_ms=finished_ms,
            phase="measure",
        )
    )


def test_sidecar_writer_when_pass_finished_does_count_it_with_its_duration(root: str):
    writer = SidecarWriter(root)

    _start_and_finish_pass(
        writer,
        round_number=1,
        total_rounds=3,
        variant_count=2,
        started_ms=100.0,
        finished_ms=350.0,
    )

    snapshot = read_progress(root)
    assert snapshot is not None
    assert (snapshot.passes_completed, snapshot.last_pass_duration_ms) == (1, 250.0)


def test_sidecar_writer_when_non_pass_event_does_not_write(root: str):
    writer = SidecarWriter(root)

    writer(PrepareStarted(label="baseline", at_ms=100.0))

    assert read_progress(root) is None


def test_sidecar_writer_when_confirm_follows_measure_does_reset_passes_completed(
    root: str,
):
    writer = SidecarWriter(root)
    # Complete all measure passes: 2 rounds * 1 variant = 2 total
    _start_and_finish_pass(
        writer,
        round_number=1,
        total_rounds=2,
        variant_count=1,
        started_ms=100.0,
        finished_ms=150.0,
    )
    _start_and_finish_pass(
        writer,
        round_number=2,
        total_rounds=2,
        variant_count=1,
        started_ms=200.0,
        finished_ms=250.0,
    )

    writer(
        PassStarted(
            round=1, total_rounds=2, variant_count=1, label="x", at_ms=300.0, phase="confirm"
        )
    )

    snapshot = read_progress(root)
    assert snapshot is not None
    assert snapshot.passes_completed == 0
