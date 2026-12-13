"""A fake bench and record helpers shared by the iterate tests.

The one boundary these fixtures mock is the bench process: the consumer's bench
script, which no test can run. Everything around it — the sampling schedule and
its progress events, the adapter, verdicts, aggregation, the record, the report —
runs for real, so the fake answers each command by the worktree *directory* it
runs in rather than by call order. A side that landed in the wrong half of the
record could then only have come from the wrong worktree, which is what lets the
assertions downstream read as evidence.

The ``_`` prefix marks a shared helper rather than a test module; it is
imported as ``tests.loop.iterate._fixtures``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import chain, cycle
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import create_autospec

import pytest

from gymrat.exec import exec as run_exec
from gymrat.session.paths import session_jsonl_path
from gymrat.session.records import (
    IterationMetricVerdict,
    IterationRecord,
    SessionLogRecord,
    SessionRecord,
    record_to_wire,
)
from gymrat.session.workspace import Worktrees
from tests._ansi import stripped_lines
from tests._exec_fixtures import SAMPLING_EXEC, expected_result
from tests.session.records._fixtures import (
    SESSION_ID,
    log_records,
    session_record,
    write_session_log,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from gymrat.exec import ExecOptions, ExecResult

#: Ten rounds of a bench that stayed near 100.
BASELINE_MS: list[float] = [100, 101, 99, 100, 102, 98, 100, 101, 99, 100]

#: The same ten rounds, an order of magnitude larger, so a second metric reads differently.
BASELINE_BYTES: list[float] = [value * 10 for value in BASELINE_MS]

#: How many bench commands one sampling of ten rounds runs: each round benches both worktrees.
COMMANDS_PER_RUN = 2 * len(BASELINE_MS)


def scaled(values: list[float], factor: float) -> list[float]:
    """Scale every round by the same factor, moving the median by exactly that much.

    A constant factor leaves every pairwise difference the same sign, which is
    what makes the permutation test call the move rather than shrug at it.

    Args:
        values: The rounds to scale.
        factor: The multiplier applied to every round.

    Returns:
        The scaled rounds, in the same order.
    """
    return [value * factor for value in values]


def rounds(total_ms: list[float], alloc_bytes: list[float]) -> list[dict[str, float]]:
    """One round per entry, pairing each metric with the value it reported that round."""
    return [
        {"total_ms": total, "alloc_bytes": alloc}
        for total, alloc in zip(total_ms, alloc_bytes, strict=False)
    ]


def baseline_rounds() -> list[dict[str, float]]:
    """The ten rounds the baseline worktree reports in every test here."""
    return rounds(BASELINE_MS, BASELINE_BYTES)


#: The filter template a bench that can run a subset of its metrics is configured with.
FILTER = "npm run bench -- --filter {names}"


def regressed_rounds() -> list[dict[str, float]]:
    """Ten rounds 10% slower and 10% fatter than the baseline's."""
    return rounds(scaled(BASELINE_MS, 1.1), scaled(BASELINE_BYTES, 1.1))


def improved_rounds() -> list[dict[str, float]]:
    """Ten rounds 10% faster and 20% leaner than the baseline's."""
    return rounds(scaled(BASELINE_MS, 0.9), scaled(BASELINE_BYTES, 0.8))


def iterate_session_header(root: str) -> SessionRecord:
    """A session header whose worktrees sit beside the default paths.

    Placing the worktrees on ``side-experiment`` / ``side-baseline`` rather than
    on the defaults means a run that recomputed the paths instead of reading them
    off the record would bench directories no test ever filled.

    Args:
        root: The repository the worktrees sit under.

    Returns:
        The session header naming the side worktrees.
    """
    return session_record(
        session_id=SESSION_ID,
        worktrees=Worktrees(
            experiment=str(Path(root) / "side-experiment"),
            baseline=str(Path(root) / "side-baseline"),
        ),
    )


def write_iterate_session(root: str, history: tuple[SessionLogRecord, ...] = ()) -> None:
    """Write an open iterate session log: the side-worktree header, then ``history``.

    Args:
        root: The repository whose session log is written.
        history: The records that follow the header; empty leaves a fresh session.
    """
    write_session_log(root, iterate_session_header(root), history)


@dataclass(frozen=True, slots=True)
class PairedRun:
    """One sampling of the pair: the rounds each worktree reports."""

    experiment: list[dict[str, float]]
    baseline: list[dict[str, float]]


@dataclass(slots=True)
class FakeBench:
    """A stand-in for the bench process, answering each command by the directory it runs in.

    :func:`install_fake_bench` installs it once; a test then sets what it
    reports with :func:`stub_samples` or :func:`stub_runs`.

    Attributes:
        commands: Every command run, in order.
        before_each: The work a command does before it reports, such as
            advancing a fake clock.
        rounds: What each worktree directory's next commands report, one entry
            per command.
    """

    commands: list[str] = field(default_factory=list)
    before_each: Callable[[], None] = lambda: None
    rounds: dict[str, Iterator[dict[str, float]]] = field(default_factory=dict)

    async def run(self, command: str, options: ExecOptions) -> ExecResult:
        """Record one command and answer it with its worktree's next round.

        Args:
            command: The shell command line sampling asked to run.
            options: The options it was handed; only the directory is read.

        Returns:
            A successful run printing one ``METRIC`` line per reading.

        Raises:
            AssertionError: The directory has no round left to report, so an
                unexpected extra rerun fails rather than reusing samples.
        """
        self.commands.append(command)
        self.before_each()
        sample = next(self.rounds.get(options.cwd, iter(())), None)
        if sample is None:
            message = f"unexpected bench command {len(self.commands)} in {options.cwd}"
            raise AssertionError(message)
        return expected_result(
            "".join(f"METRIC {name}={value!r}\n" for name, value in sample.items())
        )


def regressed_run() -> PairedRun:
    """A paired run whose both metrics read 10% worse than the baseline's."""
    return PairedRun(regressed_rounds(), baseline_rounds())


def assert_metric_verdict(
    metric: IterationMetricVerdict, *, delta: float, verdict: str, confirmed: bool
) -> None:
    """Assert ``metric`` carries the given delta, verdict and confirmation.

    Args:
        metric: The verdict an iteration recorded for one metric.
        delta: The expected percentage change.
        verdict: The expected verdict word.
        confirmed: Whether the confirm rerun is expected to have settled it.
    """
    assert metric.delta_pct == pytest.approx(delta, abs=1e-6)
    assert metric.verdict == verdict
    assert metric.confirmed is confirmed


def install_fake_bench(monkeypatch: pytest.MonkeyPatch) -> FakeBench:
    """Replace the command runner sampling calls with a fresh fake bench."""
    bench = FakeBench()
    monkeypatch.setattr(SAMPLING_EXEC, create_autospec(run_exec, side_effect=bench.run))
    return bench


def stub_samples(
    bench: FakeBench,
    root: str,
    experiment: list[dict[str, float]],
    baseline: list[dict[str, float]],
) -> None:
    """Report ``experiment`` and ``baseline`` from their worktrees, round by round, over and over."""
    worktrees = iterate_session_header(root).worktrees
    bench.rounds = {worktrees.experiment: cycle(experiment), worktrees.baseline: cycle(baseline)}


def stub_improved_samples(bench: FakeBench, root: str) -> None:
    """Report an experiment 10% faster and 20% leaner than the baseline."""
    stub_samples(bench, root, improved_rounds(), baseline_rounds())


def install_improved_bench(monkeypatch: pytest.MonkeyPatch, root: str) -> FakeBench:
    """Install a fake bench whose experiment worktree reports an improvement.

    Args:
        monkeypatch: The fixture the command runner is replaced through.
        root: The repository whose session header names the worktrees answered for.

    Returns:
        The installed fake bench.
    """
    bench = install_fake_bench(monkeypatch)
    stub_improved_samples(bench, root)
    return bench


def stub_runs(bench: FakeBench, root: str, runs: list[PairedRun]) -> None:
    """Report each paired run in turn, one per sampling of the pair.

    A command past the last run fails, so an unexpected extra rerun never
    silently reuses samples.

    Args:
        bench: The fake bench whose answers to set.
        root: The repository whose session header names the worktrees.
        runs: One entry per expected sampling, in order, each holding as many
            rounds as the config samples.
    """
    worktrees = iterate_session_header(root).worktrees
    bench.rounds = {
        worktrees.experiment: chain.from_iterable(run.experiment for run in runs),
        worktrees.baseline: chain.from_iterable(run.baseline for run in runs),
    }


def trimmed_report_lines(report: str) -> list[str]:
    """The report's lines, stripped of color and of the indentation a grouped metric carries."""
    return stripped_lines(report, keep_blank=True)


def as_logged(value: SessionLogRecord) -> object:
    """A record after the round trip through the wire the session log puts it through.

    A record read back off the log is a fresh dataclass built from JSON, so the
    two sides have to meet on the logged shape to compare field by field.

    Args:
        value: The record to send through the wire.

    Returns:
        The decoded JSON object the session log would hold for ``value``.
    """
    return json.loads(json.dumps(record_to_wire(value)))


def last_iteration_of(root: str) -> IterationRecord:
    """The iteration record ``root``'s log ends on, failing when it ends on something else."""
    records = log_records(root)
    last = records[-1] if records else None
    assert isinstance(last, IterationRecord), (
        f"expected an iteration record at the end of {session_jsonl_path(root)}"
    )
    return last
