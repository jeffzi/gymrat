"""Shared progress-event and renderer builders for the progress renderer and progress state tests."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Protocol

from gymrat.cli import live_display
from gymrat.cli.iterate.progress import IterateRenderer
from gymrat.cli.iterate.state import IterationFacts
from gymrat.cli.progress import ProgressReporter, RunShape
from gymrat.progress_events import PassFinished, PassStarted
from tests._rich import Clock, sealed_console, track

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    import pytest
    from rich.console import Console

    from gymrat.cli.live_display import ErasableLive
    from gymrat.progress_events import ProgressEvent


def record_mounted_lives(monkeypatch: pytest.MonkeyPatch) -> list[ErasableLive]:
    """Keep the real ``mount_live``, collecting each live display a renderer mounts.

    Args:
        monkeypatch: Replaces ``mount_live`` for the test's duration.

    Returns:
        The live displays mounted so far, in mount order; it grows as renderers mount.
    """
    mounted: list[ErasableLive] = []
    real_mount: Callable[[ErasableLive], Callable[[], None]] = live_display.mount_live

    def recording_mount(live: ErasableLive) -> Callable[[], None]:
        mounted.append(live)
        return real_mount(live)

    monkeypatch.setattr(live_display, "mount_live", recording_mount)
    return mounted


class _Reporting(Protocol):
    def report(self, event: ProgressEvent) -> None: ...


def ms_from_clock(clock: Clock[float]) -> int:
    """Return the clock's current time in milliseconds, for ``at_ms`` fields."""
    return int(clock.now * 1000)


def _pass_event[E: (PassStarted, PassFinished)](
    event_type: type[E],
    round_num: int,
    total_rounds: int,
    *,
    at_ms: int,
    variant_count: int = 1,
    label: str = "bench",
    phase: Literal["measure", "confirm"] = "measure",
) -> E:
    return event_type(
        round=round_num,
        total_rounds=total_rounds,
        variant_count=variant_count,
        label=label,
        at_ms=at_ms,
        phase=phase,
    )


#: Build the event a bench pass emits as it starts, in a one-variant schedule unless overridden.
pass_started = partial(_pass_event, PassStarted)

#: Build the event a bench pass emits as it finishes, in a one-variant schedule unless overridden.
pass_finished = partial(_pass_event, PassFinished)


def report_full_pass(
    renderer: _Reporting,
    clock: Clock[float],
    round_num: int,
    total_rounds: int,
    *,
    duration_s: float,
    variant_count: int = 1,
    label: str = "bench",
) -> None:
    """Report one pass starting now and finishing ``duration_s`` later on ``clock``.

    Args:
        renderer: The renderer the two pass events are reported to.
        clock: The hand-advanced clock both events are stamped from; advanced
            by ``duration_s`` between them.
        round_num: The pass's round, counting from 1.
        total_rounds: The rounds the run makes.
        duration_s: How long the pass takes, in seconds.
        variant_count: Variants in the schedule.
        label: The variant the pass samples.
    """
    renderer.report(
        pass_started(
            round_num,
            total_rounds,
            variant_count=variant_count,
            label=label,
            at_ms=ms_from_clock(clock),
        )
    )
    clock.tick(duration_s)
    renderer.report(
        pass_finished(
            round_num,
            total_rounds,
            variant_count=variant_count,
            label=label,
            at_ms=ms_from_clock(clock),
        )
    )


def iteration_facts(
    *,
    seq: int = 1,
    session_id: str = "test-session",
    sample_count: int = 5,
    metric_count: int = 3,
    checks_cmd: str | None = None,
    has_before_hook: bool = False,
    has_after_hook: bool = False,
) -> IterationFacts:
    """Build the iteration facts an iterate renderer or reducer starts from.

    Args:
        seq: The iteration number shown.
        session_id: The session identifier shown.
        sample_count: Passes per variant.
        metric_count: Metrics the bench reports.
        checks_cmd: The checks command, or ``None`` when checks are off.
        has_before_hook: Whether a before hook runs.
        has_after_hook: Whether an after hook runs.

    Returns:
        The facts, with every field not given left at its default and ``geomean``
        as the primary metric.
    """
    return IterationFacts(
        seq=seq,
        session_id=session_id,
        sample_count=sample_count,
        metric_count=metric_count,
        primary_metric="geomean",
        checks_cmd=checks_cmd,
        has_before_hook=has_before_hook,
        has_after_hook=has_after_hook,
    )


def iterate_renderer(
    mode: Literal["live", "plain"],
    *,
    height: int = 24,
    seq: int = 1,
    session_id: str = "test-session",
    sample_count: int = 5,
    metric_count: int = 3,
    verbose: bool = False,
) -> tuple[Console, Clock[float], IterateRenderer]:
    """Build an iterate renderer on a sealed 80-column console driven by a hand-advanced clock.

    The renderer is tracked, so the CLI tests' autouse teardown stops it.

    Args:
        mode: ``"live"`` for a rich live checklist, ``"plain"`` for milestone lines.
        height: Rows of the console.
        seq: The iteration number shown.
        session_id: The session identifier shown.
        sample_count: Passes per variant.
        metric_count: Metrics the bench reports.
        verbose: Whether the renderer shows its verbose detail.

    Returns:
        The console, the clock, and the renderer.
    """
    clock = Clock(0.0)
    console = sealed_console(width=80, height=height, get_time=clock)
    renderer = IterateRenderer(
        mode=mode,
        console=console,
        facts=iteration_facts(
            seq=seq,
            session_id=session_id,
            sample_count=sample_count,
            metric_count=metric_count,
        ),
        verbose=verbose,
        clock=clock,
    )
    return console, clock, track(renderer)


def progress_reporter(
    mode: Literal["live", "plain"],
    *,
    console: Console | None = None,
    height: int = 24,
    variant_count: int = 1,
    sample_count: int = 3,
    command: str | None = None,
    variant_labels: tuple[str, ...] = (),
) -> tuple[Console, Clock[float], ProgressReporter]:
    """Build a measure/compare progress reporter driven by a hand-advanced clock.

    The reporter is tracked, so the CLI tests' autouse teardown stops it.

    Args:
        mode: ``"live"`` for a rich live display, ``"plain"`` for milestone lines.
        console: The console to render to; a sealed 80-column console on the
            reporter's clock when omitted.
        height: Rows of the console built when ``console`` is omitted.
        variant_count: Variants in the schedule.
        sample_count: Samples per variant.
        command: The command named in the display, or ``None``.
        variant_labels: The labels of the variants, in order.

    Returns:
        The console, the clock, and the reporter.
    """
    clock = Clock(0.0)
    if console is None:
        console = sealed_console(width=80, height=height, get_time=clock)
    reporter = ProgressReporter(
        mode=mode,
        console=console,
        shape=RunShape(
            variant_count=variant_count,
            sample_count=sample_count,
            command=command,
            variant_labels=variant_labels,
        ),
        clock=clock,
    )
    return console, clock, track(reporter)
