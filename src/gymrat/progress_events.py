"""Typed progress events emitted during a sampling run.

Each event is a frozen dataclass stamped with ``at_ms`` — a monotonic
millisecond timestamp provided by the emitter's clock. The ``ProgressEvent``
union and ``ProgressCallback`` alias give consumers a typed contract without
coupling them to the sampler's internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

    from gymrat.report.loop import RerunAnswer
    from gymrat.session.schema import HookStage


@dataclass(frozen=True, slots=True)
class PrepareStarted:
    """Emitted before a prepare command runs for a variant."""

    label: str
    at_ms: float


@dataclass(frozen=True, slots=True)
class PrepareFinished:
    """Emitted after a prepare command completes for a variant."""

    label: str
    at_ms: float


@dataclass(frozen=True, slots=True)
class _PassEvent:
    """The fields every pass event carries.

    Attributes:
        round: 1-based round number.
        total_rounds: Total number of rounds in the schedule.
        variant_count: Number of variants in the schedule.
        label: The variant's display label.
        at_ms: Monotonic millisecond timestamp from the emitter's clock.
        phase: Whether the pass is a measurement or confirmation run.
    """

    round: int
    total_rounds: int
    variant_count: int
    label: str
    at_ms: float
    phase: Literal["measure", "confirm"] = "measure"

    @property
    def total_passes(self) -> int:
        """Passes the schedule runs across all variants and rounds."""
        return self.total_rounds * self.variant_count


@dataclass(frozen=True, slots=True)
class PassStarted(_PassEvent):
    """Emitted before a bench command runs for one round against a variant."""


@dataclass(frozen=True, slots=True)
class PassFinished(_PassEvent):
    """Emitted after a bench command completes for one round against a variant."""


@dataclass(frozen=True, slots=True)
class HookStarted:
    """Emitted before a lifecycle hook runs."""

    stage: HookStage
    at_ms: float


@dataclass(frozen=True, slots=True)
class HookFinished:
    """Emitted after a lifecycle hook completes."""

    stage: HookStage
    at_ms: float


@dataclass(frozen=True, slots=True)
class JudgeStarted:
    """Emitted before the judge evaluates an iteration's samples."""

    at_ms: float


@dataclass(frozen=True, slots=True)
class JudgeFinished:
    """Emitted after the judge evaluates an iteration's samples.

    Attributes:
        primary_delta_pct: The primary metric's delta as a percentage, or
            ``None`` when the iteration has no primary metric.
        regressed: Names of the metrics that regressed this iteration.
        at_ms: Monotonic millisecond timestamp from the emitter's clock.
    """

    primary_delta_pct: float | None
    regressed: tuple[str, ...]
    at_ms: float


@dataclass(frozen=True, slots=True)
class ConfirmStarted:
    """Emitted before a confirmation pass begins.

    Attributes:
        filtered_metrics: The metric names the confirmation pass is restricted
            to, or ``None`` when the full suite is rerun.
        at_ms: Monotonic millisecond timestamp from the emitter's clock.
    """

    filtered_metrics: tuple[str, ...] | None
    at_ms: float


@dataclass(frozen=True, slots=True)
class ConfirmFinished:
    """Emitted after a confirmation pass completes.

    Attributes:
        answer: What the pass settled about the regressions taken together:
            ``confirmed`` when it confirmed any of them, otherwise ``absent``
            when it left any unmeasured, otherwise ``disagreed``.
        at_ms: Monotonic millisecond timestamp from the emitter's clock.
    """

    answer: RerunAnswer
    at_ms: float


@dataclass(frozen=True, slots=True)
class ConfirmSkipped:
    """Emitted in place of a confirmation pass when no metric calls for one."""

    at_ms: float


@dataclass(frozen=True, slots=True)
class IterationRecorded:
    """Emitted when an iteration's outcome is recorded."""

    outcome: str
    at_ms: float


type ProgressEvent = (
    PrepareStarted
    | PrepareFinished
    | PassStarted
    | PassFinished
    | HookStarted
    | HookFinished
    | JudgeStarted
    | JudgeFinished
    | ConfirmStarted
    | ConfirmFinished
    | ConfirmSkipped
    | IterationRecorded
)
"""The union of progress events a sampling run can emit."""

type ProgressCallback = Callable[[ProgressEvent], None]
"""A callback a run notifies with each emitted :data:`ProgressEvent`."""


def emit_progress(on_progress: ProgressCallback | None, event: ProgressEvent) -> None:
    """Fire ``on_progress`` with ``event`` when a callback is registered."""
    if on_progress is not None:
        on_progress(event)
