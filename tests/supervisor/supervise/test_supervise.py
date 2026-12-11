"""Behavioral tests for the supervisor orchestrator.

``supervise`` runs a driver session under a wall-clock cap, an optional spend
cap, and a grace fallback that arms the driver's abort event when a cap fires
but the session keeps running. Tests move a patched wall clock past the
deadline, use tiny ``grace_ms`` values and ``asyncio.Event`` handshakes so the session stays open only as long as a
test needs it. Timing is asserted as loose lower bounds, never exact values, to
stay deterministic under ``pytest-randomly`` and ``pytest-xdist``.
"""

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import cast, override

import pytest

from gymrat.supervisor.driver import Driver, DriverSession
from gymrat.supervisor.events import (
    CapEvent,
    SessionEvent,
    TurnEndEvent,
)
from gymrat.supervisor.supervise import SupervisionResult
from tests._clock import install_monotonic_clock
from tests.session.records._fixtures import stop_record
from tests.supervisor._fixtures import (
    ActionStep,
    CostStep,
    DelegatingSession,
    EmitStep,
    FollowUpWatch,
    MockStep,
    SlowEndSession,
    SupervisorClock,
    TurnEndStep,
    WrapDriver,
    append_step,
    blocked_step,
    cap_actions,
    collecting_observer,
    create_mock_driver,
    make_turn_end,
    mock_reply_id,
    run_supervised,
)

# ---------------------------------------------------------------------------
# test doubles
# ---------------------------------------------------------------------------


class _ThrowingInterruptSession(DelegatingSession):
    """Raises from ``interrupt`` before any coroutine exists, to exercise the grace fallback."""

    @override
    def interrupt(self) -> Coroutine[object, object, None]:
        message = "interrupt exploded"
        raise RuntimeError(message)


class _RejectingInterruptSession(DelegatingSession):
    """Hands back an ``interrupt`` coroutine that fails once the supervisor awaits it."""

    @override
    async def interrupt(self) -> None:
        message = "interrupt exploded"
        raise RuntimeError(message)


# ---------------------------------------------------------------------------
# duration
# ---------------------------------------------------------------------------


async def test_supervise_when_session_spans_time_does_report_duration_from_monotonic_clock(
    root: str, monkeypatch: pytest.MonkeyPatch
):
    clock = install_monotonic_clock(monkeypatch)

    async def spend_250_ms() -> None:
        clock.tick(250.0)

    driver = create_mock_driver([ActionStep(action=spend_250_ms), CostStep(cost_usd=0.05)])

    result = await run_supervised(root, driver)

    assert result.duration_ms == 250


# ---------------------------------------------------------------------------
# wall-clock cap
# ---------------------------------------------------------------------------


async def test_supervise_when_wall_clock_caps_a_long_session_does_interrupt_with_one_wall_clock_cap(
    root: str, supervisor_clock: SupervisorClock
):
    probe = collecting_observer()
    driver = create_mock_driver(
        [
            supervisor_clock.jump_step(supervisor_clock.deadline_ms),
            blocked_step(),
        ]
    )

    result = await run_supervised(
        root,
        driver,
        deadline_ms=supervisor_clock.deadline_ms,
        observer=probe.observer,
        grace_ms=50,
    )

    assert result.ended_by == "wall-clock"
    assert cap_actions(probe.events) == [("wall-clock", "interrupting")]


# ---------------------------------------------------------------------------
# a reply answered inside an injected turn
# ---------------------------------------------------------------------------


async def test_supervise_when_injected_turn_end_carries_the_reply_id_does_treat_the_reply_as_answered(
    root: str,
):
    watch = FollowUpWatch()
    driver = create_mock_driver(
        [
            TurnEndStep(cost_usd=0.01),
            append_step(root, stop_record()),
            EmitStep(emit=make_turn_end(origin="injected", user_message_ids=(mock_reply_id(1),))),
            ActionStep(action=lambda: watch.until(lambda seen: "ended" in seen)),
        ]
    )

    result = await run_supervised(root, driver, observer=watch)

    assert result.ended_by == "session"
    assert watch.actions() == ["replied", "ended"]


async def test_supervise_when_injected_turn_end_lacks_the_reply_id_does_leave_the_reply_outstanding(
    root: str, supervisor_clock: SupervisorClock
):
    driver = create_mock_driver(
        [
            TurnEndStep(cost_usd=0.01),
            append_step(root, stop_record()),
            EmitStep(emit=make_turn_end(origin="injected", user_message_ids=("another-message",))),
            supervisor_clock.jump_step(supervisor_clock.deadline_ms),
            blocked_step(),
        ]
    )

    result = await run_supervised(
        root, driver, deadline_ms=supervisor_clock.deadline_ms, grace_ms=50
    )

    assert result.ended_by == "wall-clock"


class _SecondSendHangsSession(DelegatingSession):
    """Hands every reply to the agent, but never returns the second reply's id."""

    def __init__(self, inner: DriverSession) -> None:
        super().__init__(inner)
        self._sends = 0

    @override
    async def send(self, text: str) -> str:
        self._sends += 1
        message_id = await super().send(text)
        if self._sends == 2:
            await asyncio.Event().wait()
        return message_id


async def test_supervise_when_injected_turn_end_names_the_previous_reply_does_leave_the_new_reply_outstanding(
    root: str, supervisor_clock: SupervisorClock
):
    driver = WrapDriver(
        create_mock_driver(
            [
                TurnEndStep(cost_usd=0.01),
                TurnEndStep(cost_usd=0.02),
                append_step(root, stop_record()),
                EmitStep(
                    emit=make_turn_end(origin="injected", user_message_ids=(mock_reply_id(1),))
                ),
                supervisor_clock.jump_step(supervisor_clock.deadline_ms),
                blocked_step(),
            ]
        ),
        lambda session, _abort: _SecondSendHangsSession(session),
    )

    result = await run_supervised(
        root, driver, deadline_ms=supervisor_clock.deadline_ms, grace_ms=50
    )

    assert result.ended_by == "wall-clock"


# ---------------------------------------------------------------------------
# grace fallback
# ---------------------------------------------------------------------------


def _abort_bound_driver(clock: SupervisorClock) -> tuple[WrapDriver, list[float]]:
    """A driver that passes the wall-clock deadline, then ignores ``interrupt`` until aborted.

    Args:
        clock: The supervisor's wall clock, moved to its deadline by the first step.

    Returns:
        The driver and the list it appends the ``perf_counter`` reading to once
        the abort fires.
    """
    aborted_at: list[float] = []

    async def wait_for_abort() -> None:
        await wrapper.abort.wait()
        aborted_at.append(time.perf_counter())

    wrapper = WrapDriver(
        create_mock_driver(
            [
                clock.jump_step(clock.deadline_ms),
                ActionStep(action=wait_for_abort),
            ]
        )
    )
    return wrapper, aborted_at


async def test_supervise_when_grace_elapses_does_arm_abort_only_after_grace(
    root: str, supervisor_clock: SupervisorClock
):
    grace_ms = 100
    wrapper, aborted_at = _abort_bound_driver(supervisor_clock)
    at_cap: list[float] = []

    def observer(event: SessionEvent) -> None:
        if isinstance(event, CapEvent):
            at_cap.append(time.perf_counter())

    result = await asyncio.wait_for(
        run_supervised(
            root,
            wrapper,
            deadline_ms=supervisor_clock.deadline_ms,
            observer=observer,
            grace_ms=grace_ms,
        ),
        timeout=2.0,
    )

    [cap_at] = at_cap
    assert (aborted_at[0] - cap_at) * 1000 >= grace_ms * 0.5
    assert result.ended_by == "wall-clock"


class _AbortSettledSession(DelegatingSession):
    """A session that ignores ``end`` and settles only once the abort event is set.

    Models a backend that stays up after a polite end. ``settling`` is the task
    that interrupts the inner session on abort, for the test to await.

    Args:
        inner: The session every call but ``end`` is delegated to.
        abort: The event whose setting interrupts ``inner`` and settles the session.
    """

    def __init__(self, inner: DriverSession, abort: asyncio.Event) -> None:
        super().__init__(inner)
        self.settling = asyncio.ensure_future(self._settle_on_abort(abort))

    async def _settle_on_abort(self, abort: asyncio.Event) -> None:
        await abort.wait()
        await self._inner.interrupt()

    @override
    async def end(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _BoundaryEndCase:
    """A script that stops at a turn end, the knobs that end the session there, and the ending."""

    script: Callable[[str], list[MockStep]]
    ended_by: str
    max_usd: float | None = None
    deadline_after_turn_end: bool = False
    settle_window_ms: int = 0


async def _supervise_boundary_case(
    root: str, driver: Driver, case: _BoundaryEndCase, clock: SupervisorClock
) -> SupervisionResult:
    """Supervise ``driver`` under ``case``'s caps, its deadline passing only after a turn end.

    Args:
        root: The repository the session runs in.
        driver: The agent driver to supervise.
        case: The script's caps and settle window.
        clock: The supervisor's wall clock, moved to its deadline on a turn end.

    Returns:
        How the supervised session ended.
    """
    return await run_supervised(
        root,
        driver,
        grace_ms=50,
        max_usd=case.max_usd,
        deadline_ms=clock.deadline_ms,
        observer=clock.jump_on(TurnEndEvent) if case.deadline_after_turn_end else None,
        settle_window_ms=case.settle_window_ms,
    )


_SPEND_CAP_AT_SETTLE = _BoundaryEndCase(
    script=lambda _root: [TurnEndStep(cost_usd=5.0)],
    ended_by="spend-cap",
    max_usd=1.0,
)

_BOUNDARY_END_CASES = [
    pytest.param(
        _BoundaryEndCase(
            script=lambda _root: [TurnEndStep(cost_usd=0.01)],
            ended_by="wall-clock",
            deadline_after_turn_end=True,
            settle_window_ms=10_000,
        ),
        id="wall-clock-while-idle",
    ),
    pytest.param(_SPEND_CAP_AT_SETTLE, id="spend-cap-at-settle"),
]


@pytest.mark.parametrize("case", _BOUNDARY_END_CASES)
async def test_supervise_when_driver_ignores_end_at_turn_boundary_does_arm_abort_after_grace(
    root: str, case: _BoundaryEndCase, supervisor_clock: SupervisorClock
):
    driver = WrapDriver(create_mock_driver(case.script(root)), _AbortSettledSession)

    result = await asyncio.wait_for(
        _supervise_boundary_case(root, driver, case, supervisor_clock), timeout=2.0
    )
    await cast("_AbortSettledSession", driver.session).settling

    assert driver.abort.is_set()
    assert result.ended_by == case.ended_by


async def test_supervise_when_driver_settles_on_end_at_turn_boundary_does_not_abort(
    root: str, supervisor_clock: SupervisorClock
):
    case = _SPEND_CAP_AT_SETTLE
    driver = WrapDriver(create_mock_driver(case.script(root)))

    result = await _supervise_boundary_case(root, driver, case, supervisor_clock)
    # Outlast the grace period, so a grace timer left armed would set the abort.
    await asyncio.sleep(0.15)

    assert not driver.abort.is_set()
    assert result.ended_by == case.ended_by


async def test_supervise_when_driver_settles_on_end_at_turn_boundary_does_leave_no_task_running(
    root: str, supervisor_clock: SupervisorClock
):
    driver = WrapDriver(create_mock_driver(_SPEND_CAP_AT_SETTLE.script(root)))

    await _supervise_boundary_case(root, driver, _SPEND_CAP_AT_SETTLE, supervisor_clock)
    # Let the run's cancelled tasks finish unwinding, so only a task the run
    # leaked is left.
    await asyncio.sleep(0.15)

    assert asyncio.all_tasks() == {asyncio.current_task()}


# ---------------------------------------------------------------------------
# spend cap
# ---------------------------------------------------------------------------


async def test_supervise_when_wall_clock_passes_after_spend_cap_fired_does_emit_one_cap(
    root: str, supervisor_clock: SupervisorClock
):
    probe = collecting_observer()
    driver = WrapDriver(
        create_mock_driver([TurnEndStep(cost_usd=5.0)]),
        lambda session, _abort: SlowEndSession(session, 300),
    )

    result = await run_supervised(
        root,
        driver,
        observer=supervisor_clock.jump_on(CapEvent, probe.observer),
        max_usd=1.0,
        deadline_ms=supervisor_clock.deadline_ms,
    )

    assert (result.ended_by, [cap for cap, _ in cap_actions(probe.events)]) == (
        "spend-cap",
        ["spend-cap"],
    )


# ---------------------------------------------------------------------------
# cap robustness: a failing interrupt
# ---------------------------------------------------------------------------


#: Far under the blocked step's delay, so only the grace abort can end the run in time.
_GRACE_RECOVERY_TIMEOUT_S = 5


@pytest.mark.parametrize(
    "make_session",
    [
        pytest.param(_ThrowingInterruptSession, id="raises-synchronously"),
        pytest.param(_RejectingInterruptSession, id="coroutine-fails"),
    ],
)
async def test_supervise_when_interrupt_fails_does_recover_via_grace_with_one_warning_to_the_sink(
    root: str,
    make_session: Callable[[DriverSession], DriverSession],
    supervisor_clock: SupervisorClock,
):
    inner = create_mock_driver(
        [
            supervisor_clock.jump_step(supervisor_clock.deadline_ms),
            blocked_step(),
        ]
    )
    driver = WrapDriver(inner, lambda session, _abort: make_session(session))
    warned: list[str] = []

    async with asyncio.timeout(_GRACE_RECOVERY_TIMEOUT_S):
        result = await run_supervised(
            root,
            driver,
            deadline_ms=supervisor_clock.deadline_ms,
            grace_ms=50,
            warn=warned.append,
        )
    await asyncio.sleep(0)

    assert result.ended_by == "wall-clock"
    assert len(warned) == 1
    assert "interrupt exploded" in warned[0]


# ---------------------------------------------------------------------------
# interrupt task teardown
# ---------------------------------------------------------------------------


class _SlowInterruptSession(DelegatingSession):
    """An interrupt that blocks until cancelled, to detect leaked tasks."""

    def __init__(self, inner: DriverSession) -> None:
        super().__init__(inner)
        self.interrupt_cancelled = asyncio.Event()

    @override
    async def interrupt(self) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.interrupt_cancelled.set()
            raise


async def test_supervise_when_session_ends_does_cancel_interrupt_task(
    root: str, supervisor_clock: SupervisorClock
):
    slow_session: _SlowInterruptSession | None = None

    def wrap(inner: DriverSession, _abort: asyncio.Event) -> DriverSession:
        nonlocal slow_session
        slow_session = _SlowInterruptSession(inner)
        return slow_session

    inner = create_mock_driver(
        [
            supervisor_clock.jump_step(supervisor_clock.deadline_ms),
            blocked_step(),
        ]
    )
    driver = WrapDriver(inner, wrap)

    result = await run_supervised(
        root, driver, deadline_ms=supervisor_clock.deadline_ms, grace_ms=50
    )
    # Give the event loop a tick so the CancelledError propagates.
    await asyncio.sleep(0)

    assert result.ended_by == "wall-clock"
    assert slow_session is not None
    assert slow_session.interrupt_cancelled.is_set()


# ---------------------------------------------------------------------------
# an exception from a spawned session call reaches the warn sink
# ---------------------------------------------------------------------------


class _EndThenRaiseSession(DelegatingSession):
    """Delegates ``end()`` to the inner session, then raises.

    The inner call releases the mock's turn gate so the session settles
    normally; the post-call raise fails a session call the supervisor spawned
    in the background, which it must surface through the config's warn sink.
    """

    @override
    async def end(self) -> None:
        await self._inner.end()
        msg = "end exploded"
        raise RuntimeError(msg)


async def test_supervise_when_spawned_end_raises_does_send_one_warning_to_the_sink(root: str):
    inner = create_mock_driver([TurnEndStep(cost_usd=0.5)])
    driver = WrapDriver(inner, lambda session, _abort: _EndThenRaiseSession(session))
    warned: list[str] = []

    result = await run_supervised(root, driver, max_usd=0.1, warn=warned.append)
    # Yield once so the background end's done-callback reports its failure.
    await asyncio.sleep(0)

    assert result.ended_by == "spend-cap"
    assert len(warned) == 1
    assert "end exploded" in warned[0]
