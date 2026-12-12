"""Tracing integration tests for the ``gymrat supervise`` command.

These tests verify session and run span export, and that each failure of a run
component reaches the reporter as exactly one warning. The runs are real apart
from the Claude driver :mod:`tests.cli.commands.supervise._seams` replaces and
these, per test:

- one failure planted where no real input reaches, each failing once: in the
  ``supervisor`` and ``reporter-observer`` rows, an observer standing in for
  the reporter's own, since no real event makes the reporter's observer raise;
  the command's own event-log writer and the tracing SDK's ``Span.add_event``,
  both failing on the first follow-up, which comes after the driver's last
  step;
- the reporter, wrapped so the test can read the warnings it is handed while
  the real one still runs;
- the fresh session's random id, fixed so the test can open tracing for the
  session before the run's pre-flight mints it;
- in the span-export test and the warning-routing rows marked ``traced``, the
  command's OTLP span exporter, replaced by
  :func:`tests.telemetry._fixtures.memory_tracing` with an in-memory one under a
  placeholder ``OTEL_EXPORTER_OTLP_ENDPOINT``, because the command traces only
  when an endpoint is set and a real exporter would send the spans where the
  test cannot read them. The span-export test reads the exported spans, an
  outcome no other output shows; the ``traced`` rows need tracing on so the
  run-span mirror exists and is combined with the reporter's observer, the
  path a traced run's warnings take.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import create_autospec

if TYPE_CHECKING:
    from collections.abc import Callable

    from gymrat.cli.supervise.progress import SuperviseReporter
    from gymrat.supervisor.events import SessionEvent, SessionObserver
    from tests.supervisor._fixtures import MockStep

import pytest
from opentelemetry.sdk.trace import Span as SdkSpan

from gymrat.cli.supervise.progress import create_supervise_reporter
from gymrat.errors import GymratError
from gymrat.loop.start import _new_session_id
from gymrat.session.paths import budget_path
from gymrat.supervisor.events import FollowUpEvent, create_event_log_writer
from gymrat.telemetry.run_spans import EVENT_FOLLOW_UP, RUN_SPAN, SESSION_SPAN
from tests._cli import combined_output
from tests.cli.commands.supervise._seams import (
    finishing_script,
    install_driver,
    ready_config,
    ready_session,
    run,
    stop_step,
)
from tests.session.records._fixtures import session_header_of
from tests.supervisor._fixtures import ActionStep, TurnEndStep
from tests.telemetry._fixtures import memory_tracing

# ---------------------------------------------------------------------------
# span export — the run span ends once, on every outcome
# ---------------------------------------------------------------------------


_FRESH_SESSION_ID = "20260101-000000-cafe"


def _resume_a_session(repo: str, _monkeypatch: pytest.MonkeyPatch) -> str:
    """Open the session before the run, so the run resumes it; return its id."""
    ready_session(repo)
    return session_header_of(repo).session_id


def _open_a_fresh_session(repo: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Leave the session for the run to open, with its random id fixed; return that id."""
    ready_config(repo)
    monkeypatch.setattr(
        "gymrat.loop.start._new_session_id",
        create_autospec(_new_session_id, return_value=_FRESH_SESSION_ID),
    )
    return _FRESH_SESSION_ID


@pytest.mark.parametrize("start_error", [None, GymratError("boom")], ids=["completed", "raises"])
@pytest.mark.parametrize(
    ("arrange", "spans"),
    [
        # A resumed run parents its span on the session span an earlier process
        # opened, and opens none of its own.
        pytest.param(_resume_a_session, [RUN_SPAN], id="resumed"),
        pytest.param(_open_a_fresh_session, [RUN_SPAN, SESSION_SPAN], id="fresh"),
    ],
)
def test_supervise_when_tracing_does_export_each_span_it_opened_once(
    *,
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    arrange: Callable[[str, pytest.MonkeyPatch], str],
    spans: list[str],
    start_error: Exception | None,
):
    session_id = arrange(repo, monkeypatch)
    install_driver(monkeypatch, finishing_script(repo), start_error=start_error)
    caplog.set_level("WARNING", logger="opentelemetry.sdk.trace")

    with memory_tracing(session_id) as exporter:
        run()

    assert Counter(
        s.name for s in exporter.get_finished_spans() if s.name in {RUN_SPAN, SESSION_SPAN}
    ) == Counter(spans)
    assert [r for r in caplog.records if r.name == "opentelemetry.sdk.trace"] == []


# ---------------------------------------------------------------------------
# every warning a run component raises reaches the reporter
# ---------------------------------------------------------------------------

_COMPONENT_WARNING = "component failure"


def _spy_on_the_reporter(
    monkeypatch: pytest.MonkeyPatch, observer: SessionObserver | None = None
) -> list[str]:
    """Keep the real reporter, recording each warning it is handed.

    Args:
        monkeypatch: The fixture the wrapper is installed through.
        observer: An observer to stand in for the reporter's own, or ``None``
            to keep it.

    Returns:
        Every warning the reporter received, in order.
    """
    warnings: list[str] = []

    def build(**kwargs: object) -> SuperviseReporter:
        real = create_supervise_reporter(**kwargs)  # type: ignore[arg-type]

        def warn(message: str) -> None:
            warnings.append(message)
            real.warn(message)

        return replace(real, warn=warn, observer=observer or real.observer)

    monkeypatch.setattr(
        "gymrat.cli.commands.supervise.create_supervise_reporter",
        create_autospec(create_supervise_reporter, side_effect=build),
    )
    return warnings


def _fails_once(
    handles: Callable[[SessionEvent], bool] = lambda _event: True,
) -> SessionObserver:
    """An observer that raises on the first event ``handles`` accepts, and ignores every other."""
    failed: list[SessionEvent] = []

    def observe(event: SessionEvent) -> None:
        if failed or not handles(event):
            return
        failed.append(event)
        raise RuntimeError(_COMPONENT_WARNING)

    return observe


def _reporter_observer_raises(
    monkeypatch: pytest.MonkeyPatch, repo: str
) -> tuple[list[str], list[MockStep], str]:
    warnings = _spy_on_the_reporter(monkeypatch, _fails_once())
    return warnings, finishing_script(repo), _COMPONENT_WARNING


def _supervisor_observer_raises(
    monkeypatch: pytest.MonkeyPatch, repo: str
) -> tuple[list[str], list[MockStep], str]:
    # Raises only on what the supervisor emits, never on the exit sequence's
    # follow-up events, so the warning can only come through the supervisor.
    observe = _fails_once(lambda event: not isinstance(event, FollowUpEvent))
    warnings = _spy_on_the_reporter(monkeypatch, observe)
    return warnings, finishing_script(repo), _COMPONENT_WARNING


def _event_log_writer_raises(
    monkeypatch: pytest.MonkeyPatch, repo: str
) -> tuple[list[str], list[MockStep], str]:
    # The first follow-up comes after the turn end, the script's last step.
    writer = _fails_once(lambda event: isinstance(event, FollowUpEvent))
    monkeypatch.setattr(
        "gymrat.cli.commands.supervise.create_event_log_writer",
        create_autospec(create_event_log_writer, return_value=writer),
    )
    return _spy_on_the_reporter(monkeypatch), finishing_script(repo), _COMPONENT_WARNING


def _run_span_mirror_fails(
    monkeypatch: pytest.MonkeyPatch, repo: str
) -> tuple[list[str], list[MockStep], str]:
    real_add_event = SdkSpan.add_event
    failed: list[str] = []

    # The first follow-up comes after the turn end, the script's last step.
    def add_event(span: SdkSpan, name: str, *args: object, **kwargs: object) -> None:
        if not failed and name == EVENT_FOLLOW_UP:
            failed.append(name)
            raise RuntimeError(_COMPONENT_WARNING)
        real_add_event(span, name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        SdkSpan, "add_event", create_autospec(real_add_event, side_effect=add_event)
    )
    return _spy_on_the_reporter(monkeypatch), finishing_script(repo), _COMPONENT_WARNING


def _swap_for_a_directory(path: Path) -> None:
    """Replace the file at ``path`` with an empty directory of the same name."""
    path.unlink()
    path.mkdir()


def _budget_clear_refused(
    monkeypatch: pytest.MonkeyPatch, repo: str
) -> tuple[list[str], list[MockStep], str]:
    budget_file = Path(budget_path(repo))

    async def swap_budget_file() -> None:
        # The OS refuses to unlink a directory, so the run-end budget clear warns.
        _swap_for_a_directory(budget_file)

    steps: list[MockStep] = [
        stop_step(repo),
        ActionStep(action=swap_budget_file),
        TurnEndStep(cost_usd=0.01),
    ]
    return _spy_on_the_reporter(monkeypatch), steps, budget_path(repo)


@pytest.mark.parametrize(
    ("make_component_warn", "traced"),
    [
        pytest.param(_supervisor_observer_raises, False, id="supervisor"),
        pytest.param(_reporter_observer_raises, True, id="reporter-observer"),
        pytest.param(_event_log_writer_raises, True, id="event-log-writer"),
        pytest.param(_run_span_mirror_fails, True, id="run-span-mirror"),
        pytest.param(_budget_clear_refused, True, id="budget-clear"),
    ],
)
def test_supervise_when_a_run_component_warns_does_route_it_through_the_reporter(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    make_component_warn: Callable[[pytest.MonkeyPatch, str], tuple[list[str], list[MockStep], str]],
    traced: bool,
):
    ready_session(repo)
    warnings, steps, fragment = make_component_warn(monkeypatch, repo)
    install_driver(monkeypatch, steps)

    if traced:
        with memory_tracing(session_header_of(repo).session_id):
            result = run()
    else:
        result = run()

    assert result.exit_code == 0, combined_output(result)
    assert [warning for warning in warnings if fragment in warning] == [warnings[0]]
    output_lines = combined_output(result).splitlines()
    assert len([line for line in output_lines if fragment in line]) == 1
