"""The kit the ``gymrat supervise`` command tests share: a ready repository and a scripted driver.

``ready_session`` commits a bench, a runbook and a ``gymrat.toml`` to the scratch
repository and opens a session on a recorded baseline, so the doctor gate,
config resolution, pre-flight, kickoff, supervisor run, exit sequence and
reporter all run for real.

One seam is replaced: ``install_driver`` swaps ``create_claude_driver`` for a
scripted mock driver, the one part of a run no test can reach. The command's
termination cleanups install for real; the autouse signal fixture in
``tests/conftest.py`` restores the dispositions after each test.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from typer.testing import Result

from gymrat.cli.app import app
from gymrat.session.paths import session_dir
from gymrat.session.records import SessionLogRecord
from gymrat.supervisor.claude import create_claude_driver
from gymrat.supervisor.driver import DriverSession, SessionPrompt
from gymrat.supervisor.events import SessionObserver, event_from_wire
from gymrat.utils import loads_strict_json
from tests._git import EMIT_ONE_BENCH, run_git
from tests.cli._runner import runner
from tests.config._toml import write_config
from tests.loop._settle import start_with
from tests.session.records._fixtures import append_records, baseline_record, stop_record
from tests.supervisor._fixtures import (
    ActionStep,
    MockStep,
    TurnEndStep,
    create_mock_driver,
)

#: The wall-clock cap the ``--max-minutes``-driven tests assert against.
CAP_MINUTES = 10
CAP_MS = CAP_MINUTES * 60_000

_BASELINE_LABEL = ".gymrat/worktrees/baseline"
_BASELINE_DURATION_MS = 1_000


# ---------------------------------------------------------------------------
# the repository and session a run starts from
# ---------------------------------------------------------------------------


def ready_config(repo: str, **config: object) -> None:
    """Commit a bench, a runbook and a ``gymrat.toml`` the doctor gate and pre-flight pass quietly.

    A checks command is configured so the pre-flight has no gate-off warning to
    print.

    Args:
        repo: The scratch repository, already chdir'd into.
        **config: ``gymrat.toml`` entries beside the bench, adapter and runbook.
    """
    (Path(repo) / "runbook.md").write_text("# runbook\n", encoding="utf-8")
    (Path(repo) / "bench.sh").write_text(EMIT_ONE_BENCH, encoding="utf-8")
    write_config(
        Path(repo),
        {
            "bench": "sh bench.sh",
            "adapter": "metric-lines",
            "runbook": "runbook.md",
            "checks": "true",
            **config,
        },
    )
    run_git(["add", "-A"], repo)
    run_git(["commit", "-m", "ready the bench"], repo)


def ready_session(repo: str, history: Sequence[SessionLogRecord] = (), **config: object) -> None:
    """Commit a runnable config, then open a session on a recorded, timed baseline.

    The baseline's duration lets the pre-flight estimate one iterate, so it has
    no estimate-missing note to print.

    Args:
        repo: The scratch repository, already chdir'd into.
        history: Records logged after the baseline record.
        **config: ``gymrat.toml`` entries beside the bench, adapter and runbook.
    """
    ready_config(repo, **config)
    baseline = baseline_record(label=_BASELINE_LABEL, duration_ms=_BASELINE_DURATION_MS)
    start_with(repo, (baseline, *history))


def stop_step(repo: str) -> ActionStep:
    """A step that has the agent log ``gymrat stop``, so the next turn end finishes the run."""

    async def log_stop() -> None:
        append_records(repo, stop_record())

    return ActionStep(action=log_stop)


def finishing_script(repo: str) -> list[MockStep]:
    """One turn that logs a stop and ends, so the supervisor finishes the session."""
    return [stop_step(repo), TurnEndStep(cost_usd=0.01)]


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Driven:
    """What the scripted driver was handed: each session's prompt, in start order.

    A ``start_error`` makes every start raise it instead of playing ``steps``.
    """

    steps: Sequence[MockStep]
    start_error: Exception | None = None
    prompts: list[SessionPrompt] = field(default_factory=list)

    def start(
        self,
        prompt: SessionPrompt,
        observer: SessionObserver,
        abort: asyncio.Event | None = None,
    ) -> DriverSession:
        """Record ``prompt``, then start the scripted session."""
        self.prompts.append(prompt)
        if self.start_error is not None:
            raise self.start_error
        return create_mock_driver(self.steps).start(prompt, observer, abort)


def install_driver(
    monkeypatch: pytest.MonkeyPatch,
    steps: Sequence[MockStep],
    *,
    start_error: Exception | None = None,
) -> Driven:
    """Replace the Claude driver with one playing ``steps``.

    Args:
        monkeypatch: The fixture the replacements are installed through.
        steps: The script every started session plays.
        start_error: An error every session start raises instead of playing
            ``steps``.

    Returns:
        The driver, recording what each session was started with.
    """
    driven = Driven(steps=steps, start_error=start_error)
    monkeypatch.setattr(
        "gymrat.cli.commands.supervise.create_claude_driver",
        create_autospec(create_claude_driver, return_value=driven),
    )
    return driven


# ---------------------------------------------------------------------------
# running the command and reading what it left
# ---------------------------------------------------------------------------


def run(*extra: str, prompt: str = "optimize it", max_minutes: str = str(CAP_MINUTES)) -> Result:
    """Invoke ``gymrat supervise`` through the shared CLI runner.

    Args:
        *extra: Further flags, appended after the required cap.
        prompt: The kickoff prompt argument.
        max_minutes: The required ``--max-minutes`` cap.

    Returns:
        The runner's result.
    """
    return runner.invoke(app, ["supervise", prompt, "--max-minutes", max_minutes, *extra])


def default_log_path(repo: str) -> Path:
    """The one supervisor log a run wrote under the session directory."""
    (log,) = Path(session_dir(repo)).glob("supervisor-*.jsonl")
    return log


def logged_events(log_path: Path) -> list[object]:
    """Every event a supervisor log holds, in write order."""
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [event_from_wire(loads_strict_json(line)) for line in lines]
