"""Command-level tests for the ``gymrat supervise`` wiring.

These drive the command through :class:`typer.testing.CliRunner` against a
throwaway repository from the shared ``create_scratch_repo`` factory, so the
suite is order-independent and safe under ``pytest-xdist`` / ``pytest-randomly``.
The repository carries a real config, session and baseline, and everything the
command composes runs for real except the Claude driver
:mod:`tests.cli.commands.supervise._seams` replaces and these, per test:

- the render mode, forced because the runner's streams are never a terminal;
- tracing setup, made to raise, a failure no real input reaches;
- the command's cleanup installer, swapped for a registry in the two tests that
  read which of its cleanups stay armed and how many times each is uninstalled;
- the process exit a termination signal ends in, stubbed so a test can raise
  the signal after the run and read what the still-armed cleanups write, since
  a real exit would end the test process;
- the tools and hooks factories, wrapped in spies that still build the real
  ones, to read the root each was built for.

The dirty-tree guards belong to the pre-flight and are tested in
:mod:`tests.cli.supervise.test_preflight`.
"""

import sys
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from gymrat.cli.supervise.reducer import loop_plain_text
from gymrat.config import CliFlags, resolve_config
from gymrat.errors import GymratError
from gymrat.loop.stop_condition import stop_condition
from gymrat.session.paths import SESSION_DIR_NAME, budget_path, session_jsonl_path
from gymrat.session.records import SessionLogRecord
from gymrat.session.store import ReadSessionResult, fold_session, read_session_records
from gymrat.signals import install_termination_cleanup
from gymrat.supervisor.hooks import supervise_hooks_factory
from gymrat.supervisor.tools import gymrat_tools_factory
from gymrat.telemetry.run_spans import setup_tracing
from gymrat.utils import abbreviate_home
from tests._ansi import strip_ansi
from tests._cli import stderr_text
from tests._git import git_exclude_path
from tests._process_helpers import track_cleanups
from tests._rich import TERMINATION_SIGNAL
from tests.cli._command_stubs import force_render_mode
from tests.cli.commands.supervise._seams import (
    CAP_MS,
    default_log_path,
    finishing_script,
    install_driver,
    ready_config,
    ready_session,
    run,
)
from tests.session.records._fixtures import discard_record, iteration_record, last_command_record
from tests.supervisor._fixtures import EmitStep, tool_end_event

_TRACING_FAILURE = "tracing exporter unreachable"


@pytest.fixture
def ready_repo(repo: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A repository with a session on a recorded baseline, driven by a one-turn finishing script."""
    ready_session(repo)
    install_driver(monkeypatch, finishing_script(repo))
    return repo


# ---------------------------------------------------------------------------
# the session the supervisor is handed
# ---------------------------------------------------------------------------


def test_supervise_when_run_ends_with_no_command_running_does_settle_under_the_repository_lock(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    # A one-second lock wait keeps a probe of the wrong lock (the supervise
    # lock, held by this run) from stalling the test before it skips.
    ready_session(repo, timeout_seconds=1)
    install_driver(monkeypatch, finishing_script(repo))

    result = run()

    assert result.exit_code == 0
    assert last_command_record(repo).args["stage"] == "exit"


def test_supervise_when_run_does_cap_each_agent_command_at_the_wall_clock_cap(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo)
    driven = install_driver(monkeypatch, finishing_script(repo))

    result = run()

    assert result.exit_code == 0
    assert [prompt.command_timeout_ms for prompt in driven.prompts] == [CAP_MS]


# ---------------------------------------------------------------------------
# default log path
# ---------------------------------------------------------------------------


def test_supervise_when_no_log_given_does_log_under_the_session_dir(ready_repo: str):
    result = run()

    assert result.exit_code == 0
    assert default_log_path(ready_repo).is_file()


def test_supervise_when_in_the_runners_plain_mode_does_name_the_log_path_on_stderr(
    ready_repo: str,
):
    result = run()

    assert result.exit_code == 0
    assert abbreviate_home(str(default_log_path(ready_repo))) in result.stderr


@pytest.mark.parametrize(
    ("log_args", "excluded"),
    [
        pytest.param([], True, id="default-log-under-the-session-dir"),
        pytest.param(["--log", "custom.jsonl"], False, id="caller-placed-log"),
    ],
)
def test_supervise_when_log_path_resolved_does_git_exclude_the_session_dir_only_for_the_default(
    ready_repo: str, log_args: list[str], excluded: bool
):
    # Opening the session already excluded the directory; take that line back out
    # so only the run's own log-path resolution can put it there.
    exclude_file = git_exclude_path(ready_repo)
    kept = [
        line
        for line in exclude_file.read_text(encoding="utf-8").splitlines()
        if line != f"{SESSION_DIR_NAME}/"
    ]
    exclude_file.write_text("\n".join(kept) + "\n", encoding="utf-8")

    result = run("--allow-dirty", *log_args)

    assert result.exit_code == 0
    exclude_lines = exclude_file.read_text(encoding="utf-8").splitlines()
    assert (f"{SESSION_DIR_NAME}/" in exclude_lines) is excluded


# ---------------------------------------------------------------------------
# setup and teardown
# ---------------------------------------------------------------------------


def _budget_path_taken(repo: str, _monkeypatch: pytest.MonkeyPatch) -> str:
    """Put a directory where the budget file goes, so writing the budget fails."""
    path = Path(budget_path(repo))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    return budget_path(repo)


def _tracing_setup_fails(_repo: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make tracing setup raise, a failure no real input reaches."""
    monkeypatch.setattr(
        "gymrat.telemetry.run_spans.setup_tracing",
        create_autospec(setup_tracing, side_effect=GymratError(_TRACING_FAILURE)),
    )
    return _TRACING_FAILURE


@pytest.mark.parametrize(
    "make_setup_fail",
    [
        pytest.param(_budget_path_taken, id="budget-init"),
        pytest.param(_tracing_setup_fails, id="tracing-setup"),
    ],
)
def test_supervise_when_session_setup_raises_does_tear_down_everything_it_armed(
    ready_repo: str,
    monkeypatch: pytest.MonkeyPatch,
    raise_signal: Callable[[int], int],
    make_setup_fail: Callable[[str, pytest.MonkeyPatch], str],
):
    force_render_mode(monkeypatch, "supervise", "live")
    registry = track_cleanups(monkeypatch, "gymrat.cli.commands.supervise")
    fragment = make_setup_fail(ready_repo, monkeypatch)

    result = run()
    # A live display's cleanup still armed would erase it on the signal, writing
    # at least the show-cursor escape to stderr. The no-op cleanup arms the
    # handler even when the failed setup armed none, so the signal can be raised.
    install_termination_cleanup(lambda: None)
    signal_stderr = StringIO()
    monkeypatch.setattr(sys, "stderr", signal_stderr)
    raise_signal(TERMINATION_SIGNAL)

    assert fragment in stderr_text(result)
    assert (registry.live(), signal_stderr.getvalue()) == ([], "")
    assert not Path(budget_path(ready_repo)).is_file()


def test_supervise_when_run_ends_does_uninstall_its_cleanup_once(
    ready_repo: str, monkeypatch: pytest.MonkeyPatch
):
    registry = track_cleanups(monkeypatch, "gymrat.cli.commands.supervise")

    run()

    assert registry.uninstall_counts() == [1]


# ---------------------------------------------------------------------------
# pre-flight refusals
# ---------------------------------------------------------------------------


def _discarded_iteration() -> tuple[SessionLogRecord, ...]:
    """One measured iteration and the discard that settled it."""
    return (iteration_record(seq=1), discard_record(1))


@pytest.fixture
def capped_repo(repo: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A repository whose session already ran the one iteration its config allows."""
    ready_session(repo, _discarded_iteration(), stop={"max_iterations": 1})
    install_driver(monkeypatch, finishing_script(repo))
    return repo


def _one_line(text: str) -> str:
    """*text* with every run of whitespace, line wraps included, collapsed to one space."""
    return " ".join(text.split())


def test_supervise_when_preflight_meets_a_stop_condition_does_exit_one(capped_repo: str):
    result = run()

    assert result.exit_code == 1


def test_supervise_when_preflight_meets_a_stop_condition_does_not_show_the_agent_hint(
    capped_repo: str,
):
    error = stop_condition(
        resolve_config(CliFlags(), capped_repo),
        fold_session(read_session_records(capped_repo)),
    )

    result = run()

    shown = _one_line(stderr_text(result))
    assert error is not None
    assert error.hint is not None
    assert str(error) in shown
    assert _one_line(error.hint) not in shown


def test_supervise_when_runbook_cannot_be_used_does_refuse_before_opening_a_session(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_config(repo)
    (Path(repo) / "runbook.md").write_bytes(b"\x80 not UTF-8")
    install_driver(monkeypatch, finishing_script(repo))

    result = run("--allow-dirty")

    assert result.exit_code == 2
    assert "runbook.md" in stderr_text(result)
    assert not Path(session_jsonl_path(repo)).exists()


def test_supervise_when_preflight_raises_another_error_does_exit_two(ready_repo: str):
    (Path(ready_repo) / "runbook.md").write_text("# edited\n", encoding="utf-8")

    result = run()

    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# config propagation
# ---------------------------------------------------------------------------


def test_supervise_when_config_sets_max_iterations_does_show_the_cap_in_the_loop_progress(
    repo: str, monkeypatch: pytest.MonkeyPatch
):
    ready_session(repo, _discarded_iteration(), stop={"max_iterations": 9})
    # A tool end has the reporter read the session, which prints the loop progress.
    install_driver(
        monkeypatch, [EmitStep(emit=tool_end_event("Bash", "t1")), *finishing_script(repo)]
    )

    result = run()

    shown = ReadSessionResult(state=fold_session(read_session_records(repo)), has_baseline=True)
    assert result.exit_code == 0
    assert loop_plain_text(shown, 9) in result.stderr


# ---------------------------------------------------------------------------
# model and effort resolution
# ---------------------------------------------------------------------------


def _summary_value(stdout: str, label: str) -> str:
    """The value the printed summary shows on the row labelled *label*."""
    rows = [line.split() for line in strip_ansi(stdout).splitlines()]
    (value,) = [row[1] for row in rows if len(row) == 2 and row[0] == label]
    return value


@pytest.mark.parametrize(
    ("flag_args", "configured", "expected"),
    [
        pytest.param(("--model", "sonnet"), "opus", "sonnet", id="flag-overrides-config"),
        pytest.param((), "opus", "opus", id="no-flag-uses-config"),
    ],
)
def test_supervise_when_run_does_resolve_the_model_from_flag_or_config(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    flag_args: tuple[str, ...],
    configured: str,
    expected: str,
):
    ready_session(repo, supervise={"model": configured})
    install_driver(monkeypatch, finishing_script(repo))

    result = run(*flag_args)

    assert result.exit_code == 0
    assert _summary_value(result.stdout, "model") == expected


@pytest.mark.parametrize(
    ("flag_args", "configured", "expected"),
    [
        pytest.param(("--effort", "max"), "low", "max", id="flag-overrides-config"),
        pytest.param((), "high", "high", id="no-flag-uses-config"),
    ],
)
def test_supervise_when_run_does_resolve_the_effort_from_flag_or_config(
    repo: str,
    monkeypatch: pytest.MonkeyPatch,
    flag_args: tuple[str, ...],
    configured: str,
    expected: str,
):
    ready_session(repo, supervise={"effort": configured})
    install_driver(monkeypatch, finishing_script(repo))

    result = run(*flag_args)

    assert result.exit_code == 0
    assert _summary_value(result.stdout, "effort") == expected


# ---------------------------------------------------------------------------
# tools and hooks factory wiring
# ---------------------------------------------------------------------------


def test_supervise_when_run_from_subdirectory_does_build_the_tools_and_hooks_for_the_repo_root(
    ready_repo: str, monkeypatch: pytest.MonkeyPatch
):
    tools_factory = create_autospec(gymrat_tools_factory, side_effect=gymrat_tools_factory)
    hooks_factory = create_autospec(supervise_hooks_factory, side_effect=supervise_hooks_factory)
    monkeypatch.setattr("gymrat.cli.commands.supervise.gymrat_tools_factory", tools_factory)
    monkeypatch.setattr("gymrat.cli.commands.supervise.supervise_hooks_factory", hooks_factory)
    (Path(ready_repo) / "docs").mkdir()
    monkeypatch.chdir(Path(ready_repo) / "docs")

    result = run()

    assert result.exit_code == 0
    roots = [
        Path(factory.call_args.args[0]).resolve() for factory in (tools_factory, hooks_factory)
    ]
    assert roots == [Path(ready_repo).resolve(), Path(ready_repo).resolve()]
