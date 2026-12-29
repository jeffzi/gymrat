"""Command-level tests for ``gymrat init``.

The summary, the base-directory resolution, and the refusal during a supervised
run are exercised the way a shell would invoke them.
"""

from collections.abc import Callable
from itertools import takewhile
from pathlib import Path

import pytest

from gymrat.agent_env import COMMAND_ORIGIN_ENV
from gymrat.bundled_skill import read_bundled_skill
from gymrat.cli.app import app
from gymrat.config import CONFIG_FILENAME
from gymrat.scaffold import DEFAULT_RUNBOOK_PATH
from tests._ansi import strip_ansi
from tests.cli._runner import (
    runner,
)
from tests.session._budget import install_budget


@pytest.fixture
def live_repo(repo: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A chdir'd scratch repository with a live supervised-run budget."""
    install_budget(repo, monkeypatch)
    return repo


# ---------------------------------------------------------------------------
# success summary
# ---------------------------------------------------------------------------


_CONFIG_CREATED = f"created at {CONFIG_FILENAME}"
_RUNBOOK_CREATED = f"created at {DEFAULT_RUNBOOK_PATH}"
_AGENTS_SKILL = Path(".agents/skills/gymrat/SKILL.md")
_CLAUDE_SKILL = Path(".claude/skills/gymrat/SKILL.md")
_SKILLS_CREATED = [f"created at {_AGENTS_SKILL}", f"created at {_CLAUDE_SKILL}"]


def _leave_base_empty(_base: Path) -> None:
    """Start from a base directory holding no init artifact."""


def _plant_runbook(base: Path) -> None:
    """Leave a runbook at ``base`` from an earlier run."""
    (base / DEFAULT_RUNBOOK_PATH).write_text("# Existing\n", encoding="utf-8")


def _plant_outdated_and_current_skill_copies(base: Path) -> None:
    """Leave an outdated ``.agents`` copy and an up-to-date ``.claude`` one at ``base``."""
    for copy, text in ((_AGENTS_SKILL, "# Outdated\n"), (_CLAUDE_SKILL, read_bundled_skill())):
        (base / copy).parent.mkdir(parents=True)
        (base / copy).write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("arrange", "flags", "summary"),
    [
        pytest.param(
            _plant_runbook,
            [],
            [_CONFIG_CREATED, f"already exists at {DEFAULT_RUNBOOK_PATH}", *_SKILLS_CREATED],
            id="runbook-already-existed",
        ),
        pytest.param(
            _leave_base_empty,
            ["--no-runbook"],
            [_CONFIG_CREATED, "declined", *_SKILLS_CREATED],
            id="runbook-declined",
        ),
        pytest.param(
            _plant_outdated_and_current_skill_copies,
            [],
            [
                _CONFIG_CREATED,
                _RUNBOOK_CREATED,
                f"updated at {_AGENTS_SKILL}",
                f"already exists at {_CLAUDE_SKILL}",
            ],
            id="skill-copy-updated",
        ),
        pytest.param(
            _leave_base_empty,
            ["--no-skill"],
            [_CONFIG_CREATED, _RUNBOOK_CREATED, "declined"],
            id="skill-declined",
        ),
    ],
)
@pytest.mark.usefixtures("_in_non_repo")
def test_init_when_scaffolding_succeeds_does_list_each_artifact_with_its_status(
    tmp_path: Path, arrange: Callable[[Path], None], flags: list[str], summary: list[str]
):
    arrange(tmp_path)

    result = runner.invoke(app, ["init", "--bench", "npm run bench", *flags])

    # Artifact lines read "<label>: <status>" and come first; the next steps follow.
    fields = (line.partition(": ") for line in strip_ansi(result.stdout).splitlines())
    artifact_lines = takewhile(lambda field: field[1], fields)
    assert result.exit_code == 0
    assert [status for _label, _separator, status in artifact_lines] == summary


# ---------------------------------------------------------------------------
# base-directory resolution
# ---------------------------------------------------------------------------


def test_init_when_run_in_a_git_repo_subdirectory_does_print_summary_paths_relative_to_cwd(
    create_scratch_repo: Callable[[], str], monkeypatch: pytest.MonkeyPatch
):
    root = create_scratch_repo()
    nested = Path(root) / "packages" / "core"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    result = runner.invoke(app, ["init", "--bench", "npm run bench"])

    assert str(Path("../..") / "gymrat.toml") in result.stdout


# ---------------------------------------------------------------------------
# refusal while a supervised run is live
# ---------------------------------------------------------------------------


def test_init_when_supervised_run_live_does_refuse(live_repo: str, monkeypatch: pytest.MonkeyPatch):
    # Run from the tool with a bench: only the live check can stop the scaffold.
    monkeypatch.setenv(COMMAND_ORIGIN_ENV, "tool")

    result = runner.invoke(app, ["init", "--bench", "npm run bench"])

    assert result.exit_code == 2
    assert not (Path(live_repo) / CONFIG_FILENAME).exists()
