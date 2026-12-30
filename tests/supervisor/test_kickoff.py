"""Tests for the supervisor kickoff composition.

``compose_system_prompt`` reads the bundled skill and the configured runbook into
the system-prompt append, and ``compose_kickoff`` settles the kickoff message.
The supervisor hands both to the driven session.
"""

from pathlib import Path
from unittest.mock import create_autospec

import pytest

from gymrat.bundled_skill import read_bundled_skill
from gymrat.errors import GymratError
from gymrat.supervisor.kickoff import (
    DEFAULT_KICKOFF,
    compose_kickoff,
    compose_system_prompt,
)
from tests._config import benchless_config

RUNBOOK_CONTENT = "# My Runbook\n\nStep 1: run benchmarks.\n"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_runbook(directory: Path, content: str = RUNBOOK_CONTENT) -> str:
    runbook_path = directory / "runbook.md"
    runbook_path.write_text(content, encoding="utf-8")
    return str(runbook_path)


def _compose_with_skill_text(
    skill_text: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    monkeypatch.setattr(
        "gymrat.supervisor.kickoff.read_bundled_skill",
        create_autospec(read_bundled_skill, return_value=skill_text),
    )
    config = benchless_config(runbook=_write_runbook(tmp_path))
    return compose_system_prompt(config)


# ---------------------------------------------------------------------------
# compose_system_prompt — runbook validation
# ---------------------------------------------------------------------------


def test_compose_system_prompt_when_no_runbook_configured_does_raise():
    config = benchless_config(runbook=None)

    with pytest.raises(GymratError):
        compose_system_prompt(config)


def test_compose_system_prompt_when_runbook_path_missing_does_raise_naming_path_with_cause(
    tmp_path: Path,
):
    missing = str(tmp_path / "absent-runbook.md")
    config = benchless_config(runbook=missing)

    with pytest.raises(GymratError) as excinfo:
        compose_system_prompt(config)

    assert missing in str(excinfo.value)
    assert excinfo.value.__cause__ is not None


# ---------------------------------------------------------------------------
# compose_system_prompt — skill and runbook in the append
# ---------------------------------------------------------------------------


def test_compose_system_prompt_when_runbook_configured_does_append_the_runbook_section(
    tmp_path: Path,
):
    runbook = _write_runbook(tmp_path)
    config = benchless_config(runbook=runbook)

    append = compose_system_prompt(config)

    assert RUNBOOK_CONTENT in append
    assert runbook in append


def test_compose_system_prompt_when_skill_has_no_frontmatter_does_keep_text_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    skill_text = "# Plain skill\n\nGuidance.\n\n---\n\nMore after a horizontal rule.\n"

    append = _compose_with_skill_text(skill_text, tmp_path, monkeypatch)

    assert skill_text in append


def test_compose_system_prompt_when_frontmatter_values_span_lines_does_drop_whole_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    body = "# Folded skill\n\nBody survives.\n"
    skill_text = (
        "---\n"
        "name: folded\n"
        "description: >-\n"
        "  first folded line\n"
        "  second folded line\n"
        "when_to_use: >-\n"
        "  another folded line\n"
        "---\n"
        "\n" + body
    )

    append = _compose_with_skill_text(skill_text, tmp_path, monkeypatch)

    prelude = append.partition("# Folded skill")[0]
    assert body in append
    assert "---" not in prelude
    assert "folded line" not in prelude


# ---------------------------------------------------------------------------
# compose_kickoff — kickoff message
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "opening"),
    [
        pytest.param(None, DEFAULT_KICKOFF, id="default-prompt"),
        pytest.param("optimize the decoder loop", "optimize the decoder loop", id="prompt-given"),
    ],
)
def test_compose_kickoff_when_prompt_is_default_or_given_does_lead_the_kickoff_ahead_of_preflight(
    tmp_path: Path,
    prompt: str | None,
    opening: str,
):
    experiment_path = str(tmp_path / "experiment-worktree")

    kickoff = compose_kickoff(prompt, experiment_worktree=experiment_path)

    trailing = kickoff.split("\n\n")[-1]
    assert kickoff.startswith(opening)
    assert experiment_path in trailing


# ---------------------------------------------------------------------------
# non-UTF-8 runbook
# ---------------------------------------------------------------------------


def test_compose_system_prompt_when_runbook_not_utf8_does_raise_gymrat_error_naming_path(
    tmp_path: Path,
):
    runbook_path = tmp_path / "runbook.md"
    runbook_path.write_bytes(b"\x80\x81\x82 invalid utf-8")
    config = benchless_config(runbook=str(runbook_path))

    with pytest.raises(GymratError) as excinfo:
        compose_system_prompt(config)

    assert str(runbook_path) in str(excinfo.value)
