"""Shared skill-file paths and setup helpers for tests of the skill file and its copies."""

from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from unittest.mock import create_autospec

import pytest

AGENTS_SKILL = ".agents/skills/gymrat/SKILL.md"
CLAUDE_SKILL = ".claude/skills/gymrat/SKILL.md"


def plant_file(path: Path, content: bytes) -> None:
    """Write ``content`` at ``path``, creating its parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def install_package_root(monkeypatch: pytest.MonkeyPatch, root: Traversable) -> None:
    """Make the package-data lookup answer with ``root`` as the package root."""

    def package_root(_package: str) -> Traversable:
        return root

    monkeypatch.setattr(
        resources, "files", create_autospec(resources.files, side_effect=package_root)
    )
