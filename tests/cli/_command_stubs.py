"""Stand-ins for the seams a CLI command composes over that no real input reaches.

The test runner's stderr is never a terminal, so a command run under it always
resolves the plain render mode; :func:`force_render_mode` lets a test reach the
live one.

This is test-support code, not a test module: it carries no test functions.
"""

from typing import Literal
from unittest.mock import create_autospec

import pytest

from gymrat.cli.run_setup import resolve_render_mode


def force_render_mode(
    monkeypatch: pytest.MonkeyPatch, command: str, mode: Literal["live", "plain"]
) -> None:
    """Make a command resolve ``mode`` as its render mode, whatever the terminal says.

    Args:
        monkeypatch: The fixture that installs the stand-in.
        command: The module under ``gymrat.cli.commands`` whose render mode is forced.
        mode: The render mode every resolution hands back.
    """
    monkeypatch.setattr(
        f"gymrat.cli.commands.{command}.resolve_render_mode",
        create_autospec(resolve_render_mode, return_value=mode),
    )
