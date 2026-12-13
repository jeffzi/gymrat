"""Tests for the run setup the benchmarking commands share."""

from collections.abc import Callable

import pytest

from gymrat.cli.run_setup import resolve_render_mode
from tests._streams import FakeStream

# ---------------------------------------------------------------------------
# resolve_render_mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tty", "force_color", "no_color", "expected"),
    [
        pytest.param(True, None, "1", "live", id="no-color-on-a-tty-still-live"),
        pytest.param(False, "1", None, "plain", id="force-color-off-a-tty-still-plain"),
    ],
)
def test_resolve_render_mode_when_color_env_varies_does_follow_the_tty_alone(
    *,
    monkeypatch: pytest.MonkeyPatch,
    color_env: Callable[[str | None, str | None], None],
    tty: bool,
    force_color: str | None,
    no_color: str | None,
    expected: str,
):
    monkeypatch.setattr("sys.stderr", FakeStream(tty=tty))
    color_env(force_color, no_color)

    assert resolve_render_mode() == expected
