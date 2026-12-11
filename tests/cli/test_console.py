"""Tests for the CLI console state and the stderr console factory.

The console module owns the TTY, colour and debug state every command reads,
and sits below the shared CLI infrastructure: importing it must never pull
``gymrat.cli.exit`` back in.
"""

import errno
import io
import sys

import pytest

from gymrat.cli.console import (
    apply_command_flags,
    is_debug_mode,
    resolve_stream_color,
    set_color_override,
    set_debug_mode,
    stderr_console,
)
from gymrat.session.records import CommandRecord
from tests._imports import modules_imported_by
from tests._process_helpers import run_with_closed_reader
from tests._streams import FakeStream, RaisingStream
from tests.session.records._fixtures import log_records, seeded_session

# ---------------------------------------------------------------------------
# module dependencies
# ---------------------------------------------------------------------------


def test_console_module_when_imported_does_not_import_the_exit_module():
    loaded = modules_imported_by("gymrat.cli.console")

    assert "gymrat.cli.exit" not in loaded


# ---------------------------------------------------------------------------
# color resolution
# ---------------------------------------------------------------------------


def test_stderr_console_when_color_flag_given_does_override_the_no_color_environment(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("sys.stderr", FakeStream(tty=True))

    console = stderr_console(color_flag=True)

    assert console.no_color is False


def test_stderr_console_when_command_color_flag_installed_does_outrank_no_color_env(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("sys.stderr", FakeStream(tty=False))
    apply_command_flags(debug=False, color=True)

    console = stderr_console()

    assert console.no_color is False


def test_apply_command_flags_when_command_gives_no_flags_does_keep_the_root_flags(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("NO_COLOR", "1")
    set_color_override(override=True)
    set_debug_mode(enabled=True)

    apply_command_flags(debug=False, color=None)

    assert (is_debug_mode(), resolve_stream_color(None, FakeStream(tty=False))) == (True, True)


def test_apply_command_flags_when_command_gives_a_color_flag_does_replace_the_root_override():
    set_color_override(override=True)

    apply_command_flags(debug=False, color=False)

    assert resolve_stream_color(None, FakeStream(tty=True)) is False


# ---------------------------------------------------------------------------
# colorless SGR suppression (color_system=None, not just no_color=True)
# ---------------------------------------------------------------------------


def test_stderr_console_when_colorless_does_strip_all_sgr_including_bold(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("sys.stderr", FakeStream(tty=True))

    console = stderr_console(color_flag=False)
    with console.capture() as capture:
        console.print("probe", style="bold", end="")

    assert "\x1b[" not in capture.get()


# ---------------------------------------------------------------------------
# broken pipe on the console's own stream
# ---------------------------------------------------------------------------


def test_stderr_console_when_stderr_pipe_breaks_does_exit_one_without_output():
    probe = (
        "from gymrat.cli.console import stderr_console\n"
        "stderr_console(color_flag=False).print('probe')\n"
        "print('after the broken pipe')\n"
    )

    result = run_with_closed_reader([sys.executable, "-c", probe], stream="stderr", timeout=60)

    assert (result.returncode, result.stdout) == (1, b"")


def test_stderr_console_when_stderr_pipe_breaks_inside_a_locked_command_does_record_exit_one(
    repo: str,
):
    seeded_session(repo)
    probe = (
        "import asyncio\n"
        "from gymrat.cli.console import stderr_console\n"
        "from gymrat.command_run import with_repo_lock\n"
        "async def body(trace):\n"
        "    stderr_console(color_flag=False).print('probe')\n"
        "    return 'ok'\n"
        "asyncio.run(with_repo_lock('measure', body))\n"
    )

    result = run_with_closed_reader(
        [sys.executable, "-c", probe], stream="stderr", cwd=repo, timeout=60
    )

    cmd = log_records(repo)[-1]
    assert result.returncode == 1
    assert isinstance(cmd, CommandRecord)
    assert (cmd.exit_code, cmd.reason) == (1, "error")


def test_stderr_console_when_windows_stream_has_no_file_descriptor_does_exit_one_on_einval(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr("sys.stdout", io.StringIO())
    monkeypatch.setattr("sys.stderr", RaisingStream(OSError(errno.EINVAL, "Invalid argument")))
    console = stderr_console(color_flag=False)

    with pytest.raises(SystemExit) as exc:
        console.print("probe")

    assert exc.value.code == 1
