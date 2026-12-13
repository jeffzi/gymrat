"""Run setup shared by the benchmarking commands.

The flags every command carries, the progress reporter a run prints through, and
the render mode stderr's TTY status selects.
"""

import sys
from dataclasses import dataclass
from typing import Literal

from gymrat.cli import console
from gymrat.cli.options import OutputFormat
from gymrat.cli.progress import ProgressReporter, RunShape
from gymrat.config import CliFlags
from gymrat.utils import is_tty


@dataclass(frozen=True, slots=True)
class SharedFlags(CliFlags):
    """The flags every command carries: the config set plus how the report prints."""

    format: OutputFormat = OutputFormat.text


def resolve_render_mode() -> Literal["live", "plain"]:
    """Map the stderr TTY status to the output strategy the progress reporter uses.

    Color plays no part: styling is handled by the console's own color
    resolution.

    Returns:
        ``"live"`` when stderr is a TTY, ``"plain"`` otherwise.
    """
    return "live" if is_tty(sys.stderr) else "plain"


def begin_run(
    flags: SharedFlags,
    variant_count: int,
    *,
    command: str | None = None,
    label: str = "",
) -> ProgressReporter:
    """Build the progress reporter a run prints through, sized per the flags.

    Args:
        flags: The command's flags; ``samples`` sizes the progress display.
        variant_count: How many variants the run measures.
        command: The command name the reporter labels its output with. ``None``
            shows no header.
        label: The measured variant's label, shown after ``command`` in the live
            header; unused when ``command`` is ``None``.

    Returns:
        A progress reporter writing to a stderr console in the render mode
        stderr's TTY status selects.
    """
    mode = resolve_render_mode()
    progress_console = console.stderr_console()
    shape = RunShape(
        variant_count=variant_count,
        sample_count=flags.samples,
        command=command,
        label=label,
    )
    return ProgressReporter(mode, progress_console, shape)
