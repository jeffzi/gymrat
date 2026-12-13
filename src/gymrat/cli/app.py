"""The assembled ``gymrat`` command-line program and its console-script entry.

Building the app wires every subcommand, the root ``--version`` and ``--debug``
options, and the example epilogues, all without importing the comparison or
measurement engines — those load lazily inside each command so ``gymrat --help``
stays as cheap as importing the package.
"""

from __future__ import annotations

import importlib.metadata
from typing import Annotated

import typer

from gymrat.cli.commands.compare import compare
from gymrat.cli.commands.doctor import doctor_command
from gymrat.cli.commands.export import export_command
from gymrat.cli.commands.init import init_command
from gymrat.cli.commands.loop import discard, iterate, keep, status
from gymrat.cli.commands.measure import measure
from gymrat.cli.commands.probe import probe
from gymrat.cli.commands.session import finalize, start, stop, sync
from gymrat.cli.commands.supervise import supervise_command
from gymrat.cli.console import apply_command_flags
from gymrat.cli.exit import BUGS_URL, exit_with_error, write_stdout
from gymrat.cli.options import (  # noqa: TC001 -- typer resolves these annotations at runtime
    ColorOption,
    DebugOption,
)
from gymrat.report.style import format_hint

_DOCS_URL = "https://github.com/jeffzi/gymrat#readme"

_ROOT_EPILOGUE = f"""
Examples:
  • gymrat init --bench "npm run bench"
  • gymrat compare main my-branch --bench "npm run bench"
  • gymrat compare old=main new=perf/decode --bench "npm run bench" --fail-on regressed
  • gymrat measure --bench "npm run bench"
  • gymrat doctor --bench "npm run bench"
  • gymrat supervise "optimize the decoder" --max-minutes 30 --max-usd 5
  • gymrat start --baseline main
  • gymrat iterate
  • gymrat keep -m "cache the regex"
  • gymrat finalize

{format_hint(f"Docs: `{_DOCS_URL}`")}
{format_hint(f"Bugs: `{BUGS_URL}`")}"""

_COMPARE_EPILOGUE = """
Examples:

  • gymrat compare main perf/faster-decode --bench "npm run bench"

  • gymrat compare main perf/simd perf/lookup-table --bench "npm run bench"

  • gymrat compare old=main new=perf/faster-decode --bench "npm run bench"

  • gymrat compare main my-branch --bench "npm run bench" --fail-on geomean:2 --format json

  • gymrat compare main my-branch --env node-new

  • gymrat compare --env node-old --env node-new"""

_MEASURE_EPILOGUE = """
Examples:
  • gymrat measure --bench "npm run bench"
  • gymrat measure release=v2.0.0 --bench "npm run bench" --adapter mitata
  • gymrat measure main --bench "npm run bench" --record"""

_PROBE_EPILOGUE = """
Examples:
  • gymrat probe
  • gymrat probe --samples 10
  • gymrat probe decode/time --format json"""


def _version_callback(*, value: bool) -> None:
    """Print the installed package version and exit when ``--version`` is given.

    Args:
        value: Whether ``--version`` was passed on the command line.

    Raises:
        typer.Exit: Always — code 0 on success or closed pipe, code 2 when the
            write fails for another reason (reported through the error formatter).
    """
    if value:
        try:
            write_stdout(importlib.metadata.version("gymrat") + "\n")
        except OSError as error:
            exit_with_error(error)
        raise typer.Exit


_VersionOption = Annotated[
    bool,
    typer.Option(
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="show the version and exit",
    ),
]


app = typer.Typer(
    name="gymrat",
    help="Performance comparison tool for benchmarks",
    epilog=_ROOT_EPILOGUE,
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.callback()
def _root(
    *,
    color: ColorOption = None,
    debug: DebugOption = False,
    version: _VersionOption = False,
) -> None:
    """Route the shared ``--debug`` and ``--color`` flags."""
    _ = version  # consumed eagerly by its callback; declared so --version is a root option
    apply_command_flags(debug=debug, color=color)


app.command("init")(init_command)
app.command("compare", epilog=_COMPARE_EPILOGUE)(compare)
app.command("measure", epilog=_MEASURE_EPILOGUE)(measure)
app.command("probe", epilog=_PROBE_EPILOGUE)(probe)
app.command("doctor")(doctor_command)
app.command("start")(start)
app.command("iterate")(iterate)
app.command("keep")(keep)
app.command("discard")(discard)
app.command("finalize")(finalize)
app.command("stop")(stop)
app.command("status")(status)
app.command("sync")(sync)
app.command("supervise")(supervise_command)
app.command("export")(export_command)


def main() -> None:
    """Console-script entry: run the assembled app.

    ``prog_name`` is pinned so usage lines read ``gymrat`` no matter how the
    process was launched — the installed script, ``python -m gymrat``, or
    ``python -m gymrat.cli.app`` — since click would otherwise derive it from
    ``sys.argv[0]``.
    """
    app(prog_name="gymrat")


if __name__ == "__main__":
    main()
