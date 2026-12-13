"""The optimization-loop subcommands: iterate, keep, discard, status.

Each command resolves configuration at the repository root and holds the
single-flight lock for the duration. ``discard`` prompts before taking the lock
so the repository is not held hostage to a reader who never answers; the session
id from prompt time guards the locked revert. ``iterate`` routes SIGINT/SIGTERM
into an abort event so an interrupted iteration abandons the current sample.
``keep`` runs under the same termination cleanup, so a signal that lands during
its checks kills the checks process group before the process exits.
"""

from __future__ import annotations

import asyncio
import sys
import traceback
from typing import TYPE_CHECKING, Annotated

import typer
from rich.prompt import Confirm
from rich.text import Text

from gymrat import utils
from gymrat.cli.budget_report import (
    budget_snapshot,
    render_budget_report,
    wants_json,
    write_budget_report,
)
from gymrat.cli.console import (
    apply_command_flags,
    is_debug_mode,
    resolve_stream_color,
    stderr_console,
)
from gymrat.cli.exit import exit_with_error, run_cli, write_stdout
from gymrat.cli.iterate.progress import IterateRenderer
from gymrat.cli.iterate.state import IterationFacts
from gymrat.cli.options import (
    AdapterOption,
    BenchOption,
    ColorOption,
    ConfigOption,
    DebugOption,
    FormatOption,
    OutputFormat,
    PrepareOption,
    SamplesOption,
    TimeoutOption,
)
from gymrat.cli.run_setup import SharedFlags, resolve_render_mode
from gymrat.cli.supervised import guard_supervised_origin
from gymrat.command_run import CommandTrace, with_repo_lock
from gymrat.config import CliFlags, config_trace_args, resolve_benchless_config, resolve_config
from gymrat.errors import GATE_EXIT_CODE
from gymrat.exec import kill_live_process_groups
from gymrat.loop.discard import DiscardResult, discard_session
from gymrat.loop.iterate import IterateOptions, IterateResult, iterate_session
from gymrat.loop.keep import KeepOptions, KeepResult, keep_session
from gymrat.loop.status import status_data, status_session
from gymrat.loop.stop_condition import LoopStopError
from gymrat.report.json_doc import (
    discard_document,
    iterate_document,
    iterate_stop_document,
    keep_document,
    render_document,
    status_document,
)
from gymrat.session.paths import repo_root
from gymrat.session.progress_file import SidecarWriter, clear_progress
from gymrat.session.store import require_open_session
from gymrat.signals import install_termination_cleanup
from gymrat.utils import MS_PER_SECOND, fan_out, is_tty, os_error_reason, write_and_flush

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from gymrat.utils import WarnSink

_VerboseOption = Annotated[
    bool, typer.Option("--verbose", "-v", help="keep the progress tree visible after the run")
]
_AllowUnimprovedOption = Annotated[
    bool,
    typer.Option(
        "--allow-unimproved",
        help="keep the edit even when the iteration was not improved",
    ),
]
_ForceOption = Annotated[bool, typer.Option("--force", "-f", help="skip the confirmation prompt")]
_KeepMessageOption = Annotated[
    str | None,
    typer.Option("--message", "-m", help="commit message for the kept edit"),
]

# ---------------------------------------------------------------------------
# Termination signals
# ---------------------------------------------------------------------------


async def run_with_signal_abort[T](
    execute: Callable[[asyncio.Event], Awaitable[T]],
) -> T:
    """Run ``execute`` with an abort event a termination signal trips.

    A ``SIGINT`` / ``SIGTERM`` sets the abort event so the current sample is
    abandoned rather than the process being torn down mid-command. The signal
    handler owns the exit itself (``128 +`` the signal number); this only wires
    the event and always removes the cleanup afterward, so a completed run
    leaves no handler behind.

    On the signal path the loop cannot resume to act on the abort before the
    process exits, so the cleanup kills any live exec-spawned group synchronously
    before setting the event; the event still drives the async abort race when
    the loop does keep running.

    Args:
        execute: An async callable that receives the abort event, to hand the
            in-flight bench, and returns the run result.

    Returns:
        The value returned by ``execute``.
    """
    abort = asyncio.Event()

    def terminate() -> None:
        kill_live_process_groups()
        abort.set()

    uninstall = install_termination_cleanup(terminate)
    try:
        return await execute(abort)
    finally:
        uninstall()


# ---------------------------------------------------------------------------
# Iterate
# ---------------------------------------------------------------------------


def _subscriber_failure_sink(warn: WarnSink) -> Callable[[Exception], None]:
    # fan_out hands over only the exception, never the subscriber that raised
    # it, so a failure recurring on every event is recognized by its text. An
    # OSError's text names the file it hit, and each atomic write targets a
    # fresh temporary file, so its reason stands in for the text.
    reported: set[tuple[type[Exception], str]] = set()

    def report(error: Exception) -> None:
        key = (type(error), os_error_reason(error))
        if key in reported:
            return
        reported.add(key)
        message = f"warning: {error}"
        if is_debug_mode():
            message += "\n" + "".join(traceback.format_exception(error)).rstrip()
        warn(message)

    return report


async def _iterate_body(
    trace: CommandTrace,
    root: str,
    flags: CliFlags,
    *,
    verbose: bool,
    resolved_color: bool,
) -> IterateResult:
    # The repository lock is held here, so no live run owns the sidecar: one that
    # exists was left by a killed run. Outside the lock it could be a rival's.
    clear_progress(root)
    guard_supervised_origin(root, "iterate")
    resolved = resolve_config(flags, root)
    required = require_open_session(root, "iterate")

    mode = resolve_render_mode()
    console = stderr_console()
    seq = required.state.last_seq + 1
    # Pre-set to the unsettled seq so refusals carry it; success overwrites below.
    trace.seq = required.state.last_seq
    metric_count = len(resolved.metrics) if resolved.metrics is not None else 0
    facts = IterationFacts(
        seq=seq,
        session_id=required.session.session_id,
        sample_count=resolved.samples,
        metric_count=metric_count,
        primary_metric=resolved.primary,
        checks_cmd=resolved.checks,
        has_before_hook=resolved.hooks is not None and resolved.hooks.before is not None,
        has_after_hook=resolved.hooks is not None and resolved.hooks.after is not None,
    )
    renderer = IterateRenderer(
        mode,
        console,
        facts,
        verbose=verbose,
        clock=lambda: utils.monotonic_ms() / MS_PER_SECOND,
    )
    sidecar_writer = SidecarWriter(root)
    on_progress = fan_out(
        [renderer.report, sidecar_writer], _subscriber_failure_sink(renderer.warn)
    )
    uninstall_progress_cleanup = install_termination_cleanup(lambda: clear_progress(root))
    try:
        result = await run_with_signal_abort(
            lambda abort: iterate_session(
                root,
                resolved,
                IterateOptions(abort=abort, on_progress=on_progress, warn=renderer.warn),
                color=resolved_color,
            )
        )
        trace.seq = result.record.seq
        return result
    finally:
        renderer.stop()
        uninstall_progress_cleanup()
        clear_progress(root)


def iterate(  # noqa: PLR0913 -- one parameter per CLI flag, mirroring the shared option surface
    *,
    bench: BenchOption = None,
    prepare: PrepareOption = None,
    adapter: AdapterOption = None,
    samples: SamplesOption = None,
    timeout: TimeoutOption = None,
    config: ConfigOption = None,
    color: ColorOption = None,
    verbose: _VerboseOption = False,
    output_format: FormatOption = OutputFormat.text,
    debug: DebugOption = False,
) -> None:
    """Measure the session's experiment worktree against its baseline."""
    apply_command_flags(debug=debug, color=color)

    resolved_color = resolve_stream_color(None, sys.stdout)
    flags = SharedFlags(
        bench=bench,
        prepare=prepare,
        adapter=adapter,
        samples=samples,
        timeout=timeout,
        config=config,
        format=output_format,
    )

    iterate_args = config_trace_args(flags)

    async def run() -> None:
        root = repo_root()
        try:
            result = await with_repo_lock(
                "iterate",
                lambda trace: _iterate_body(
                    trace, root, flags, verbose=verbose, resolved_color=resolved_color
                ),
                args=iterate_args,
                root=root,
            )
        except LoopStopError as error:
            trailer, summary = budget_snapshot(root)
            if wants_json(flags):
                write_stdout(render_document(iterate_stop_document(str(error)), summary) + "\n")
                raise typer.Exit(GATE_EXIT_CODE) from None
            if trailer:
                write_and_flush(sys.stderr, trailer.lstrip("\n") + "\n")
            exit_with_error(error, GATE_EXIT_CODE)
        write_budget_report(
            root,
            flags,
            document=lambda: iterate_document(result.record, result.hooks),
            text_report=result.report,
        )

    run_cli(run)


# ---------------------------------------------------------------------------
# Keep
# ---------------------------------------------------------------------------


def keep(  # noqa: PLR0913 -- one parameter per CLI flag
    *,
    timeout: TimeoutOption = None,
    config: ConfigOption = None,
    message: _KeepMessageOption = None,
    allow_unimproved: _AllowUnimprovedOption = False,
    output_format: FormatOption = OutputFormat.text,
    color: ColorOption = None,
    debug: DebugOption = False,
) -> None:
    """Commit the session's measured edit once its checks pass."""
    apply_command_flags(debug=debug, color=color)

    resolved_color = resolve_stream_color(None, sys.stdout)
    flags = SharedFlags(config=config, timeout=timeout, format=output_format)

    # A false flag stays out of the record, as an unset one does.
    keep_args = config_trace_args(flags, message=message, allow_unimproved=allow_unimproved or None)

    async def run() -> None:
        root = repo_root()

        async def body(trace: CommandTrace) -> KeepResult:
            # Keep has no sample to abandon, so the abort event goes unused: the
            # runner is here for its cleanup, which kills the checks process
            # group before a termination signal ends the process.
            keep_result = await run_with_signal_abort(
                lambda _abort: keep_session(
                    root,
                    resolve_benchless_config(flags, root),
                    KeepOptions(
                        message=message,
                        allow_unimproved=allow_unimproved,
                        warn_color=resolve_stream_color(None, sys.stderr),
                    ),
                    color=resolved_color,
                )
            )
            trace.seq = keep_result.record.seq
            if keep_result.record.status == "blocked":
                trace.gate = True
                trace.reason = keep_result.record.reason
            return keep_result

        result = await with_repo_lock("keep", body, args=keep_args, root=root)
        write_budget_report(
            root,
            flags,
            document=lambda: keep_document(result),
            text_report=result.report,
        )
        if result.record.status == "blocked":
            raise typer.Exit(GATE_EXIT_CODE)

    run_cli(run)


# ---------------------------------------------------------------------------
# Discard
# ---------------------------------------------------------------------------


def _confirm_discard(worktree: str) -> bool:
    # A Text question skips markup and emoji parsing, so the path prints as typed.
    question = Text(
        f"discard will revert uncommitted changes in {worktree}.\nProceed?", style="prompt"
    )
    console = stderr_console()
    # Soft wrap hands line breaking to the terminal; rich would otherwise split or
    # crop a path longer than the console width.
    console.soft_wrap = True
    try:
        return Confirm.ask(question, console=console, default=False)
    except EOFError:
        return False


def discard(
    *,
    force: _ForceOption = False,
    output_format: FormatOption = OutputFormat.text,
    color: ColorOption = None,
    debug: DebugOption = False,
) -> None:
    """Revert the session's experiment worktree to its last commit."""
    apply_command_flags(debug=debug, color=color)
    flags = SharedFlags(format=output_format)

    async def run() -> None:
        root = repo_root()
        confirmed_session_id: str | None = None
        if is_tty(sys.stdin) and not force:
            required = require_open_session(root, "discard")
            confirmed_session_id = required.session.session_id
            # With stderr closed the question cannot be shown, so there is no
            # consent to act on — and no stream to report the decline on.
            if sys.stderr is None:
                raise typer.Exit(GATE_EXIT_CODE)
            if not _confirm_discard(required.session.worktrees.experiment):
                write_and_flush(sys.stderr, "discard cancelled\n")
                raise typer.Exit(GATE_EXIT_CODE)

        async def body(trace: CommandTrace) -> DiscardResult:
            discard_result = discard_session(root, confirmed_session_id)
            if discard_result.record is not None:
                trace.seq = discard_result.record.seq
            return discard_result

        result = await with_repo_lock(
            "discard", body, args=config_trace_args(flags, force=force or None), root=root
        )
        write_budget_report(
            root,
            flags,
            document=lambda: discard_document(result),
            text_report=result.report,
        )

    run_cli(run)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


def status(
    *,
    config: ConfigOption = None,
    output_format: FormatOption = OutputFormat.text,
    color: ColorOption = None,
    debug: DebugOption = False,
) -> None:
    """Show this repository's session history, read from its log."""
    apply_command_flags(debug=debug, color=color)

    resolved_color = resolve_stream_color(None, sys.stdout)
    flags = SharedFlags(config=config, format=output_format)

    async def run() -> None:
        root = repo_root()

        async def body(_trace: CommandTrace) -> str:
            return render_budget_report(
                root,
                flags,
                document=lambda: status_document(status_data(root)),
                render_text=lambda: status_session(
                    root, resolve_benchless_config(flags, root), color=resolved_color
                ),
            )

        report = await with_repo_lock("status", body, args=config_trace_args(flags), root=root)
        write_stdout(report + "\n")

    run_cli(run)
