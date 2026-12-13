"""Formatting helpers and frame builders for the supervise dashboard."""

from __future__ import annotations

from datetime import datetime, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from rich.console import Group
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Column, Table
from rich.text import Text

from gymrat.cli.style import (
    GLYPH_ERROR,
    STYLE_ALERT,
    STYLE_COUNT,
    STYLE_DONE,
    STYLE_LABEL,
    STYLE_META,
    STYLE_PENDING,
    STYLE_REGRESSED,
    STYLE_RUNNING,
)
from gymrat.cli.supervise.text import UNKNOWN_TOOL_NAME, loop_segments
from gymrat.cli.supervise.types import (
    Capped,
    Composing,
    Exiting,
    InFlight,
    Responding,
    RunningTool,
    Starting,
    Thinking,
    Waiting,
)
from gymrat.model import is_improvement
from gymrat.report.format import format_percent_delta
from gymrat.supervisor.events import ITERATE_SUMMARY
from gymrat.supervisor.tool_names import ITERATE_TOOL
from gymrat.utils import (
    MS_PER_SECOND,
    SHORT_SHA_LENGTH,
    abbreviate_home,
    format_cost,
    format_duration,
    hours_minutes_seconds,
    minutes_to_ms,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import RenderableType

    from gymrat.cli.supervise.reducer import ReporterState
    from gymrat.cli.supervise.text import LoopStyle
    from gymrat.cli.supervise.types import FinishedTool, Liveness, NestedActivity
    from gymrat.session.progress_file import ProgressSnapshot
    from gymrat.session.store import ReadSessionResult
    from gymrat.supervisor.exit_sequence import ExitPhase

# Bounds for the tool-name column: floor prevents jitter across short names
# (Read, Edit, Bash); ceiling prevents a long name from pushing the layout.
_MIN_TOOL_NAME_WIDTH = 5
_MAX_TOOL_NAME_WIDTH = 8

# Every summary row (time, cost, loop, best, turns) starts its content at this
# column, so the values line up under one another.
_SUMMARY_LABEL_WIDTH = 7

# Shown for a finished tool whose start was never seen, so its duration is not
# known.
_UNKNOWN_DURATION = "?"

_LOOP_STYLES: dict[LoopStyle, str | None] = {
    "alert": STYLE_ALERT,
    "count": STYLE_COUNT,
    "done": STYLE_DONE,
    "meta": STYLE_META,
    "pending": STYLE_PENDING,
    "plain": None,
    "regressed": STYLE_REGRESSED,
}
"""Theme style for each loop-summary style role; ``None`` leaves the run unstyled."""


# ---------------------------------------------------------------------------
# Time and cost formatting
# ---------------------------------------------------------------------------


def format_eta(ms: float) -> str:
    """Format a forward time estimate, rounding to whole seconds.

    Clamps to at least one second and drops a zero remainder in the lower tier
    (``60_000`` renders ``"~1m left"``, not ``"~1m 0s left"``).

    Args:
        ms: The forward time estimate in milliseconds.

    Returns:
        The ETA string, e.g. ``"~5s left"`` or ``"~1m left"``.
    """
    total_seconds = max(1, round(ms / MS_PER_SECOND))
    hours, minutes, seconds = hours_minutes_seconds(total_seconds)

    if hours == 0 and minutes == 0:
        return f"~{seconds}s left"
    if hours == 0:
        if seconds > 0:
            return f"~{minutes}m {seconds}s left"
        return f"~{minutes}m left"
    if minutes > 0:
        return f"~{hours}h {minutes:02d}m left"
    return f"~{hours}h left"


def _format_wall_clock(epoch_ms: int, tz: tzinfo | None) -> str:
    return datetime.fromtimestamp(epoch_ms / MS_PER_SECOND, tz).strftime("%H:%M:%S")


def _build_time_bar(elapsed_ms: int, max_minutes: float) -> RenderableType:
    max_ms = minutes_to_ms(max_minutes)
    elapsed = format_duration(elapsed_ms)
    remaining = format_duration(max(0, max_ms - elapsed_ms))
    progress = Progress(
        # The progress puts one space between columns, so the label column is
        # one narrower than the label width.
        TextColumn("time", table_column=Column(width=_SUMMARY_LABEL_WIDTH - 1)),
        BarColumn(bar_width=None),
        TextColumn(
            f"[{STYLE_RUNNING}]{elapsed}[/{STYLE_RUNNING}]"
            f"  [{STYLE_META}]cap in {remaining}[/{STYLE_META}]"
        ),
        auto_refresh=False,
        expand=True,
    )
    progress.add_task("time", total=max_ms, completed=min(elapsed_ms, max_ms))
    return progress


def _build_cost_text(cost_usd: float | None, max_usd: float | None) -> Text:
    text = Text(format_cost(cost_usd if cost_usd is not None else 0.0))
    if max_usd is not None:
        text.append(f" / {format_cost(max_usd)}")
    return _meta_row("cost", text)


# ---------------------------------------------------------------------------
# Loop and best summary
# ---------------------------------------------------------------------------


def build_loop_text(session_result: ReadSessionResult | None, max_iterations: int | None) -> Text:
    """Build the iteration-progress summary shown in the supervise frame.

    The content comes from :func:`loop_segments`, the same source the reducer's
    plain-mode line reads, so the styled and unstyled forms always agree.

    Args:
        session_result: The latest session read, or ``None`` when the session
            file has not been created yet.
        max_iterations: The configured iteration cap, shown as ``N/M`` in the
            label.  ``None`` when uncapped.

    Returns:
        A styled ``Text`` whose content depends on session state: pending when
        no session exists, a baseline-only note, a finalized marker, or a
        kept/discarded/last-delta summary for an in-progress run.
    """
    text = Text()
    for segment in loop_segments(session_result, max_iterations):
        text.append(segment.text, style=_LOOP_STYLES[segment.role])
    return text


def build_best_text(session_result: ReadSessionResult | None) -> Text | None:
    """The best-iteration content, without its ``best`` label.

    The label is styled by each caller — dim inside the dashboard frame, plain in
    the closing summary — so it is not baked into the shared content.

    Args:
        session_result: The session's results, or ``None`` when no session has run
            yet.

    Returns:
        The styled ``Text``, or ``None`` when no session exists or it has no best
        iteration.
    """
    if session_result is None or session_result.best is None:
        return None
    best = session_result.best
    delta = format_percent_delta(best.delta_pct)
    improved = is_improvement(best.delta_pct, best.direction)
    text = Text()
    text.append(delta, style=STYLE_DONE if improved else STYLE_REGRESSED)
    text.append(f" {best.label}")
    if best.baseline_sha is not None:
        text.append(f" vs baseline {best.baseline_sha[:SHORT_SHA_LENGTH]}", style=STYLE_META)
    text.append(f" (iteration {best.seq})", style=STYLE_META)
    return text


# ---------------------------------------------------------------------------
# Dashboard frame
# ---------------------------------------------------------------------------

IDLE_WARN_MS = 30_000
"""After 30 seconds of no tool activity, the liveness line escalates to alert styling."""


def _build_waiting_text(waiting: Waiting, now: int, tz: tzinfo | None) -> Text:
    ago = now - waiting.since
    if ago < IDLE_WARN_MS:
        return Text(f"  waiting  {format_duration(ago)}", style=STYLE_PENDING)
    idle = f"no output for {format_duration(ago)}"
    last = waiting.last_tool
    if last is None:
        return Text(idle, style=STYLE_ALERT)
    clock = _format_wall_clock(last.ended_at, tz)
    mark = f" {GLYPH_ERROR}" if last.result == "error" else ""
    label = f"(last tool: {_shown_tool_name(last)}{mark} at {clock})"
    return Text(f"{idle} {label}", style=STYLE_ALERT)


def exit_phase_text(phase: ExitPhase | Exiting) -> str:
    """The exit-sequence phase line both dashboard modes show, without elapsed time.

    Args:
        phase: The phase the run-end exit sequence is in.

    Returns:
        ``settling…`` while settling, otherwise the lock wait naming the holder's
        PID, or ``PID unknown`` when the holder cannot be read.
    """
    if phase.kind == "settling":
        return "settling…"
    holder = "unknown" if phase.pid is None else str(phase.pid)
    return f"waiting for gymrat (PID {holder})"


def _pending_label(liveness: Responding | Composing | Exiting) -> str:
    if isinstance(liveness, Composing):
        return f"preparing {liveness.tool_name}"
    if isinstance(liveness, Exiting):
        return exit_phase_text(liveness)
    return "responding"


def _build_liveness_text(
    liveness: Liveness,
    now: int,
    tz: tzinfo | None,
    *,
    tool_col: int,
) -> Text:
    match liveness:
        case Starting():
            return Text("starting", style=STYLE_PENDING)
        case InFlight(tool_name=name, since=since, input_summary=summary):
            elapsed = format_duration(now - since)
            wall = _format_wall_clock(since, tz)
            return Text(
                f"  {wall}  {name:<{tool_col}}  {summary}  {elapsed}",
                no_wrap=True,
                overflow="ellipsis",
            )
        case Thinking(since=since, estimated_tokens=tokens):
            elapsed = format_duration(now - since)
            return Text(
                f"  thinking  ~{tokens:,} tokens  {elapsed}",
                style=STYLE_PENDING,
                no_wrap=True,
                overflow="ellipsis",
            )
        case Responding(since=since) | Composing(since=since) | Exiting(since=since):
            elapsed = format_duration(now - since)
            return Text(f"  {_pending_label(liveness)}  {elapsed}", style=STYLE_PENDING)
        case Waiting():
            return _build_waiting_text(liveness, now, tz)
        case Capped(cap_type=cap_type, action=action):
            return Text(f"{action} ({cap_type})", style=STYLE_ALERT)
        case _:  # pragma: no cover - exhaustive over the liveness union
            assert_never(liveness)


def _shown_tool_name(tool: FinishedTool) -> str:
    return tool.tool_name if tool.tool_name is not None else UNKNOWN_TOOL_NAME


def _shown_tool_duration(duration_ms: int | None) -> str:
    if duration_ms is None:
        return _UNKNOWN_DURATION
    return "<1s" if duration_ms < MS_PER_SECOND else format_duration(duration_ms)


def _build_finished_tool_line(tool: FinishedTool, tz: tzinfo | None, *, tool_col: int) -> Text:
    wall_clock = _format_wall_clock(tool.ended_at, tz)
    duration = _shown_tool_duration(tool.duration_ms)
    is_error = tool.result == "error"

    glyph = f"{GLYPH_ERROR} " if is_error else ""
    name = _shown_tool_name(tool)
    line = f"  {wall_clock}  {name:<{tool_col}}  {tool.input_summary}  {glyph}{duration}"
    style = f"dim {STYLE_REGRESSED}" if is_error else STYLE_META

    return Text(line, style=style, no_wrap=True, overflow="ellipsis")


def _meta_row(label: str, content: Text | str) -> Text:
    """A summary row: a dim label followed by content that keeps its own styles."""
    row = Text(label.ljust(_SUMMARY_LABEL_WIDTH), style=STYLE_META)
    row.append(content)
    return row


def _build_summary_table(state: ReporterState, elapsed_ms: int) -> Table:
    summary = Table.grid(padding=(0, 1))
    summary.add_column()
    summary.add_row(_build_time_bar(elapsed_ms, state.max_minutes))
    summary.add_row(_build_cost_text(state.cost_usd, state.max_usd))
    loop_text = build_loop_text(state.session_result, state.max_iterations)
    summary.add_row(_meta_row("loop", loop_text))

    best_text = build_best_text(state.session_result)
    if best_text is not None:
        summary.add_row(_meta_row("best", best_text))

    if state.last_decision is not None:
        summary.add_row(_meta_row("turns", state.last_decision))

    return summary


def _tool_name_column_width(state: ReporterState) -> int:
    """Widest tool name among finished tools and the in-flight one, clamped to bounds."""
    tool_names = [_shown_tool_name(t) for t in state.finished_tools]
    if isinstance(state.liveness, InFlight):
        tool_names.append(state.liveness.tool_name)
    raw = max((len(n) for n in tool_names), default=_MIN_TOOL_NAME_WIDTH)
    return max(_MIN_TOOL_NAME_WIDTH, min(raw, _MAX_TOOL_NAME_WIDTH))


def _build_nested_activity_line(activity: NestedActivity, now: int) -> Text:
    """Build a dim ``↳`` line for nested subagent activity."""
    elapsed = format_duration(now - activity.since)
    if isinstance(activity, RunningTool):
        content = f"    ↳ {activity.tool_name} {activity.input_summary}  {elapsed}"
    else:
        match activity.phase:
            case "tool_input":
                label = f"preparing {activity.tool_name or UNKNOWN_TOOL_NAME}"
            case "responding":
                label = "responding"
            case "thinking":
                label = "thinking"
            case _ as unreachable:
                assert_never(unreachable)
        content = f"    ↳ {label}  {elapsed}"
    return Text(content, style=STYLE_META, no_wrap=True, overflow="ellipsis")


def _build_iterate_nest_row(
    liveness: InFlight,
    now: int,
    root: str,
    read_progress: Callable[[str], ProgressSnapshot | None],
) -> Text | None:
    """The iterate-progress row for an in-flight ``gymrat iterate`` call, or ``None``."""
    is_iterate = liveness.tool_name == ITERATE_TOOL or (
        liveness.tool_name == "Bash" and ITERATE_SUMMARY in liveness.input_summary
    )
    if not is_iterate:
        return None
    sidecar = read_progress(root)
    if sidecar is None or sidecar.written_at_ms is None:
        return None
    # A sidecar no newer than the call was left behind by a killed run.
    if sidecar.written_at_ms <= liveness.since:
        return None
    elapsed = format_duration(now - liveness.since)
    text = f"  passes {sidecar.passes_completed}/{sidecar.passes_total} · {elapsed}"
    remaining = sidecar.passes_total - sidecar.passes_completed
    if remaining > 0 and sidecar.last_pass_duration_ms > 0:
        text += f" · {format_eta(remaining * sidecar.last_pass_duration_ms)}"
    return Text(text, style=STYLE_META)


def _build_liveness_table(
    state: ReporterState,
    now: int,
    tz: tzinfo | None,
    *,
    tool_col: int,
    read_progress: Callable[[str], ProgressSnapshot | None],
) -> Table:
    liveness_table = Table.grid(padding=(0, 1))
    liveness_table.add_column()
    liveness_table.add_row(_build_liveness_text(state.liveness, now, tz, tool_col=tool_col))

    if isinstance(state.liveness, InFlight):
        nest_row = _build_iterate_nest_row(state.liveness, now, state.root, read_progress)
        if nest_row is not None:
            liveness_table.add_row(nest_row)

        nested = dict(state.nested).get(state.liveness.tool_use_id)
        if nested is not None:
            liveness_table.add_row(_build_nested_activity_line(nested, now))

    for tool in reversed(state.finished_tools):
        liveness_table.add_row(_build_finished_tool_line(tool, tz, tool_col=tool_col))

    return liveness_table


def _append_meta_field(text: Text, label: str, value: str) -> None:
    text.append(" · ", style=STYLE_META)
    text.append(label, style=STYLE_META)
    text.append(f" {value}")


def _build_title(state: ReporterState) -> Text:
    title = Text()
    title.append("supervise", style=STYLE_LABEL)
    fields = (
        ("session", state.session_id),
        ("branch", state.branch),
        ("model", state.model),
        ("effort", state.effort),
    )
    for label, value in fields:
        if value:
            _append_meta_field(title, label, value)
    return title


def log_path_text(log_path: str) -> Text:
    """Build a ``Text`` for a log path with an OSC 8 file hyperlink."""
    display = abbreviate_home(log_path)
    uri = Path(log_path).resolve().as_uri()
    return Text(display, style=f"link {uri}")


def build_frame(
    state: ReporterState,
    now: int,
    *,
    tz: tzinfo | None,
    read_progress: Callable[[str], ProgressSnapshot | None],
) -> RenderableType:
    """Assemble the supervise dashboard panel from the current reporter state.

    Args:
        state: The dashboard state to render.
        now: Current wall-clock time in milliseconds, used for every elapsed
            duration in the frame.
        tz: Timezone for wall-clock timestamps; ``None`` uses the local zone.
        read_progress: Reader for the iterate progress sidecar, keyed by project
            root.

    Returns:
        The dashboard panel, preceded by a log-path line when one is configured.
    """
    elapsed = now - state.launch_timestamp if state.launch_timestamp is not None else 0
    tool_col = _tool_name_column_width(state)

    body = Table.grid(padding=(0, 0))
    body.add_column()
    body.add_row(_build_summary_table(state, elapsed))
    body.add_row(
        _build_liveness_table(
            state,
            now,
            tz,
            tool_col=tool_col,
            read_progress=read_progress,
        )
    )

    panel = Panel(body, title=_build_title(state), title_align="left", border_style=STYLE_META)
    if not state.log_path:
        return panel
    log_line = Text("log: ")
    log_line.append_text(log_path_text(state.log_path))
    return Group(log_line, panel)
