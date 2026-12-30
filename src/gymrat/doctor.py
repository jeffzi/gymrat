"""The ``doctor`` diagnostic: report model, section builders, assembly, and renderers.

A :class:`DoctorReport` is a list of titled :class:`CheckSection`s over a shared
:class:`EnvironmentInfo`, with ok/warn/fail counts derived from every check. The
environment, config and workflow section builders are pure functions of their
inputs — the environment probe, the config inspection, the resolved workflow
config, and the state of each installed copy of the skill file.

:func:`build_doctor_report` is the single entry point that coordinates the git
probe, config inspection, and section builders into an assembled report. It takes
the working directory as ``cwd``; do not read ``Path.cwd()`` inside it. Its bench
section, built by :func:`build_bench_section`, validates bench configuration
without executing the bench command: the adapter name resolves, a bench command
is set, and the command's executable can be found the way the platform's shell
looks it up: a bare name on ``PATH`` (on Windows, in the bench's directory
first), a path on disk. That lookup reads the environment and the disk, so the
section's builder is the one that is not pure.

The text renderer styles each check with a status glyph, indents continuation
lines and hints under it, and closes with a caveat note and a status summary.
Color follows the project's :func:`render_lines` resolution — ``NO_COLOR`` /
``FORCE_COLOR`` and stdout's TTY status decide whether ANSI escapes appear. The
JSON renderer writes its document through :func:`gymrat.report.json_doc.render_document`,
the serializer shared with the compare, measure, probe, and loop JSON documents, so the output
is two-space-indented and carries no ANSI whatever the color settings.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from gymrat.adapters.registry import get_adapter
from gymrat.bench_executable import probe_bench_executable
from gymrat.bundled_skill import read_bundled_skill
from gymrat.config import (
    CONFIG_FILENAME,
    BenchlessConfig,
    CliFlags,
    ConfigInspection,
    StopConfig,
    inspect_config,
)
from gymrat.errors import GymratError
from gymrat.git import try_git
from gymrat.metric_name import escape_literal
from gymrat.report.json_doc import render_document
from gymrat.report.style import (
    format_hint,
    markup,
    render_lines,
)
from gymrat.scaffold import (
    CLAUDE_SKILL_PATH,
    DEFAULT_RUNBOOK_PATH,
    SKILL_RELATIVE_PATHS,
    blocked_init_paths,
    skill_copy_matches,
)
from gymrat.session.paths import NotAGitRepositoryError, repo_root
from gymrat.utils import balanced_counts_around, is_balanced, is_regular_file, os_error_reason

# ---------------------------------------------------------------------------
# report model and pure section builders
# ---------------------------------------------------------------------------


CheckStatus = Literal["ok", "warn", "fail"]
"""The outcome severity of a single diagnostic check."""

_WORKFLOW_SECTION_TITLE = "Workflow"

# The synthetic check name emitted when config errors collapse the workflow
# section; the renderer detects the skip by it.
_WORKFLOW_SKIP_CHECK_NAME = "workflow"

# The samples check lists the variant counts from 2 up to this one that the
# sample count balances.
_MAX_VARIANTS_CHECKED = 8


@dataclass(frozen=True, slots=True)
class Check:
    """One diagnostic probe: a status, a human detail line, and an optional fix hint."""

    name: str
    status: CheckStatus
    detail: str
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class CheckSection:
    """A titled group of related checks (e.g. "Environment", "Configuration")."""

    title: str
    checks: list[Check]


@dataclass(frozen=True, slots=True)
class EnvironmentInfo:
    """Version and platform context printed at the top of the doctor report."""

    gymrat_version: str
    python_version: str
    platform: str


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """The assembled report: sections, environment, and derived counts."""

    environment: EnvironmentInfo
    sections: list[CheckSection]
    ok_count: int
    warn_count: int
    fail_count: int

    @property
    def has_failures(self) -> bool:
        """Whether any check failed — the CLI reads this to choose exit code 0 versus 1."""
        return self.fail_count > 0


@dataclass(frozen=True, slots=True)
class GitEnvironment:
    """A probe of git's availability and repository status, resolved without raising.

    Attributes:
        git_available: Whether a git binary runs at all.
        inside_git_repo: Whether ``cwd`` sits inside a git repository.
        repo_root_dir: The repository root, or ``None`` outside a repository.
        git_error: Why repository detection failed, set only for a reason other
            than "not a git repository".
    """

    git_available: bool
    inside_git_repo: bool
    repo_root_dir: str | None = None
    git_error: str | None = None


type SkillCopyState = Literal["current", "differs", "missing"] | OSError | GymratError
"""How an installed copy of the skill file compares with the packaged one.

An ``OSError`` is why the copy could not be read, and a ``GymratError`` why the
packaged skill, which an installed copy is compared with, could not be.
"""


@dataclass(frozen=True, slots=True)
class SkillFiles:
    """What doctor read about the installed copies of the skill file.

    Attributes:
        copies: The state of each copy, keyed by its path relative to the
            project root, in report order.
        blocked_paths: The entries that make ``gymrat init`` refuse to run, at
            the path of the config, the runbook or a copy; each has to be
            removed first. One at the runbook's path does not stop
            ``gymrat init --no-runbook``.
        config_at_root: Whether the project root has a ``gymrat.toml``; without
            one, ``gymrat init`` requires ``--bench``.
    """

    copies: dict[str, SkillCopyState]
    blocked_paths: list[str]
    config_at_root: bool


def create_doctor_report(
    environment: EnvironmentInfo, sections: list[CheckSection]
) -> DoctorReport:
    """Assemble ``sections`` into a report, deriving ok/warn/fail counts from every check."""
    counts: Counter[CheckStatus] = Counter(
        check.status for section in sections for check in section.checks
    )

    return DoctorReport(
        environment=environment,
        sections=sections,
        ok_count=counts["ok"],
        warn_count=counts["warn"],
        fail_count=counts["fail"],
    )


def build_environment_section(git: GitEnvironment) -> CheckSection:
    """FAIL when git is absent from PATH; WARN outside a repo or when the root won't resolve."""
    checks = [
        _presence_check(
            Check(
                name="git",
                status="fail",
                detail="git is not available on PATH",
                hint="Install git: https://git-scm.com/downloads",
            ),
            present=git.git_available,
            ok_detail="git is available on PATH",
        ),
        _presence_check(
            Check(
                name="git repository",
                status="warn",
                detail="current directory is not inside a git repository",
                hint="The compare command resolves refs against a git repository",
            ),
            present=git.inside_git_repo,
            ok_detail="current directory is inside a git repository",
        ),
    ]

    if git.git_error is not None:
        checks.append(
            Check(
                name="git repository root",
                status="warn",
                detail=f"could not determine the repository root: {git.git_error}",
                hint=(
                    "Falling back to the current directory; commands may operate on the wrong path"
                ),
            )
        )

    return CheckSection(title="Environment", checks=checks)


def build_config_section(inspection: ConfigInspection) -> CheckSection:
    """One FAIL per collected config problem; a single OK when clean or absent."""
    if inspection.problems:
        checks = [
            Check(name="config", status="fail", detail=problem) for problem in inspection.problems
        ]
    else:
        detail = (
            "No config file found; operating with defaults only"
            if inspection.config_path is None
            else f"Config file loaded: {inspection.config_path}"
        )
        checks = [Check(name="config", status="ok", detail=detail)]

    return CheckSection(title="Configuration", checks=checks)


def _presence_check(missing: Check, *, present: bool, ok_detail: str) -> Check:
    """``missing`` when the piece it checks is absent, else an OK check of the same name."""
    return Check(name=missing.name, status="ok", detail=ok_detail) if present else missing


def _skipped_section(title: str, check_name: str) -> CheckSection:
    """The placeholder a section collapses to when config errors leave nothing to check."""
    return CheckSection(
        title=title,
        checks=[Check(name=check_name, status="ok", detail="Skipped — fix config errors first")],
    )


def _skill_file_check(
    path: str, state: SkillCopyState, *, install_hint: str, replace_hint: str
) -> Check:
    name = "skill file"
    if isinstance(state, GymratError):
        detail = f"Could not compare {path} with the packaged skill file: {state}"
        return Check(name=name, status="warn", detail=detail, hint=state.hint)
    if isinstance(state, OSError):
        detail = f"Could not check the skill file {path}: {os_error_reason(state)}"
        return Check(name=name, status="warn", detail=detail)
    if state == "missing":
        agents = "Claude Code" if path == CLAUDE_SKILL_PATH else "agents that read .agents/skills"
        detail = f"No skill file at {path} — {agents} won't have gymrat's workflow instructions"
        return Check(name=name, status="warn", detail=detail, hint=install_hint)
    if state == "differs":
        detail = f"{path} differs from the skill file shipped with the installed gymrat"
        return Check(name=name, status="fail", detail=detail, hint=replace_hint)
    return Check(name=name, status="ok", detail=f"Skill file is installed: {path}")


def _init_instruction(skill_files: SkillFiles, *, with_runbook: bool) -> str:
    """The init command that runs in this project, after the entries to remove first."""
    blocked = [
        path for path in skill_files.blocked_paths if with_runbook or path != DEFAULT_RUNBOOK_PATH
    ]
    run_prefix = f"Remove {' and '.join(blocked)}, then run" if blocked else "Run"
    runbook_option = "" if with_runbook else " --no-runbook"
    bench_option = "" if skill_files.config_at_root else ' --bench "<command>"'
    return f"{run_prefix} `gymrat init{runbook_option}{bench_option}`"


def _skill_file_checks(skill_files: SkillFiles) -> list[Check]:
    """One check per copy, each hint naming an init command that runs in this project."""
    refresh_instruction = _init_instruction(skill_files, with_runbook=False)
    none_installed = all(state == "missing" for state in skill_files.copies.values())
    install_hint = (
        f"{_init_instruction(skill_files, with_runbook=True)} to scaffold the project."
        if none_installed
        else f"{refresh_instruction} to install it."
    )
    replace_hint = f"{refresh_instruction}. It replaces the file, edits included."
    return [
        _skill_file_check(path, state, install_hint=install_hint, replace_hint=replace_hint)
        for path, state in skill_files.copies.items()
    ]


def build_workflow_section(
    config: BenchlessConfig | None,
    *,
    skill_files: SkillFiles,
    config_path: str | None = None,
    init_reaches_config: bool = True,
) -> CheckSection:
    """WARN for each missing workflow piece (skill files, checks, stop, runbook) with a fix hint.

    The section FAILS on a copy of the skill file that differs from the
    packaged one, and on an odd sample count, which no run of two or more
    variants can balance.

    Without a settled config the individual checks are meaningless, so the
    section collapses to a single skip placeholder.

    Args:
        config: The settled benchless configuration to check against, or
            ``None`` when config inspection found problems.
        skill_files: The installed copies of the skill file, each reported in a
            check of its own.
        config_path: The config file doctor read, or ``None`` when none was
            found. It picks the runbook fix: ``gymrat init`` leaves an existing
            config file as it is, so the stub comes from ``gymrat init`` and the
            key has to be added to that file by hand.
        init_reaches_config: Whether ``gymrat init`` writes its runbook stub
            beside ``config_path``, where the runbook key resolves. When it does
            not (a config file named by ``--config`` or ``GYMRAT_CONFIG``), the
            fix asks for a runbook next to that file instead.

    Returns:
        The assembled workflow check section.
    """
    if config is None:
        return _skipped_section(_WORKFLOW_SECTION_TITLE, _WORKFLOW_SKIP_CHECK_NAME)

    init_instruction = _init_instruction(skill_files, with_runbook=True)
    if config_path is None:
        runbook_fix = f"{init_instruction} to create a runbook, or add `runbook` to gymrat.toml."
    elif init_reaches_config:
        runbook_fix = (
            f"{init_instruction} to create the runbook stub, then add "
            f'`runbook = "{DEFAULT_RUNBOOK_PATH}"` to {config_path}.'
        )
    else:
        runbook_fix = (
            f"Write a runbook next to {config_path}, then add "
            f'`runbook = "{DEFAULT_RUNBOOK_PATH}"` to it.'
        )
    checks = [
        *_skill_file_checks(skill_files),
        _presence_check(
            Check(
                name="checks",
                status="warn",
                detail="checks is not configured",
                hint="Without checks, keep cannot gate commits",
            ),
            present=config.checks is not None,
            ok_detail=f"checks: {config.checks}",
        ),
        _build_stop_check(config.stop),
        _presence_check(
            Check(
                name="runbook",
                status="warn",
                detail="runbook is not configured",
                hint=f"{runbook_fix} Without one, supervise has no instructions to follow.",
            ),
            present=config.runbook is not None,
            ok_detail=f"runbook: {config.runbook}",
        ),
        _build_samples_check(config.samples),
    ]

    return CheckSection(title=_WORKFLOW_SECTION_TITLE, checks=checks)


def _build_stop_check(stop: StopConfig | None) -> Check:
    """OK echoing whichever stop keys are set; WARN when stop is absent or empty."""
    parts: list[str] = []
    if stop is not None:
        if stop.target_value is not None:
            parts.append(f"target_value: {stop.target_value}")
        if stop.max_iterations is not None:
            parts.append(f"max_iterations: {stop.max_iterations}")
    if parts:
        return Check(name="stop", status="ok", detail=f"stop: {', '.join(parts)}")

    return Check(
        name="stop",
        status="warn",
        detail="stop is not configured",
        hint="Without stop, a session has no finish line",
    )


def _join_with_or(items: list[str]) -> str:
    """``a``, ``a or b``, ``a, b or c``: the items as one English alternative."""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} or {items[-1]}"


def _build_samples_check(samples: int) -> Check:
    """OK naming the variant counts ``samples`` balances; FAIL when it balances none of them."""
    variants = [
        str(count) for count in range(2, _MAX_VARIANTS_CHECKED + 1) if is_balanced(samples, count)
    ]
    if variants:
        return Check(
            name="samples",
            status="ok",
            detail=f"samples: {samples} — balances {_join_with_or(variants)} variants",
        )

    nearest = [str(count) for count in balanced_counts_around(samples, 2)]
    return Check(
        name="samples",
        status="fail",
        detail=f"samples: {samples} — balances one variant only",
        hint=(
            "`iterate` and `compare` refuse an odd count; "
            f"`measure` and `probe` still run — use {_join_with_or(nearest)}"
        ),
    )


# ---------------------------------------------------------------------------
# renderers
# ---------------------------------------------------------------------------


_STATUS_GLYPHS: dict[CheckStatus, str] = {"ok": "✓", "warn": "⚠", "fail": "✗"}
_STATUS_STYLES: dict[CheckStatus, str] = {"ok": "green", "warn": "yellow", "fail": "red"}

# Continuation lines and hints align under the status glyph, two spaces past its
# two-space indent.
_DETAIL_INDENT = "    "

_NOTE_WORKFLOW_RAN = (
    "Note: prepare scripts were not run; only the location and content of the "
    "skill files were checked (presence ≠ loaded)."
)
_NOTE_WORKFLOW_SKIPPED = (
    "Note: prepare scripts were not run; workflow checks (including the "
    "skill file checks) were skipped because config errors block them."
)


def _workflow_was_skipped(report: DoctorReport) -> bool:
    """Whether config problems made the workflow section collapse to the skip placeholder.

    When that happened the report says nothing about the skill files, so the
    caveat note drops the claim that they were checked.

    Args:
        report: The doctor report whose workflow section is checked.

    Returns:
        ``True`` when the report carries the skip placeholder.
    """
    return any(
        check.name == _WORKFLOW_SKIP_CHECK_NAME
        for section in report.sections
        for check in section.checks
    )


def _header_line(report: DoctorReport) -> str:
    env = report.environment
    name = markup(f"gymrat v{env.gymrat_version}", "bold")
    rest = markup(f" · python {env.python_version} · {env.platform}", "dim")
    return f"{name}{rest}"


def _check_lines(status: CheckStatus, detail: str, hint: str | None) -> list[str]:
    glyph = markup(_STATUS_GLYPHS[status], _STATUS_STYLES[status])
    first, *continuations = detail.split("\n")
    lines = [f"  {glyph} {escape_literal(first, before_tag=False)}"]
    lines.extend(
        f"{_DETAIL_INDENT}{escape_literal(line, before_tag=False)}" for line in continuations
    )
    if hint is not None:
        lines.append(f"{_DETAIL_INDENT}{format_hint(hint)}")
    return lines


def render_doctor_report(report: DoctorReport, *, color: bool | None = None) -> str:
    """Render a doctor report as styled text for the terminal.

    Args:
        report: The assembled doctor report.
        color: Explicit color choice — ``True`` forces ANSI, ``False``
            suppresses it, ``None`` defers to the environment and TTY.

    Returns:
        The rendered report string, with or without ANSI escapes.
    """
    lines: list[str] = [_header_line(report), ""]

    for section in report.sections:
        lines.append(markup(section.title, "bold"))
        for check in section.checks:
            lines.extend(_check_lines(check.status, check.detail, check.hint))
        lines.append("")

    note = _NOTE_WORKFLOW_SKIPPED if _workflow_was_skipped(report) else _NOTE_WORKFLOW_RAN
    lines.append(markup(note, "dim"))
    lines.append("")

    segments: list[tuple[int, tuple[str, str], CheckStatus]] = [
        (report.ok_count, ("ok", "ok"), "ok"),
        (report.warn_count, ("warning", "warnings"), "warn"),
        (report.fail_count, ("failure", "failures"), "fail"),
    ]
    parts: list[str] = []
    for count, (singular, plural), status in segments:
        if count == 0:
            continue
        word = singular if count == 1 else plural
        colored_count = markup(str(count), _STATUS_STYLES[status])
        parts.append(f"{colored_count} {word}")
    lines.append(" · ".join(parts))

    return render_lines(*lines, color=color)


def render_doctor_json(report: DoctorReport) -> str:
    """Serialize the report as JSON for machine consumption, keyed in snake_case.

    Args:
        report: The assembled doctor report.

    Returns:
        The two-space-indented JSON document: ``schema_version``, then fields
        in model declaration order followed by ``has_failures``, a check
        without a hint carrying ``"hint": null``.
    """
    document: dict[str, object] = {**asdict(report), "has_failures": report.has_failures}
    return render_document(document)


# ---------------------------------------------------------------------------
# report assembly
# ---------------------------------------------------------------------------


_BENCH_TITLE = "Bench"


def detect_git_environment(cwd: str) -> GitEnvironment:
    """Probe git's availability and repository status from ``cwd``, without raising."""
    git_available = try_git(["--version"], cwd, allow_interrupt=True) is None
    if not git_available:
        return GitEnvironment(git_available=False, inside_git_repo=False)

    try:
        return GitEnvironment(
            git_available=True, inside_git_repo=True, repo_root_dir=repo_root(cwd)
        )
    except NotAGitRepositoryError:
        return GitEnvironment(git_available=True, inside_git_repo=False)
    except GymratError as error:
        return GitEnvironment(git_available=True, inside_git_repo=True, git_error=str(error))


def build_bench_section(*, bench: str | None, adapter: str | None, base_dir: str) -> CheckSection:
    """Build the "Bench" section by validating config, without running anything.

    Without a settled adapter the section collapses to a single skip
    placeholder: the config never settled, so a FAIL would be misleading.

    Args:
        bench: The configured bench command, or ``None`` if none is set.
        adapter: The settled adapter's name, or ``None`` when config inspection
            found problems.
        base_dir: The directory the bench runs in. An executable given as a path
            and relative PATH entries are resolved against it; on Windows a bare
            name is searched for there first.

    Returns:
        The assembled bench check section.
    """
    if adapter is None:
        return _skipped_section(_BENCH_TITLE, "bench")

    try:
        get_adapter(adapter)
    except GymratError as error:
        return CheckSection(
            title=_BENCH_TITLE,
            checks=[Check(name="adapter", status="fail", detail=str(error), hint=error.hint)],
        )
    checks: list[Check] = [Check(name="adapter", status="ok", detail=f"adapter: {adapter}")]

    if bench is None:
        checks.append(
            Check(
                name="bench",
                status="fail",
                detail="No bench command configured",
                hint='Set the bench command with --bench or the "bench" config key',
            )
        )
        return CheckSection(title=_BENCH_TITLE, checks=checks)

    checks.append(Check(name="bench", status="ok", detail=f"bench: {bench}"))

    probe = probe_bench_executable(bench, base_dir)
    if probe is not None:
        status: CheckStatus = "ok" if probe.can_run else "warn"
        checks.append(Check(name="executable", status=status, detail=probe.detail))

    return CheckSection(title=_BENCH_TITLE, checks=checks)


def _environment_info() -> EnvironmentInfo:
    return EnvironmentInfo(
        gymrat_version=importlib.metadata.version("gymrat"),
        python_version=platform.python_version(),
        platform=sys.platform,
    )


def _init_reaches_config(config_path: str, base_dir: str) -> bool:
    """Whether ``config_path`` is ``base_dir``'s ``gymrat.toml``, named from ``base_dir`` itself."""
    config = Path(config_path)
    try:
        # A relative runbook resolves beside the path that names the config, so a link in
        # another directory does not count even when it leads to the same file.
        return config.parent.samefile(base_dir) and config.samefile(Path(base_dir, CONFIG_FILENAME))
    except OSError:
        # A missing file or a symlink loop is no config init could reach.
        return False


def _skill_copy_state(copy: Path, packaged: str | GymratError) -> SkillCopyState:
    """Compare ``copy`` with ``packaged``, the packaged text or the error that kept it unread."""
    installed = is_regular_file(copy)
    if isinstance(installed, OSError):
        return installed
    if not installed:
        return "missing"
    if isinstance(packaged, GymratError):
        return packaged
    try:
        return "current" if skill_copy_matches(copy, packaged) else "differs"
    except OSError as error:
        return error


def _read_skill_files(base_dir: Path) -> SkillFiles:
    """Read every copy of the skill file under ``base_dir``, recording failures, never raising."""
    try:
        packaged: str | GymratError = read_bundled_skill()
    except GymratError as error:
        packaged = error
    return SkillFiles(
        copies={
            path: _skill_copy_state(base_dir / path, packaged) for path in SKILL_RELATIVE_PATHS
        },
        blocked_paths=blocked_init_paths(base_dir),
        config_at_root=is_regular_file(base_dir / CONFIG_FILENAME) is True,
    )


def build_doctor_report(flags: CliFlags, cwd: str) -> DoctorReport:
    """Coordinate the git probe, config inspection, and section builders into a single report.

    Args:
        flags: The command-line overrides to apply during config inspection.
        cwd: The working directory to probe git and config from.

    Returns:
        The assembled doctor report with environment, config, workflow, and bench
        sections.
    """
    git_env = detect_git_environment(cwd)
    base_dir = git_env.repo_root_dir or cwd

    inspection = inspect_config(flags, base_dir)

    env_section = build_environment_section(git_env)
    config_section = build_config_section(inspection)
    settled = inspection.config
    workflow_section = build_workflow_section(
        settled,
        skill_files=_read_skill_files(Path(base_dir)),
        config_path=inspection.config_path,
        # init writes its stub into base_dir, beside the implicit gymrat.toml only.
        init_reaches_config=inspection.config_path is None
        or _init_reaches_config(inspection.config_path, base_dir),
    )
    bench_section = build_bench_section(
        bench=inspection.bench,
        adapter=settled.adapter if settled is not None else None,
        base_dir=base_dir,
    )

    return create_doctor_report(
        _environment_info(),
        [env_section, config_section, workflow_section, bench_section],
    )
