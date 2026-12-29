"""Tests for ``gymrat doctor``'s report model, section builders, assembly and renderers.

The report model (``create_doctor_report`` count aggregation) and the pure
environment, config, and workflow section builders run with no mocks — every
input is a plain dataclass, so a builder's status/detail/hint output is
asserted directly. The bench section uses the real adapter registry and
patches ``shutil.which`` to control executable availability.

The report assembly (``build_doctor_report``) coordinates the section builders,
config inspection, and git environment probe to produce a ``DoctorReport``;
those tests run it against a real directory and verify that config problems
and adapter flags reach the bench section, that each installed copy of the skill
file gets its own status and hint, and that ``detect_git_environment`` maps
git-missing, outside-repo, and unresolvable root to distinct ``GitEnvironment``
outcomes without raising.

The text renderer is pinned by one golden per named scenario (glyphs, hint
and multi-line indentation, caveat note, summary counts).
"""

import errno
import os
import re
import shutil
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from syrupy.assertion import SnapshotAssertion

from gymrat.bundled_skill import read_bundled_skill
from gymrat.config import BenchlessConfig, CliFlags, ConfigInspection, StopConfig
from gymrat.doctor import (
    Check,
    CheckSection,
    DoctorReport,
    GitEnvironment,
    SkillFiles,
    build_bench_section,
    build_config_section,
    build_doctor_report,
    build_environment_section,
    build_workflow_section,
    create_doctor_report,
    detect_git_environment,
    render_doctor_report,
)
from gymrat.errors import GymratError
from gymrat.scaffold import (
    CLAUDE_SKILL_PATH,
    DEFAULT_RUNBOOK_PATH,
    SKILL_RELATIVE_PATHS,
)
from gymrat.session.paths import repository_lookup_error
from tests._ansi import strip_ansi
from tests._config import benchless_config as _config
from tests._doctor_fixtures import doctor_report, environment_info, single_check_report
from tests._git import refuse_git_lookups
from tests._mode_bits import needs_mode_bits
from tests._platform import needs_posix_shell, needs_symlinks
from tests.adapters._inputs import unknown_adapter_error
from tests.config._toml import write_raw

_DEFAULT_CONFIG = _config()

_AGENTS_SKILL_PATH = next(path for path in SKILL_RELATIVE_PATHS if path != CLAUDE_SKILL_PATH)

_CURRENT_SKILL_FILES = SkillFiles(
    copies=dict.fromkeys(SKILL_RELATIVE_PATHS, "current"), blocked_paths=[], config_at_root=True
)


def _inspection(
    *,
    config_path: str = "/project/gymrat.json",
    problems: list[str] | None = None,
    config: BenchlessConfig | None = _DEFAULT_CONFIG,
) -> ConfigInspection:
    return ConfigInspection(config_path=config_path, problems=problems or [], config=config)


def _find(section: CheckSection, name: str) -> Check:
    match = next((check for check in section.checks if check.name == name), None)
    assert match is not None, f"no check named {name!r}"
    return match


# ---------------------------------------------------------------------------
# create_doctor_report — count aggregation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sections", "counts", "has_failures"),
    [
        pytest.param(
            [
                CheckSection(title="Environment", checks=[Check(name="a", status="ok", detail="")]),
                CheckSection(title="Config", checks=[Check(name="b", status="ok", detail="")]),
            ],
            (2, 0, 0),
            False,
            id="all-ok",
        ),
        pytest.param(
            [
                CheckSection(
                    title="Mixed",
                    checks=[
                        Check(name="a", status="ok", detail=""),
                        Check(name="b", status="warn", detail=""),
                        Check(name="c", status="fail", detail=""),
                        Check(name="d", status="fail", detail=""),
                    ],
                )
            ],
            (1, 1, 2),
            True,
            id="mixed-statuses",
        ),
    ],
)
def test_create_doctor_report_when_statuses_vary_does_aggregate_the_status_summary(
    sections: list[CheckSection], counts: tuple[int, int, int], has_failures: bool
):
    report = create_doctor_report(environment_info(), sections)

    assert (report.ok_count, report.warn_count, report.fail_count) == counts
    assert report.has_failures is has_failures


# ---------------------------------------------------------------------------
# build_environment_section
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("git_available", "inside_git_repo", "checks"),
    [
        pytest.param(True, True, [("git", "ok"), ("git repository", "ok")], id="inside-repo"),
        pytest.param(True, False, [("git", "ok"), ("git repository", "warn")], id="outside-repo"),
        pytest.param(False, False, [("git", "fail"), ("git repository", "warn")], id="git-missing"),
    ],
)
def test_build_environment_section_when_git_state_varies_does_set_each_check_status(
    git_available: bool, inside_git_repo: bool, checks: list[tuple[str, str]]
):
    section = build_environment_section(
        GitEnvironment(git_available=git_available, inside_git_repo=inside_git_repo)
    )

    assert [(check.name, check.status) for check in section.checks] == checks


def test_build_environment_section_when_git_error_given_does_add_a_root_check_naming_the_error():
    section = build_environment_section(
        GitEnvironment(git_available=True, inside_git_repo=True, git_error="permission denied")
    )

    root = _find(section, "git repository root")
    assert "permission denied" in root.detail


# ---------------------------------------------------------------------------
# build_config_section
# ---------------------------------------------------------------------------


def test_build_config_section_when_clean_does_produce_single_ok_naming_the_path():
    section = build_config_section(_inspection(config_path="/my/project/gymrat.json", problems=[]))

    assert [(check.name, check.status) for check in section.checks] == [("config", "ok")]
    assert "/my/project/gymrat.json" in section.checks[0].detail


def test_build_config_section_when_problems_present_does_produce_one_fail_per_problem_verbatim():
    problems = [
        'Invalid value for "samples": expected a positive integer, got "abc"',
        'Invalid value for "adapter": expected a string, got 42',
    ]

    section = build_config_section(_inspection(problems=problems, config=None))

    fails = [check for check in section.checks if check.status == "fail"]
    assert [check.detail for check in fails] == problems


# ---------------------------------------------------------------------------
# build_workflow_section
# ---------------------------------------------------------------------------


def test_build_workflow_section_when_problems_present_does_return_single_ok_skip_check():
    section = build_workflow_section(None, skill_files=_CURRENT_SKILL_FILES)

    assert [(check.name, check.status) for check in section.checks] == [("workflow", "ok")]


def test_build_workflow_section_when_runbook_unset_without_a_config_file_does_not_hint_the_default_runbook_key():
    section = build_workflow_section(
        _config(),
        skill_files=_CURRENT_SKILL_FILES,
    )

    assert DEFAULT_RUNBOOK_PATH not in (_find(section, "runbook").hint or "")


def test_build_workflow_section_when_config_unset_does_warn_for_each_missing_piece():
    section = build_workflow_section(
        _config(),
        skill_files=SkillFiles(
            copies=dict.fromkeys(SKILL_RELATIVE_PATHS, "missing"),
            blocked_paths=[],
            config_at_root=True,
        ),
    )

    assert [(check.name, check.status) for check in section.checks] == [
        ("skill file", "warn"),
        ("skill file", "warn"),
        ("checks", "warn"),
        ("stop", "warn"),
        ("runbook", "warn"),
        ("samples", "ok"),
    ]


@pytest.mark.parametrize(
    ("config", "name", "inserted"),
    [
        pytest.param(_config(checks="npm test"), "checks", "npm test", id="checks-set"),
        pytest.param(
            _config(stop=StopConfig(target_value=1.5)),
            "stop",
            "target_value: 1.5",
            id="stop-target-only",
        ),
        pytest.param(
            _config(stop=StopConfig(max_iterations=20)),
            "stop",
            "max_iterations: 20",
            id="stop-max-only",
        ),
        pytest.param(
            _config(stop=StopConfig(target_value=1.5, max_iterations=20)),
            "stop",
            "target_value: 1.5, max_iterations: 20",
            id="stop-both",
        ),
        pytest.param(_config(runbook="./RUNBOOK.md"), "runbook", "./RUNBOOK.md", id="runbook-set"),
    ],
)
def test_build_workflow_section_when_field_configured_does_report_its_check(
    config: BenchlessConfig, name: str, inserted: str
):
    section = build_workflow_section(
        config,
        skill_files=_CURRENT_SKILL_FILES,
    )

    check = _find(section, name)
    assert (check.status, inserted in check.detail) == ("ok", True)


@pytest.mark.parametrize(
    ("samples", "numbers"),
    [
        pytest.param(2, ["2", "2"], id="samples-even-one-variant-count"),
        pytest.param(8, ["8", "2", "4", "8"], id="samples-even-up-to-eight-variants"),
        pytest.param(18, ["18", "2", "3", "6"], id="samples-even-no-further-than-eight-variants"),
    ],
)
def test_build_workflow_section_when_samples_even_does_list_the_variant_counts_it_balances(
    samples: int, numbers: list[str]
):
    section = build_workflow_section(
        _config(samples=samples),
        skill_files=_CURRENT_SKILL_FILES,
    )

    check = _find(section, "samples")
    assert (check.status, re.findall(r"\d+", check.detail)) == ("ok", numbers)


def test_build_workflow_section_when_stop_has_no_keys_does_warn():
    section = build_workflow_section(
        _config(stop=StopConfig()),
        skill_files=_CURRENT_SKILL_FILES,
    )

    assert _find(section, "stop").status == "warn"


def test_build_workflow_section_when_samples_odd_does_fail_naming_the_nearest_balanced_counts():
    section = build_workflow_section(
        _config(samples=11),
        skill_files=_CURRENT_SKILL_FILES,
    )

    samples = _find(section, "samples")
    assert (samples.status, "11" in samples.detail, re.findall(r"\d+", samples.hint or "")) == (
        "fail",
        True,
        ["10", "12"],
    )


# ---------------------------------------------------------------------------
# build_bench_section
# ---------------------------------------------------------------------------

_UNKNOWN_ADAPTER_ERROR = unknown_adapter_error("banana")


def test_build_bench_section_when_bench_unset_does_fail_the_bench_check():
    section = build_bench_section(bench=None, adapter="metric-lines", base_dir=".")

    assert [(check.name, check.status) for check in section.checks] == [
        ("adapter", "ok"),
        ("bench", "fail"),
    ]


def _stub_which(monkeypatch: pytest.MonkeyPatch, on_path: str | None) -> None:
    """Make ``shutil.which`` answer ``on_path`` for every executable."""

    def which(_cmd: str) -> str | None:
        return on_path

    monkeypatch.setattr("shutil.which", create_autospec(shutil.which, side_effect=which))


def _names_and_statuses(section: CheckSection) -> list[tuple[str, str]]:
    return [(check.name, check.status) for check in section.checks]


def test_build_bench_section_when_adapter_unknown_does_fail_only_the_adapter_check():
    section = build_bench_section(bench="node bench.js", adapter="banana", base_dir=".")

    assert _names_and_statuses(section) == [("adapter", "fail")]


@pytest.mark.parametrize(
    ("bench", "on_path", "executable", "status"),
    [
        pytest.param("node bench.js", None, "node", "warn", id="executable-missing"),
        pytest.param("VAR=1 make test", "/usr/bin/x", "make", "ok", id="env-var-prefix"),
        pytest.param(
            "VAR=1 bench-v=2 --fast",
            "/usr/bin/x",
            "bench-v=2",
            "ok",
            id="equals-sign-in-the-name",
        ),
        pytest.param(
            "'my bench' --fast",
            "/usr/bin/x",
            "my bench",
            "ok",
            id="single-quoted-name",
            marks=needs_posix_shell,
        ),
    ],
)
def test_build_bench_section_when_bench_starts_with_an_executable_does_check_it_on_path(
    bench: str,
    on_path: str | None,
    executable: str,
    status: str,
    monkeypatch: pytest.MonkeyPatch,
):
    _stub_which(monkeypatch, on_path)

    section = build_bench_section(bench=bench, adapter="metric-lines", base_dir=".")

    assert _names_and_statuses(section) == [
        ("adapter", "ok"),
        ("bench", "ok"),
        ("executable", status),
    ]
    assert bench in _find(section, "bench").detail
    assert _find(section, "executable").detail.startswith(f"{executable} ")


@pytest.mark.parametrize(
    "bench",
    [
        pytest.param("cd src && make bench", id="shell-operator-cd"),
        pytest.param("~/bin/bench.sh", id="home-shorthand"),
        pytest.param("$HOME/bin/bench.sh --fast", id="variable-expansion"),
        pytest.param("`pwd`/bench.sh", id="command-substitution"),
        pytest.param("make build\nmake bench", id="multi-line"),
        pytest.param("exec ./bench.sh", id="shell-builtin", marks=needs_posix_shell),
    ],
)
def test_build_bench_section_when_bench_needs_the_shell_does_skip_the_executable_check(
    bench: str, monkeypatch: pytest.MonkeyPatch
):
    _stub_which(monkeypatch, "/usr/bin/x")

    section = build_bench_section(bench=bench, adapter="metric-lines", base_dir=".")

    assert _names_and_statuses(section) == [("adapter", "ok"), ("bench", "ok")]


@pytest.fixture
def faked_win32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows' platform name, path separators and executable extensions, on any host."""
    monkeypatch.setattr(sys, "platform", "win32")
    # A POSIX host knows only `/` as a separator; win32 also splits paths on `\`.
    monkeypatch.setattr(os, "altsep", "\\")
    monkeypatch.setattr(os, "pathsep", ";")
    monkeypatch.setenv("PATHEXT", ".COM;.EXE")


def test_build_bench_section_when_bench_path_holds_a_nul_does_report_it_not_found(tmp_path: Path):
    section = build_bench_section(
        bench="./bench\0.sh", adapter="metric-lines", base_dir=str(tmp_path)
    )

    assert _find(section, "executable").status == "warn"


@pytest.mark.parametrize(
    ("bench", "executable"),
    [
        pytest.param(r"C:\tools\bench.exe --fast", r"C:\tools\bench.exe", id="windows-path"),
        pytest.param(
            r'"C:\Program Files\bench.exe" --fast',
            r"C:\Program Files\bench.exe",
            id="quoted-windows-path",
        ),
    ],
)
@pytest.mark.usefixtures("faked_win32")
def test_build_bench_section_when_win32_bench_starts_with_a_windows_path_does_check_that_path(
    bench: str, executable: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _stub_which(monkeypatch, None)

    section = build_bench_section(bench=bench, adapter="metric-lines", base_dir=str(tmp_path))

    check = _find(section, "executable")
    assert check.status == "warn"
    assert check.detail.startswith(f"{executable} ")


@pytest.mark.parametrize(
    ("named", "file_name", "status"),
    [
        pytest.param("bench", "bench.EXE", "ok", id="listed-extension-left-out"),
        pytest.param("bench", "bench", "warn", id="file-without-extension"),
        pytest.param("bench.EXE", "bench.EXE", "ok", id="extension-given"),
    ],
)
@pytest.mark.usefixtures("faked_win32")
def test_build_bench_section_when_win32_bench_is_a_path_does_find_only_a_file_with_an_extension(
    named: str, file_name: str, status: str, tmp_path: Path
):
    # On a POSIX host the backslashes are part of the file's name, not separators.
    script = tmp_path / rf".\tools\{file_name}"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.touch(mode=0o755)

    section = build_bench_section(
        bench=rf".\tools\{named} --fast", adapter="metric-lines", base_dir=str(tmp_path)
    )

    assert _find(section, "executable").status == status


@pytest.mark.parametrize(
    "bench",
    [
        pytest.param(r"%TOOLS%\bench.exe --fast", id="variable-expansion"),
        pytest.param("call bench.bat", id="shell-builtin"),
    ],
)
@pytest.mark.usefixtures("faked_win32")
def test_build_bench_section_when_win32_bench_needs_cmd_does_skip_the_executable_check(
    bench: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _stub_which(monkeypatch, None)

    section = build_bench_section(bench=bench, adapter="metric-lines", base_dir=str(tmp_path))

    assert _names_and_statuses(section) == [("adapter", "ok"), ("bench", "ok")]


# ---------------------------------------------------------------------------
# detect_git_environment — three distinct non-raising outcomes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unusable_git", [pytest.param(False, id="git-missing")], indirect=True)
@pytest.mark.usefixtures("unusable_git")
def test_detect_git_environment_when_git_missing_does_report_unavailable(tmp_path: Path):
    result = detect_git_environment(str(tmp_path))

    assert result == GitEnvironment(git_available=False, inside_git_repo=False)


def test_detect_git_environment_when_outside_repo_does_report_not_in_repo(tmp_path: Path):
    result = detect_git_environment(str(tmp_path))

    assert result == GitEnvironment(git_available=True, inside_git_repo=False)


def test_detect_git_environment_when_root_unresolvable_does_report_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    refusal = refuse_git_lookups(monkeypatch)

    result = detect_git_environment(str(tmp_path))

    assert (result.git_available, result.inside_git_repo, result.repo_root_dir) == (
        True,
        True,
        None,
    )
    assert result.git_error == str(repository_lookup_error(str(tmp_path), refusal))


# ---------------------------------------------------------------------------
# build_doctor_report
# ---------------------------------------------------------------------------


def _check(report: DoctorReport, title: str, name: str) -> Check:
    section = next((section for section in report.sections if section.title == title), None)
    assert section is not None, f"no section named {title!r}"
    return _find(section, name)


def test_build_doctor_report_when_config_file_invalid_does_skip_the_bench_check(tmp_path: Path):
    write_raw(tmp_path, "samples = 0\n")

    report = build_doctor_report(CliFlags(), str(tmp_path))

    bench = next(section for section in report.sections if section.title == "Bench")
    assert [(check.name, check.status) for check in bench.checks] == [("bench", "ok")]


def test_build_doctor_report_when_adapter_flag_given_does_check_it_in_the_bench_section(
    tmp_path: Path,
):
    report = build_doctor_report(CliFlags(adapter="banana"), str(tmp_path))

    assert _check(report, "Bench", "adapter") == Check(
        name="adapter",
        status="fail",
        detail=str(_UNKNOWN_ADAPTER_ERROR),
        hint=_UNKNOWN_ADAPTER_ERROR.hint,
    )


def _plant(base: Path, relative: str, text: str = "banana") -> None:
    """Write ``text`` to the file ``relative`` under ``base``, creating its directories.

    Args:
        base: The project root.
        relative: The file's path under ``base``.
        text: The file's content; by default, one that differs from the packaged skill.
    """
    path = base / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _skill_checks(report: DoctorReport) -> dict[str, Check]:
    """Every "skill file" check of ``report``, keyed by the copy its detail names."""
    checks = [
        check
        for section in report.sections
        for check in section.checks
        if check.name == "skill file"
    ]
    return {
        path: check for path in SKILL_RELATIVE_PATHS for check in checks if path in check.detail
    }


def _skill_statuses(report: DoctorReport) -> dict[str, str]:
    return {path: check.status for path, check in _skill_checks(report).items()}


@pytest.mark.parametrize("differing", SKILL_RELATIVE_PATHS)
def test_build_doctor_report_when_one_skill_copy_differs_does_fail_that_copy_alone(
    tmp_path: Path, differing: str
):
    for path in SKILL_RELATIVE_PATHS:
        _plant(tmp_path, path, read_bundled_skill())
    _plant(tmp_path, differing)

    report = build_doctor_report(CliFlags(bench="cd ."), str(tmp_path))

    assert _skill_statuses(report) == dict.fromkeys(SKILL_RELATIVE_PATHS, "ok") | {
        differing: "fail"
    }
    assert report.fail_count == 1


@pytest.mark.parametrize(
    ("config_names", "flags", "bench_needed"),
    [
        pytest.param([], CliFlags(), True, id="no-config"),
        pytest.param(["gymrat.toml"], CliFlags(), False, id="config-at-the-root"),
        pytest.param(["custom.toml"], CliFlags(config="custom.toml"), True, id="only-another-file"),
        pytest.param(
            ["gymrat.toml", "custom.toml"],
            CliFlags(config="custom.toml"),
            False,
            id="another-file-beside-the-one-at-the-root",
        ),
    ],
)
def test_build_doctor_report_when_skill_copy_differs_does_hint_a_command_init_accepts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_names: list[str],
    flags: CliFlags,
    *,
    bench_needed: bool,
):
    monkeypatch.chdir(tmp_path)
    for name in config_names:
        write_raw(tmp_path, "samples = 6\n", name=name)
    _plant(tmp_path, CLAUDE_SKILL_PATH)

    report = build_doctor_report(flags, str(tmp_path))

    hint = _skill_checks(report)[CLAUDE_SKILL_PATH].hint or ""
    assert "gymrat init --no-runbook" in hint
    assert ("--no-runbook --bench" in hint) is bench_needed


@pytest.mark.parametrize(
    ("missing", "installed", "claude_code_affected"),
    [
        pytest.param(CLAUDE_SKILL_PATH, _AGENTS_SKILL_PATH, True, id="claude-copy"),
        pytest.param(_AGENTS_SKILL_PATH, CLAUDE_SKILL_PATH, False, id="agents-copy"),
    ],
)
def test_build_doctor_report_when_only_one_skill_copy_is_missing_does_warn_with_the_refresh_command(
    tmp_path: Path, missing: str, installed: str, *, claude_code_affected: bool
):
    _plant(tmp_path, installed, read_bundled_skill())

    report = build_doctor_report(CliFlags(), str(tmp_path))

    check = _skill_checks(report)[missing]
    assert check.status == "warn"
    assert ("Claude Code" in check.detail) is claude_code_affected
    assert "gymrat init --no-runbook" in (check.hint or "")


def test_build_doctor_report_when_no_skill_copy_is_installed_does_hint_a_plain_init(tmp_path: Path):
    report = build_doctor_report(CliFlags(), str(tmp_path))

    hints = [check.hint or "" for check in _skill_checks(report).values()]
    assert [("gymrat init" in hint, "--no-runbook" in hint) for hint in hints] == [
        (True, False)
    ] * 2


def _link_claude_copy(base: Path, text: str = "banana") -> None:
    """Install the ``.claude`` copy as a link to a file holding ``text``."""
    _plant(base, "target.md", text)
    (base / CLAUDE_SKILL_PATH).parent.mkdir(parents=True)
    (base / CLAUDE_SKILL_PATH).symlink_to(base / "target.md")


def _link_beside_a_directory(base: Path) -> None:
    """Link the ``.claude`` copy to a differing file and put a directory at the other's path."""
    _link_claude_copy(base)
    (base / _AGENTS_SKILL_PATH).mkdir(parents=True)


def _directory_beside_a_differing_copy(base: Path) -> None:
    """Put a directory at the ``.claude`` copy's path, beside another copy that differs."""
    _plant(base, _AGENTS_SKILL_PATH)
    (base / CLAUDE_SKILL_PATH).mkdir(parents=True)


def _file_in_place_of_a_folder(base: Path) -> None:
    """Put a file where the ``.claude`` folder belongs, with no copy installed."""
    _plant(base, ".claude")


@pytest.mark.parametrize(
    ("plant", "statuses", "entries"),
    [
        pytest.param(
            _link_beside_a_directory,
            {_AGENTS_SKILL_PATH: "warn", CLAUDE_SKILL_PATH: "fail"},
            [_AGENTS_SKILL_PATH, CLAUDE_SKILL_PATH],
            id="symlink-and-directory",
            marks=needs_symlinks,
        ),
        pytest.param(
            _directory_beside_a_differing_copy,
            {_AGENTS_SKILL_PATH: "fail", CLAUDE_SKILL_PATH: "warn"},
            [CLAUDE_SKILL_PATH],
            id="directory-beside-a-differing-copy",
        ),
        pytest.param(
            _file_in_place_of_a_folder,
            {_AGENTS_SKILL_PATH: "warn", CLAUDE_SKILL_PATH: "warn"},
            [".claude"],
            id="file-in-place-of-a-folder",
        ),
    ],
)
def test_build_doctor_report_when_init_would_refuse_a_skill_path_does_hint_removing_the_entry_first(
    tmp_path: Path,
    plant: Callable[[Path], None],
    statuses: dict[str, str],
    entries: list[str],
):
    plant(tmp_path)

    report = build_doctor_report(CliFlags(), str(tmp_path))

    assert _skill_statuses(report) == statuses
    before_the_command = [
        (check.hint or "").partition("gymrat init")[0] for check in _skill_checks(report).values()
    ]
    assert [[entry in text for entry in entries] for text in before_the_command] == [
        [True] * len(entries)
    ] * 2


@needs_symlinks
def test_build_doctor_report_when_skill_copy_links_to_the_packaged_text_does_report_it_ok(
    tmp_path: Path,
):
    _link_claude_copy(tmp_path, read_bundled_skill())

    report = build_doctor_report(CliFlags(), str(tmp_path))

    assert _skill_statuses(report)[CLAUDE_SKILL_PATH] == "ok"


def test_build_doctor_report_when_one_skill_path_cannot_be_checked_does_still_name_the_entry_blocking_the_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _plant(tmp_path, ".claude")
    # Python 3.12 raises here under a directory without search permission; 3.14 returns False.
    unsearchable = tmp_path / _AGENTS_SKILL_PATH
    real_is_symlink = Path.is_symlink

    def is_symlink(path: Path) -> bool:
        if path == unsearchable:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_is_symlink(path)

    monkeypatch.setattr(
        Path, "is_symlink", create_autospec(real_is_symlink, side_effect=is_symlink)
    )

    report = build_doctor_report(CliFlags(), str(tmp_path))

    hint = _skill_checks(report)[CLAUDE_SKILL_PATH].hint or ""
    assert ".claude" in hint.partition("gymrat init")[0]


def test_build_doctor_report_when_packaged_skill_unreadable_does_warn_for_each_installed_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _plant(tmp_path, CLAUDE_SKILL_PATH)
    error = GymratError("the packaged skill is gone", hint="reinstall it")
    monkeypatch.setattr(
        "gymrat.doctor.read_bundled_skill", create_autospec(read_bundled_skill, side_effect=error)
    )

    report = build_doctor_report(CliFlags(), str(tmp_path))

    checks = _skill_checks(report)
    installed = checks[CLAUDE_SKILL_PATH]
    assert (installed.status, installed.hint) == ("warn", error.hint)
    assert str(error) in installed.detail
    assert str(error) not in checks[_AGENTS_SKILL_PATH].detail


@pytest.fixture(
    params=[
        pytest.param(CLAUDE_SKILL_PATH, id="copy"),
        pytest.param(str(Path(CLAUDE_SKILL_PATH).parent), id="folder-of-the-copy"),
    ]
)
def unreadable_skill_copy(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[None]:
    """An installed copy no one may read, its own or its folder's mode bits restored at teardown."""
    _plant(tmp_path, CLAUDE_SKILL_PATH)
    locked = tmp_path / request.param
    mode = stat.S_IMODE(locked.stat().st_mode)
    locked.chmod(0o000)
    yield
    locked.chmod(mode)


@needs_mode_bits
@pytest.mark.usefixtures("unreadable_skill_copy")
def test_build_doctor_report_when_skill_copy_unreadable_does_warn_naming_the_reason(
    tmp_path: Path,
):
    report = build_doctor_report(CliFlags(), str(tmp_path))

    check = _skill_checks(report)[CLAUDE_SKILL_PATH]
    assert check.status == "warn"
    assert os.strerror(errno.EACCES) in check.detail


def test_build_doctor_report_when_runbook_unset_does_hint_adding_the_key_to_the_config_file(
    tmp_path: Path,
):
    write_raw(tmp_path, "samples = 5\n")

    report = build_doctor_report(CliFlags(), str(tmp_path))

    assert DEFAULT_RUNBOOK_PATH in (_check(report, "Workflow", "runbook").hint or "")


def test_build_doctor_report_when_runbook_unset_in_another_config_file_does_hint_that_file_not_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_raw(tmp_path, "samples = 5\n", name="custom.toml")
    monkeypatch.chdir(tmp_path)

    report = build_doctor_report(CliFlags(config="custom.toml"), str(tmp_path))

    hint = _check(report, "Workflow", "runbook").hint or ""
    assert "custom.toml" in hint
    assert "gymrat init" not in hint


@needs_symlinks
@pytest.mark.parametrize(
    ("link_is_in_the_repository", "init_suggested"),
    [
        pytest.param(True, True, id="link-at-the-root"),
        pytest.param(False, False, id="link-elsewhere-to-the-root"),
    ],
)
def test_build_doctor_report_when_config_is_a_symlink_does_hint_init_only_for_a_link_at_the_root(
    repo: str, tmp_path: Path, *, link_is_in_the_repository: bool, init_suggested: bool
):
    root = Path(repo)
    link_dir, target_dir = (root, tmp_path) if link_is_in_the_repository else (tmp_path, root)
    target = write_raw(target_dir, "samples = 6\n")
    link = link_dir / "gymrat.toml"
    link.symlink_to(target)

    report = build_doctor_report(CliFlags(config=str(link)), repo)

    hint = _check(report, "Workflow", "runbook").hint or ""
    assert ("gymrat init" in hint) is init_suggested


@needs_symlinks
def test_build_doctor_report_when_config_is_a_symlink_loop_does_fail_the_config_check(repo: str):
    loop = Path(repo) / "gymrat.toml"
    loop.symlink_to(loop)

    report = build_doctor_report(CliFlags(config=str(loop)), repo)

    check = _check(report, "Configuration", "config")
    assert check.status == "fail"
    assert str(loop) in check.detail


# ---------------------------------------------------------------------------
# bench executable — path-shaped token, run from a subdirectory
# ---------------------------------------------------------------------------

_posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="the executable bit is a POSIX file mode"
)


@pytest.fixture
def repo_subdirectory(repo: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A subdirectory of a scratch repository, made the process working directory."""
    subdirectory = Path(repo) / "packages" / "app"
    subdirectory.mkdir(parents=True)
    monkeypatch.chdir(subdirectory)
    return subdirectory


@pytest.mark.parametrize(
    ("bench", "script", "mode", "status", "path"),
    [
        pytest.param(
            '"my scripts/bench.sh" --fast',
            "my scripts/bench.sh",
            0o755,
            "ok",
            "my scripts/bench.sh",
            id="quoted-path-with-spaces",
        ),
        pytest.param(
            "./scripts/bench.sh",
            "scripts/bench.sh",
            None,
            "warn",
            "./scripts/bench.sh",
            id="a-directory",
        ),
        pytest.param(
            "./scripts/bench.sh",
            "scripts/bench.sh",
            0o644,
            "warn",
            "./scripts/bench.sh",
            id="not-executable",
            marks=_posix_only,
        ),
    ],
)
def test_build_doctor_report_when_bench_is_a_path_does_resolve_it_against_the_repository_root(
    repo_subdirectory: Path,
    *,
    bench: str,
    script: str,
    mode: int | None,
    status: str,
    path: str,
):
    root = repo_subdirectory.parent.parent
    write_raw(root, f"bench = '{bench}'\n")
    script_path = root / script
    if mode is None:
        script_path.mkdir(parents=True)
    else:
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text("#!/bin/sh\n", encoding="utf-8")
        script_path.chmod(mode)

    report = build_doctor_report(CliFlags(), str(repo_subdirectory))

    check = _check(report, "Bench", "executable")
    assert check.status == status
    assert path in check.detail


@pytest.fixture
def unsearchable_bench(tmp_path: Path) -> Iterator[str]:
    """An executable bench in a directory stripped of its search bit, restored at teardown."""
    directory = tmp_path / "locked"
    directory.mkdir()
    script = directory / "bench.sh"
    script.touch(mode=0o755)
    directory.chmod(0o000)
    yield str(script)
    directory.chmod(0o755)


@needs_mode_bits
def test_build_doctor_report_when_bench_directory_unsearchable_does_warn_naming_the_error(
    tmp_path: Path, unsearchable_bench: str
):
    report = build_doctor_report(CliFlags(bench=unsearchable_bench), str(tmp_path))

    check = _check(report, "Bench", "executable")
    assert check.status == "warn"
    assert os.strerror(errno.EACCES) in check.detail


# ---------------------------------------------------------------------------
# text rendering — one golden per named scenario
# ---------------------------------------------------------------------------


def _mixed_status_report() -> DoctorReport:
    """A report with a passing, a warning and a failing check, each kind with a hint where it applies."""
    return doctor_report(
        [
            CheckSection(
                title="Environment",
                checks=[
                    Check("git", "ok", "git 2.45.0"),
                    Check("skill", "warn", "skill not installed", hint="run gymrat init"),
                ],
            ),
            CheckSection(
                title="Bench",
                checks=[Check("bench", "fail", "bench not set", hint="set bench in gymrat.toml")],
            ),
        ]
    )


def _multiline_detail_report() -> DoctorReport:
    """A report with one check whose detail spans three lines."""
    return doctor_report(
        [
            CheckSection(
                title="Bench",
                checks=[Check("bench", "ok", "line one\nline two\nline three")],
            )
        ]
    )


def _workflow_skipped_report() -> DoctorReport:
    """A report whose workflow checks were skipped behind config errors."""
    return doctor_report(
        [
            CheckSection(
                title="Workflow",
                checks=[Check("workflow", "ok", "Skipped — fix config errors first")],
            )
        ]
    )


def _plural_counts_report() -> DoctorReport:
    """A report with one passing, two warning and three failing checks."""
    return doctor_report(
        [
            CheckSection(
                title="All",
                checks=[
                    Check("a", "ok", ""),
                    Check("b", "warn", ""),
                    Check("c", "warn", ""),
                    Check("d", "fail", ""),
                    Check("e", "fail", ""),
                    Check("f", "fail", ""),
                ],
            )
        ]
    )


@pytest.mark.parametrize(
    "make_report",
    [
        pytest.param(_mixed_status_report, id="ok-warn-fail"),
        pytest.param(_multiline_detail_report, id="multiline-detail"),
        pytest.param(_workflow_skipped_report, id="workflow-skipped"),
        pytest.param(_plural_counts_report, id="plural-counts"),
    ],
)
def test_render_doctor_report_when_scenario_rendered_does_match_its_golden(
    make_report: Callable[[], DoctorReport], snapshot: SnapshotAssertion
):
    report = make_report()

    output = render_doctor_report(report, color=False)

    assert output.split("\n") == snapshot


@pytest.mark.parametrize("color", [pytest.param(True, id="color"), pytest.param(False, id="plain")])
@pytest.mark.parametrize(
    "detail",
    [
        pytest.param(r"grep \[0-9] times.txt", id="before-bracket"),
        pytest.param("C:\\tools\\", id="trailing"),
    ],
)
def test_render_doctor_report_when_detail_holds_backslashes_does_print_them_as_given(
    detail: str, color: bool
):
    reference = render_doctor_report(
        single_check_report(Check("bench", "ok", "banana")), color=color
    )

    output = render_doctor_report(single_check_report(Check("bench", "ok", detail)), color=color)

    assert strip_ansi(output) == strip_ansi(reference).replace("banana", detail)
