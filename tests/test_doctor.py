"""Tests for ``gymrat doctor``'s report model, section builders, assembly and renderers.

The report model (``create_doctor_report`` count aggregation) and the pure
environment, config, and workflow section builders run with no mocks — every
input is a plain dataclass, so a builder's status/detail/hint output is
asserted directly. The bench section uses the real adapter registry; the
check of the bench's executable is tested in ``test_bench_executable.py``.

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
from collections.abc import Callable
from pathlib import Path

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
    DEFAULT_RUNBOOK_PATH,
    SKILL_RELATIVE_PATHS,
)
from gymrat.session.paths import repository_lookup_error
from tests._ansi import strip_ansi
from tests._config import benchless_config as _config
from tests._doctor_fixtures import doctor_report, environment_info, single_check_report
from tests._doctor_fixtures import find_check as _find
from tests._doctor_fixtures import names_and_statuses as _names_and_statuses
from tests._doctor_fixtures import report_check as _check
from tests._git import refuse_git_lookups
from tests._mode_bits import needs_mode_bits
from tests._platform import needs_symlinks
from tests._skill_files import AGENTS_SKILL, CLAUDE_SKILL, install_package_root, plant_file
from tests.adapters._inputs import unknown_adapter_error
from tests.config._toml import write_raw

_DEFAULT_CONFIG = _config()

_CURRENT_SKILL_FILES = SkillFiles(
    copies=dict.fromkeys(SKILL_RELATIVE_PATHS, "current"), blocked_paths=[], config_at_root=True
)

_OUTDATED_SKILL = "banana"

_NO_COPY_STATUSES = dict.fromkeys(SKILL_RELATIVE_PATHS, "warn")


def _inspection(
    *,
    config_path: str = "/project/gymrat.json",
    problems: list[str] | None = None,
    config: BenchlessConfig | None = _DEFAULT_CONFIG,
) -> ConfigInspection:
    return ConfigInspection(config_path=config_path, problems=problems or [], config=config)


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


def test_build_bench_section_when_adapter_unknown_does_fail_only_the_adapter_check():
    section = build_bench_section(bench="node bench.js", adapter="banana", base_dir=".")

    assert _names_and_statuses(section) == [("adapter", "fail")]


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


def _plant(base: Path, relative: str, text: str = _OUTDATED_SKILL) -> None:
    """Write ``text`` to the file ``relative`` under ``base``, creating its directories."""
    plant_file(base / relative, text.encode())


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


def test_build_doctor_report_when_one_skill_copy_differs_does_fail_that_copy_alone(tmp_path: Path):
    _plant(tmp_path, CLAUDE_SKILL, read_bundled_skill())
    _plant(tmp_path, AGENTS_SKILL)

    report = build_doctor_report(CliFlags(), str(tmp_path))

    assert _skill_statuses(report) == {AGENTS_SKILL: "fail", CLAUDE_SKILL: "ok"}


@pytest.mark.parametrize(
    ("config_names", "flags", "bench_needed"),
    [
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
    _plant(tmp_path, CLAUDE_SKILL)

    report = build_doctor_report(flags, str(tmp_path))

    hint = _skill_checks(report)[CLAUDE_SKILL].hint or ""
    assert "gymrat init --no-runbook" in hint
    assert ("--no-runbook --bench" in hint) is bench_needed


@pytest.mark.parametrize(
    ("missing", "installed", "claude_code_affected"),
    [
        pytest.param(CLAUDE_SKILL, AGENTS_SKILL, True, id="claude-copy"),
        pytest.param(AGENTS_SKILL, CLAUDE_SKILL, False, id="agents-copy"),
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


@pytest.mark.parametrize(
    ("config_at_root", "bench_needed"),
    [
        pytest.param(True, False, id="config-at-the-root"),
        pytest.param(False, True, id="no-config"),
    ],
)
def test_build_doctor_report_when_no_skill_copy_is_installed_does_hint_an_init_with_the_runbook(
    tmp_path: Path, *, config_at_root: bool, bench_needed: bool
):
    if config_at_root:
        write_raw(tmp_path, "samples = 6\n")

    report = build_doctor_report(CliFlags(), str(tmp_path))

    hints = [check.hint or "" for check in _skill_checks(report).values()]
    assert [
        ("gymrat init" in hint, "--no-runbook" in hint, "--bench" in hint) for hint in hints
    ] == [(True, False, bench_needed)] * 2


def _link_claude_copy(base: Path) -> None:
    """Install the ``.claude`` copy as a link to a file that differs from the packaged skill."""
    _plant(base, "target.md")
    (base / CLAUDE_SKILL).parent.mkdir(parents=True)
    (base / CLAUDE_SKILL).symlink_to(base / "target.md")


def _link_beside_a_directory(base: Path) -> None:
    """Link the ``.claude`` copy to a differing file and put a directory at the other's path."""
    _link_claude_copy(base)
    (base / AGENTS_SKILL).mkdir(parents=True)


def _directory_beside_a_differing_copy(base: Path) -> None:
    """Put a directory at the ``.claude`` copy's path, beside another copy that differs."""
    _plant(base, AGENTS_SKILL)
    (base / CLAUDE_SKILL).mkdir(parents=True)


def _file_in_place_of_a_folder(base: Path) -> None:
    """Put a file where the ``.claude`` folder belongs, with no copy installed."""
    _plant(base, ".claude")


def _config_symlink_loop(base: Path) -> None:
    """Link the root ``gymrat.toml`` to itself."""
    (base / "gymrat.toml").symlink_to(base / "gymrat.toml")


def _dangling_config_link(base: Path) -> None:
    """Link the root ``gymrat.toml`` to a file that does not exist."""
    (base / "gymrat.toml").symlink_to(base / "missing.toml")


def _config_directory(base: Path) -> None:
    """Put a directory at the root ``gymrat.toml``."""
    (base / "gymrat.toml").mkdir()


def _runbook_directory(base: Path) -> None:
    """Put a directory at the runbook's path."""
    (base / DEFAULT_RUNBOOK_PATH).mkdir()


@pytest.mark.parametrize(
    ("plant", "statuses", "entries"),
    [
        pytest.param(
            _link_beside_a_directory,
            {AGENTS_SKILL: "warn", CLAUDE_SKILL: "fail"},
            [AGENTS_SKILL, CLAUDE_SKILL],
            id="symlink-and-directory",
            marks=needs_symlinks,
        ),
        pytest.param(
            _directory_beside_a_differing_copy,
            {AGENTS_SKILL: "fail", CLAUDE_SKILL: "warn"},
            [CLAUDE_SKILL],
            id="directory-beside-a-differing-copy",
        ),
        pytest.param(
            _file_in_place_of_a_folder,
            _NO_COPY_STATUSES,
            [".claude"],
            id="file-in-place-of-a-folder",
        ),
        pytest.param(
            _runbook_directory,
            _NO_COPY_STATUSES,
            [DEFAULT_RUNBOOK_PATH],
            id="directory-as-the-runbook",
        ),
    ],
)
def test_build_doctor_report_when_init_would_refuse_a_path_does_hint_removing_the_entry_first(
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


@pytest.mark.parametrize(
    "plant",
    [
        pytest.param(_config_symlink_loop, id="symlink-loop", marks=needs_symlinks),
        pytest.param(_dangling_config_link, id="dangling-link", marks=needs_symlinks),
        pytest.param(_config_directory, id="directory"),
    ],
)
def test_build_doctor_report_when_init_would_refuse_the_root_config_does_hint_removing_it_first(
    tmp_path: Path, plant: Callable[[Path], None]
):
    plant(tmp_path)
    # Doctor reads another file: a root config it cannot read skips the workflow checks.
    custom = write_raw(tmp_path, "samples = 6\n", name="custom.toml")

    report = build_doctor_report(CliFlags(config=str(custom)), str(tmp_path))

    hint = _skill_checks(report)[CLAUDE_SKILL].hint or ""
    assert "gymrat.toml" in hint.partition("gymrat init")[0]


@needs_mode_bits
def test_build_doctor_report_when_root_config_links_into_an_unsearchable_directory_does_hint_removing_it(
    tmp_path: Path, restrict_mode: Callable[[Path, int], None]
):
    custom = write_raw(tmp_path, "samples = 6\n", name="custom.toml")
    locked = tmp_path / "locked"
    locked.mkdir()
    (tmp_path / "gymrat.toml").symlink_to(locked / "gymrat.toml")
    restrict_mode(locked, 0o000)

    report = build_doctor_report(CliFlags(config=str(custom)), str(tmp_path))

    hint = _skill_checks(report)[CLAUDE_SKILL].hint or ""
    assert "gymrat.toml" in hint.partition("gymrat init")[0]


def test_build_doctor_report_when_the_runbook_path_is_blocked_does_leave_it_out_of_a_refresh_hint(
    tmp_path: Path,
):
    _plant(tmp_path, CLAUDE_SKILL)
    _runbook_directory(tmp_path)

    report = build_doctor_report(CliFlags(), str(tmp_path))

    hint = _skill_checks(report)[CLAUDE_SKILL].hint or ""
    assert "gymrat init --no-runbook" in hint
    assert DEFAULT_RUNBOOK_PATH not in hint


def test_build_doctor_report_when_packaged_skill_unreadable_does_warn_only_for_the_installed_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _plant(tmp_path, CLAUDE_SKILL)
    install_package_root(monkeypatch, tmp_path / "package")
    with pytest.raises(GymratError) as unreadable:
        read_bundled_skill()

    report = build_doctor_report(CliFlags(), str(tmp_path))

    checks = _skill_checks(report)
    installed = checks[CLAUDE_SKILL]
    error = unreadable.value
    assert (installed.status, installed.hint) == ("warn", error.hint)
    assert str(error) in installed.detail
    assert str(error) not in checks[AGENTS_SKILL].detail


@pytest.fixture(
    params=[
        pytest.param(CLAUDE_SKILL, id="copy"),
        pytest.param(str(Path(CLAUDE_SKILL).parent), id="folder-of-the-copy"),
    ]
)
def unreadable_skill_copy(
    tmp_path: Path, request: pytest.FixtureRequest, restrict_mode: Callable[[Path, int], None]
) -> None:
    """An installed copy no one may read, its own or its folder's mode bits cleared."""
    _plant(tmp_path, CLAUDE_SKILL)
    restrict_mode(tmp_path / request.param, 0o000)


@needs_mode_bits
@pytest.mark.usefixtures("unreadable_skill_copy")
def test_build_doctor_report_when_skill_copy_unreadable_does_warn_naming_the_reason(
    tmp_path: Path,
):
    report = build_doctor_report(CliFlags(), str(tmp_path))

    check = _skill_checks(report)[CLAUDE_SKILL]
    assert check.status == "warn"
    assert os.strerror(errno.EACCES) in check.detail


def test_build_doctor_report_when_runbook_unset_does_hint_adding_the_key_to_the_config_file(
    tmp_path: Path,
):
    write_raw(tmp_path, "samples = 5\n")

    report = build_doctor_report(CliFlags(), str(tmp_path))

    assert DEFAULT_RUNBOOK_PATH in (_check(report, "Workflow", "runbook").hint or "")


@pytest.mark.parametrize(
    ("config_at_root", "bench_needed"),
    [
        pytest.param(True, False, id="config-at-the-root"),
        pytest.param(False, True, id="no-config"),
    ],
)
def test_build_doctor_report_when_runbook_unset_does_hint_an_init_that_runs(
    tmp_path: Path, *, config_at_root: bool, bench_needed: bool
):
    if config_at_root:
        write_raw(tmp_path, "samples = 6\n")
    _file_in_place_of_a_folder(tmp_path)

    report = build_doctor_report(CliFlags(), str(tmp_path))

    hint = _check(report, "Workflow", "runbook").hint or ""
    assert ".claude" in hint.partition("gymrat init")[0]
    assert ("gymrat init --bench" in hint) is bench_needed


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
