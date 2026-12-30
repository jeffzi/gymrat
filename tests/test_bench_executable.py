"""Tests for how a bench's executable is found, and how doctor reports it.

The ``probe_bench_executable`` tests use real files and a real search, with a
process working directory that is never the bench's, so a lookup made from the
wrong one of the two gives a different answer. The doctor tests cover which
benches get an executable check and what it says, patching ``shutil.which``
where a case needs to control what is on ``PATH``.
"""

import errno
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from gymrat.bench_executable import probe_bench_executable
from gymrat.config import CliFlags
from gymrat.doctor import build_bench_section, build_doctor_report
from tests._doctor_fixtures import find_check as _find
from tests._doctor_fixtures import names_and_statuses as _names_and_statuses
from tests._doctor_fixtures import report_check as _check
from tests._mode_bits import needs_mode_bits
from tests._platform import needs_posix_shell
from tests.config._toml import write_raw

# ---------------------------------------------------------------------------
# probe_bench_executable — a bare name searched for
# ---------------------------------------------------------------------------


@pytest.fixture
def base_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The bench's directory, beside the ``elsewhere`` the process works in."""
    directory = tmp_path / "project"
    directory.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return directory


def _plant_executable(path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    path.touch(mode=0o755)


@needs_posix_shell
@pytest.mark.parametrize(
    ("search_path", "bench", "can_run"),
    [
        pytest.param(":/nowhere", "bench --fast", True, id="empty-entry-is-the-bench-directory"),
        pytest.param("", "bench --fast", False, id="empty-path-has-no-entries"),
        pytest.param(None, "sh bench.sh", True, id="unset-path-is-the-system-default"),
    ],
)
def test_probe_bench_executable_when_posix_path_varies_does_search_as_the_shell_does(
    base_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    search_path: str | None,
    bench: str,
    *,
    can_run: bool,
):
    _plant_executable(base_dir / "bench")
    if search_path is None:
        monkeypatch.delenv("PATH")
    else:
        monkeypatch.setenv("PATH", search_path)

    probe = probe_bench_executable(bench, str(base_dir))

    assert probe is not None
    assert probe.can_run is can_run


@pytest.mark.parametrize(
    ("planted", "names_path"),
    [
        pytest.param(["bench.EXE", "tools/bench.EXE"], False, id="bench-directory-first"),
        pytest.param(["tools/bench.EXE"], True, id="relative-entry"),
    ],
)
@pytest.mark.usefixtures("faked_win32")
def test_probe_bench_executable_when_win32_file_exists_does_say_where_cmd_finds_it(
    base_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    planted: list[str],
    *,
    names_path: bool,
):
    for relative in planted:
        _plant_executable(base_dir / relative)
    monkeypatch.setenv("PATH", "tools")

    probe = probe_bench_executable("bench --fast", str(base_dir))

    assert probe is not None
    assert (probe.can_run, "PATH" in probe.detail) == (True, names_path)


@pytest.mark.usefixtures("faked_win32")
def test_probe_bench_executable_when_win32_excludes_the_current_directory_does_not_search_it(
    base_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    _plant_executable(base_dir / "bench.EXE")
    _plant_executable(Path.cwd() / "bench.EXE")
    monkeypatch.setenv("NoDefaultCurrentDirectoryInExePath", "1")
    monkeypatch.setenv("PATH", ";")

    probe = probe_bench_executable("bench --fast", str(base_dir))

    assert probe is not None
    assert probe.can_run is False


# ---------------------------------------------------------------------------
# build_bench_section — the executable check
# ---------------------------------------------------------------------------


def _stub_which(monkeypatch: pytest.MonkeyPatch, on_path: str | None) -> None:
    """Make ``shutil.which`` answer ``on_path`` for every executable."""

    def which(_cmd: str) -> str | None:
        return on_path

    monkeypatch.setattr("shutil.which", create_autospec(shutil.which, side_effect=which))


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
# build_doctor_report — a bench named by a path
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
