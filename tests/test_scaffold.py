"""Tests for the ``init`` scaffold that writes the config, runbook, and skill.

Each case uses ``tmp_path`` as the base directory and drives ``scaffold`` with a
``ScaffoldRequest``. The suite pins the config's keys and values, string
escaping in the hand-written TOML (``json.dumps``), the bench validation, the
runbook/skill status reporting, and the re-run behavior over an existing
``gymrat.toml`` (left byte-identical, remaining artifacts still filled in).
"""

import os
import tomllib
from collections.abc import Callable
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from gymrat.bundled_skill import read_bundled_skill
from gymrat.errors import GymratError
from gymrat.scaffold import (
    DEFAULT_RUNBOOK_PATH,
    SKILL_RELATIVE_PATH,
    ScaffoldRequest,
    scaffold,
)
from tests._platform import needs_symlinks
from tests.config._toml import EXISTING_CONFIG

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_config(base: Path) -> dict[str, object]:
    return tomllib.loads((base / "gymrat.toml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# basic scaffold with defaults
# ---------------------------------------------------------------------------


def test_scaffold_when_defaults_does_create_every_artifact(
    tmp_path: Path,
):
    result = scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    assert (result.config.status, result.runbook.status, result.skill.status) == (
        "created",
        "created",
        "created",
    )
    assert _read_config(tmp_path) == {"bench": "npm run bench", "runbook": DEFAULT_RUNBOOK_PATH}
    skill_text = (tmp_path / SKILL_RELATIVE_PATH).read_text(encoding="utf-8")
    assert skill_text == read_bundled_skill()


# ---------------------------------------------------------------------------
# runbook=False omits runbook
# ---------------------------------------------------------------------------


def test_scaffold_when_runbook_false_does_decline_the_runbook(tmp_path: Path):
    result = scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", runbook=False))

    config = _read_config(tmp_path)
    assert config == {"bench": "npm run bench"}
    assert result.runbook.status == "declined"


# ---------------------------------------------------------------------------
# special character round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bench",
    [
        pytest.param('tricky "val\\ue"', id="quotes-and-backslashes"),
        pytest.param('node "bench \N{ROCKET}.js"', id="character-outside-the-basic-plane"),
        pytest.param("npm run bench\x1b[0m", id="control-character"),
        pytest.param("npm run bench\x7f", id="delete-character"),
    ],
)
def test_scaffold_when_bench_has_special_characters_does_round_trip(tmp_path: Path, bench: str):
    scaffold(str(tmp_path), ScaffoldRequest(bench=bench, runbook=False))

    parsed = _read_config(tmp_path)
    assert parsed["bench"] == bench


def test_scaffold_when_bench_is_ascii_does_write_it_with_json_style_escapes(tmp_path: Path):
    scaffold(str(tmp_path), ScaffoldRequest(bench='tricky "val\\ue"', runbook=False))

    text = (tmp_path / "gymrat.toml").read_text(encoding="utf-8")
    assert text == 'bench = "tricky \\"val\\\\ue\\""\n'


#: What each artifact holds when a test plants it before the run.
_PLANTED = {
    "gymrat.toml": EXISTING_CONFIG,
    "gymrat-runbook.md": "# My Custom Runbook\n",
    SKILL_RELATIVE_PATH: "# Custom Skill\n",
}


@pytest.mark.parametrize(
    ("planted", "statuses"),
    [
        pytest.param(("gymrat.toml",), ("exists", "created", "created"), id="config"),
        pytest.param(tuple(_PLANTED), ("exists", "exists", "exists"), id="every-artifact"),
    ],
)
def test_scaffold_when_artifacts_already_exist_does_keep_them(
    tmp_path: Path, planted: tuple[str, ...], statuses: tuple[str, str, str]
):
    for relative in planted:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(_PLANTED[relative], encoding="utf-8")

    result = scaffold(str(tmp_path), ScaffoldRequest(bench=None, install_skill=True))

    assert (result.config.status, result.runbook.status, result.skill.status) == statuses
    assert {
        relative: (tmp_path / relative).read_text(encoding="utf-8") for relative in planted
    } == {relative: _PLANTED[relative] for relative in planted}


@needs_symlinks
def test_scaffold_when_config_is_a_symlink_to_a_config_does_write_the_other_artifacts(
    tmp_path: Path,
):
    (tmp_path / "linked.toml").write_text(EXISTING_CONFIG, encoding="utf-8")
    (tmp_path / "gymrat.toml").symlink_to(tmp_path / "linked.toml")

    result = scaffold(str(tmp_path), ScaffoldRequest(bench=None, install_skill=True))

    assert (result.config.status, result.runbook.status, result.skill.status) == (
        "exists",
        "created",
        "created",
    )


def test_scaffold_when_config_appears_after_its_existence_check_does_keep_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Another process creates ``gymrat.toml`` while this run looks for it: every
    # ``exists`` check reports it absent, yet the file is there by the time the run
    # reaches it, so it is kept.
    config = tmp_path / "gymrat.toml"
    real_exists = Path.exists

    def exists_that_misses_the_config(path: Path, **kwargs: bool) -> bool:
        if path == config:
            if not real_exists(path):
                config.write_text(EXISTING_CONFIG, encoding="utf-8")
            return False
        return real_exists(path, **kwargs)

    monkeypatch.setattr(
        Path, "exists", create_autospec(Path.exists, side_effect=exists_that_misses_the_config)
    )

    result = scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    assert result.config.status == "exists"
    assert config.read_text(encoding="utf-8") == EXISTING_CONFIG


def test_scaffold_when_runbook_appears_after_its_existence_check_does_keep_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Another process creates the runbook after this run looked for it: the check
    # reports it absent, yet the file is there when the write happens.
    runbook = tmp_path / DEFAULT_RUNBOOK_PATH
    real_is_file = Path.is_file

    def is_file_that_misses_the_runbook(path: Path, **kwargs: bool) -> bool:
        if path == runbook:
            if not real_is_file(path):
                runbook.write_text(_PLANTED[DEFAULT_RUNBOOK_PATH], encoding="utf-8")
            return False
        return real_is_file(path, **kwargs)

    monkeypatch.setattr(
        Path, "is_file", create_autospec(Path.is_file, side_effect=is_file_that_misses_the_runbook)
    )

    result = scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    assert result.runbook.status == "exists"
    assert runbook.read_text(encoding="utf-8") == _PLANTED[DEFAULT_RUNBOOK_PATH]


# ---------------------------------------------------------------------------
# skill file behavior
# ---------------------------------------------------------------------------


def test_scaffold_when_skill_declined_does_decline_the_skill(tmp_path: Path):
    result = scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=False))

    assert result.skill.status == "declined"


# ---------------------------------------------------------------------------
# bench validation
# ---------------------------------------------------------------------------


def test_scaffold_when_no_config_and_no_bench_does_raise(tmp_path: Path):
    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench=None))


def test_scaffold_when_bench_empty_does_raise(tmp_path: Path):
    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench=""))


# ---------------------------------------------------------------------------
# blocked artifact path raises GymratError
# ---------------------------------------------------------------------------


def _directory_at(*relatives: str) -> Callable[[Path], None]:
    def plant(base: Path) -> None:
        for relative in relatives:
            (base / relative).mkdir(parents=True)

    return plant


def _file_symlink_at(relative: str) -> Callable[[Path], None]:
    def plant(base: Path) -> None:
        target = base / "symlink-target.md"
        target.write_text("a real file\n", encoding="utf-8")
        (base / relative).parent.mkdir(parents=True, exist_ok=True)
        (base / relative).symlink_to(target)

    return plant


def _dangling_symlink_at(relative: str) -> Callable[[Path], None]:
    def plant(base: Path) -> None:
        target = base / "symlink-target.md"
        (base / relative).parent.mkdir(parents=True, exist_ok=True)
        (base / relative).symlink_to(target)

    return plant


def _file_at(relative: str) -> Callable[[Path], None]:
    def plant(base: Path) -> None:
        (base / relative).write_text("not a directory\n", encoding="utf-8")

    return plant


@pytest.mark.parametrize(
    ("plant", "blocked"),
    [
        pytest.param(
            _directory_at("gymrat.toml", "gymrat-runbook.md", SKILL_RELATIVE_PATH),
            f"gymrat.toml, gymrat-runbook.md, {SKILL_RELATIVE_PATH}",
            id="every-path-a-directory-named-in-write-order",
        ),
        pytest.param(
            _dangling_symlink_at("gymrat-runbook.md"),
            "gymrat-runbook.md",
            id="runbook-dangling-symlink",
            marks=needs_symlinks,
        ),
        pytest.param(
            _dangling_symlink_at("gymrat.toml"),
            "gymrat.toml",
            id="config-dangling-symlink",
            marks=needs_symlinks,
        ),
        pytest.param(
            _file_symlink_at("gymrat-runbook.md"),
            "gymrat-runbook.md",
            id="runbook-symlink-to-a-file",
            marks=needs_symlinks,
        ),
        pytest.param(
            _file_symlink_at(str(SKILL_RELATIVE_PATH)),
            str(SKILL_RELATIVE_PATH),
            id="skill-symlink-to-a-file",
            marks=needs_symlinks,
        ),
        pytest.param(_file_at(".claude"), ".claude", id="skill-ancestor-a-file"),
        pytest.param(
            _dangling_symlink_at(".claude"),
            ".claude",
            id="skill-ancestor-a-dangling-symlink",
            marks=needs_symlinks,
        ),
    ],
)
def test_scaffold_when_an_artifact_path_is_blocked_does_raise_naming_it(
    tmp_path: Path, plant: Callable[[Path], None], blocked: str
):
    plant(tmp_path)

    with pytest.raises(GymratError) as caught:
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert str(caught.value).endswith(blocked)


def test_scaffold_when_skipped_artifact_paths_are_directories_does_write_the_config(
    tmp_path: Path,
):
    (tmp_path / "gymrat-runbook.md").mkdir()
    (tmp_path / SKILL_RELATIVE_PATH).mkdir(parents=True)

    result = scaffold(
        str(tmp_path),
        ScaffoldRequest(bench="npm run bench", runbook=False, install_skill=False),
    )

    assert result.config.status == "created"


def test_scaffold_when_config_path_cannot_be_checked_does_raise_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def denied_exists(_path: Path, **_kwargs: object) -> bool:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "exists", create_autospec(Path.exists, side_effect=denied_exists))

    with pytest.raises(GymratError) as caught:
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    message = str(caught.value)
    assert str(tmp_path / "gymrat.toml") in message
    assert "Permission denied" in message


def _deny_checks_of(monkeypatch: pytest.MonkeyPatch, denied: Path) -> None:
    """Make every check of ``denied`` raise ``PermissionError``, as on Python 3.12.

    Python 3.12 raises from these checks under a directory without search
    permission; later versions return ``False`` instead.

    Args:
        monkeypatch: Patches the ``Path`` check methods for the test.
        denied: The path whose checks raise ``PermissionError``.
    """
    for name in ("exists", "is_file", "is_dir", "is_symlink"):
        real_check = getattr(Path, name)

        def check(path: Path, *, _real: Callable[..., bool] = real_check, **kwargs: bool) -> bool:
            if path == denied:
                raise PermissionError(13, "Permission denied", str(path))
            return _real(path, **kwargs)

        monkeypatch.setattr(Path, name, create_autospec(real_check, side_effect=check))


@pytest.mark.parametrize(
    ("already_there", "denied"),
    [
        pytest.param({}, "gymrat-runbook.md", id="runbook"),
        pytest.param(
            {".claude": None, ".claude/skills": None, ".claude/skills/gymrat": None},
            SKILL_RELATIVE_PATH,
            id="skill",
        ),
    ],
)
def test_scaffold_when_artifact_path_cannot_be_checked_does_raise_naming_it_and_leave_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    already_there: dict[str, str | None],
    denied: str,
):
    _plant_tree(tmp_path, already_there)
    _deny_checks_of(monkeypatch, tmp_path / denied)

    with pytest.raises(GymratError) as caught:
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert str(tmp_path / denied) in str(caught.value)
    assert _tree(tmp_path) == already_there


# ---------------------------------------------------------------------------
# config write failure
# ---------------------------------------------------------------------------


def test_scaffold_when_config_write_fails_does_raise_naming_the_config_with_the_os_reason_as_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def exploding_link(src: object, dst: object, **_kwargs: object) -> None:
        msg = "Read-only file system"
        raise OSError(msg)

    monkeypatch.setattr("os.link", create_autospec(os.link, side_effect=exploding_link))

    with pytest.raises(GymratError) as exc_info:
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    message = str(exc_info.value)
    assert ("gymrat.toml" in message, str(tmp_path) in message) == (True, True)
    assert exc_info.value.hint == "Read-only file system"


def test_scaffold_when_directory_cannot_be_created_does_raise_with_the_os_reason_as_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def exploding_mkdir(path: object, mode: int = 0o777) -> None:
        msg = "Read-only file system"
        raise OSError(msg)

    monkeypatch.setattr("os.mkdir", create_autospec(os.mkdir, side_effect=exploding_mkdir))

    with pytest.raises(GymratError) as exc_info:
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert (SKILL_RELATIVE_PATH in str(exc_info.value), exc_info.value.hint) == (
        True,
        "Read-only file system",
    )


def test_scaffold_when_base_directory_missing_does_raise_without_creating_it(tmp_path: Path):
    base = tmp_path / "banana"

    with pytest.raises(GymratError):
        scaffold(str(base), ScaffoldRequest(bench="npm run bench"))

    assert not base.exists()


STRAY_NAME = "stray.txt"
STRAY_CONTENT = "left by someone else\n"


def _fail_write_of(monkeypatch: pytest.MonkeyPatch, name: str, *, drop_stray: bool = False) -> None:
    """Make the hard link that puts one scaffolded file in place fail like a full disk.

    Args:
        monkeypatch: Patches ``os.link`` for the test.
        name: File name whose link into place fails.
        drop_stray: Whether a foreign file appears beside the destination just before the
            failure.
    """
    real_link = os.link

    def link_that_fails_on_name(
        src: str | os.PathLike[str], dst: str | os.PathLike[str], **kwargs: bool
    ) -> None:
        if Path(dst).name == name:
            if drop_stray:
                (Path(dst).parent / STRAY_NAME).write_text(STRAY_CONTENT, encoding="utf-8")
            msg = "No space left on device"
            raise OSError(msg)
        real_link(src, dst, **kwargs)

    monkeypatch.setattr("os.link", create_autospec(os.link, side_effect=link_that_fails_on_name))


def _tree(base: Path) -> dict[str, str | None]:
    """Every entry under ``base``: a file maps to its text, a directory to ``None``."""
    return {
        path.relative_to(base).as_posix(): (
            path.read_text(encoding="utf-8") if path.is_file() else None
        )
        for path in sorted(base.rglob("*"))
    }


def _plant_tree(base: Path, tree: dict[str, str | None]) -> None:
    """Create the entries of ``tree`` under ``base``, parents listed before children."""
    for relative, content in tree.items():
        if content is None:
            (base / relative).mkdir()
        else:
            (base / relative).write_text(content, encoding="utf-8")


def test_scaffold_when_runbook_write_fails_does_roll_back_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _fail_write_of(monkeypatch, "gymrat-runbook.md")

    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    assert not (tmp_path / "gymrat.toml").exists()


# ---------------------------------------------------------------------------
# a failed run removes what it created and nothing else
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "already_there",
    [
        pytest.param({}, id="nothing-existed"),
        pytest.param({"gymrat.toml": EXISTING_CONFIG}, id="config-existed"),
        pytest.param({".claude": None}, id="empty-claude-directory-existed"),
    ],
)
def test_scaffold_when_skill_write_fails_does_remove_only_what_this_run_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_there: dict[str, str | None]
):
    _plant_tree(tmp_path, already_there)
    _fail_write_of(monkeypatch, "SKILL.md")

    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert _tree(tmp_path) == already_there


def test_scaffold_when_created_directory_is_no_longer_empty_does_leave_it_and_its_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _fail_write_of(monkeypatch, "SKILL.md", drop_stray=True)

    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert _tree(tmp_path) == {
        ".claude": None,
        ".claude/skills": None,
        ".claude/skills/gymrat": None,
        f".claude/skills/gymrat/{STRAY_NAME}": STRAY_CONTENT,
    }


def test_scaffold_when_directory_appears_before_its_creation_does_leave_that_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Another process wins the race for ``.claude/skills``: the directory is
    # already there when this run's own creation attempt reaches the filesystem.
    real_mkdir = os.mkdir

    def mkdir_that_loses_the_race_for_skills(
        path: str | os.PathLike[str], mode: int = 0o777
    ) -> None:
        if Path(path).name == "skills":
            real_mkdir(path, mode)
        real_mkdir(path, mode)

    monkeypatch.setattr(
        "os.mkdir", create_autospec(os.mkdir, side_effect=mkdir_that_loses_the_race_for_skills)
    )
    _fail_write_of(monkeypatch, "SKILL.md")

    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert _tree(tmp_path) == {".claude": None, ".claude/skills": None}


def test_scaffold_when_file_takes_a_directory_path_before_its_creation_does_raise_and_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Another process puts a file at ``.claude`` after the blocked-path check.
    real_mkdir = os.mkdir

    def mkdir_that_finds_a_file(path: str | os.PathLike[str], mode: int = 0o777) -> None:
        if Path(path).name == ".claude":
            Path(path).write_text(STRAY_CONTENT, encoding="utf-8")
        real_mkdir(path, mode)

    monkeypatch.setattr("os.mkdir", create_autospec(os.mkdir, side_effect=mkdir_that_finds_a_file))

    with pytest.raises(GymratError):
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench", install_skill=True))

    assert _tree(tmp_path) == {".claude": STRAY_CONTENT}


# ---------------------------------------------------------------------------
# rollback must not mask the original error
# ---------------------------------------------------------------------------


def test_scaffold_when_rollback_unlink_fails_does_propagate_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The runbook write fails after the config is written, so the except-block
    # tries to unlink the config; that unlink also raises, and the original
    # error must still propagate.
    _fail_write_of(monkeypatch, "gymrat-runbook.md")
    original_unlink = Path.unlink

    def unlink_that_fails_on_config(self: Path, *, missing_ok: bool = False) -> None:
        if self.name == "gymrat.toml":
            msg = "device removed"
            raise OSError(msg)
        original_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(
        Path, "unlink", create_autospec(Path.unlink, side_effect=unlink_that_fails_on_config)
    )

    with pytest.raises(GymratError) as exc_info:
        scaffold(str(tmp_path), ScaffoldRequest(bench="npm run bench"))

    assert exc_info.value.hint == "No space left on device"
