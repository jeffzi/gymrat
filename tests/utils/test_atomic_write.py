"""Behavioral tests for the atomic file writes in :mod:`gymrat.utils`.

``write_text_atomic`` writes UTF-8 text to a temporary sibling, flushes it and
syncs it to disk, then renames it over the target, so a reader sees either the
previous content or the full new content — never a partial file. On failure
the target is untouched, the temporary file is removed, and the ``OSError``
propagates.

``create_text_atomic`` publishes the same way but never replaces: when a file
already exists at the target it raises ``FileExistsError`` and leaves that file
as it was. On any failure no temporary file is left behind.
"""

import errno
import os
import re
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from gymrat.utils import (
    create_text_atomic,
    write_text_atomic,
)
from tests._platform import needs_posix_file_modes

OLD_TEXT = "previous content\n"
NEW_TEXT = "café ✓ new content\n"

# ---------------------------------------------------------------------------
# write_text_atomic: successful write
# ---------------------------------------------------------------------------


@pytest.fixture
def target(tmp_path: Path) -> Path:
    """A target file holding ``OLD_TEXT``."""
    path = tmp_path / "state.json"
    path.write_text(OLD_TEXT, encoding="utf-8")
    return path


def _entries(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir())


@pytest.mark.parametrize(
    "previous",
    [
        pytest.param(None, id="target-absent"),
        pytest.param(OLD_TEXT, id="target-exists"),
    ],
)
def test_write_text_atomic_when_called_does_write_utf8_text_without_leftover_temp(
    tmp_path: Path, previous: str | None
):
    path = tmp_path / "state.json"
    if previous is not None:
        path.write_text(previous, encoding="utf-8")

    write_text_atomic(path, NEW_TEXT)

    assert path.read_bytes() == NEW_TEXT.encode("utf-8")
    assert _entries(tmp_path) == ["state.json"]


# ---------------------------------------------------------------------------
# write_text_atomic: file mode
# ---------------------------------------------------------------------------


@pytest.fixture
def umask() -> Iterator[int]:
    """The process umask set to ``0o022``; the previous one is restored on teardown."""
    mask = 0o022
    previous = os.umask(mask)
    yield mask
    os.umask(previous)


@needs_posix_file_modes
def test_write_text_atomic_when_target_absent_does_create_it_with_the_umask_mode(
    tmp_path: Path, umask: int
):
    path = tmp_path / "state.json"

    write_text_atomic(path, NEW_TEXT)

    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~umask


@pytest.fixture
def stripping_umask() -> Iterator[None]:
    """A umask that strips the other bits a rewritten file would otherwise lose."""
    previous = os.umask(0o007)
    yield
    os.umask(previous)


@needs_posix_file_modes
@pytest.mark.usefixtures("stripping_umask")
def test_write_text_atomic_when_target_exists_does_keep_its_mode(target: Path):
    target.chmod(0o755)

    write_text_atomic(target, NEW_TEXT)

    assert stat.S_IMODE(target.stat().st_mode) == 0o755


@needs_posix_file_modes
def test_write_text_atomic_when_target_is_owner_only_does_never_hold_new_content_in_a_wider_file(
    target: Path, monkeypatch: pytest.MonkeyPatch
):
    target.chmod(0o600)
    real_fsync = os.fsync
    wider_bits_when_synced: set[int] = set()

    def recording_fsync(fd: int) -> None:
        real_fsync(fd)
        synced = os.fstat(fd)
        if stat.S_ISREG(synced.st_mode):
            wider_bits_when_synced.add(stat.S_IMODE(synced.st_mode) & ~0o600)

    monkeypatch.setattr("os.fsync", recording_fsync)

    write_text_atomic(target, NEW_TEXT)

    assert wider_bits_when_synced == {0}


# ---------------------------------------------------------------------------
# write_text_atomic: failed write
# ---------------------------------------------------------------------------


def _fail_fsync(monkeypatch: pytest.MonkeyPatch) -> str:
    def exploding_fsync(fd: int) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr("os.fsync", exploding_fsync)
    return "disk full"


def _fail_replace(monkeypatch: pytest.MonkeyPatch) -> str:
    def exploding_replace(src: object, dst: object) -> None:
        msg = "Read-only file system"
        raise OSError(msg)

    monkeypatch.setattr("os.replace", exploding_replace)
    return "Read-only file system"


@pytest.mark.parametrize(
    "break_write",
    [
        pytest.param(_fail_fsync, id="fsync-fails"),
        pytest.param(_fail_replace, id="rename-fails"),
    ],
)
def test_write_text_atomic_when_write_fails_does_leave_the_directory_as_it_was(
    target: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_write: Callable[[pytest.MonkeyPatch], str],
):
    reason = break_write(monkeypatch)

    with pytest.raises(OSError, match=reason):
        write_text_atomic(target, NEW_TEXT)

    assert target.read_text(encoding="utf-8") == OLD_TEXT
    assert _entries(target.parent) == ["state.json"]


# ---------------------------------------------------------------------------
# create_text_atomic
# ---------------------------------------------------------------------------


def test_create_text_atomic_when_target_absent_does_write_utf8_text_without_leftover_temp(
    tmp_path: Path,
):
    path = tmp_path / "state.json"

    create_text_atomic(path, NEW_TEXT)

    assert path.read_bytes() == NEW_TEXT.encode("utf-8")
    assert _entries(tmp_path) == ["state.json"]


def test_create_text_atomic_when_target_exists_does_raise_leaving_the_directory_as_it_was(
    target: Path,
):
    with pytest.raises(FileExistsError):
        create_text_atomic(target, NEW_TEXT)

    assert target.read_text(encoding="utf-8") == OLD_TEXT
    assert _entries(target.parent) == ["state.json"]


def test_create_text_atomic_when_write_fails_does_leave_directory_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reason = _fail_fsync(monkeypatch)

    with pytest.raises(OSError, match=reason):
        create_text_atomic(tmp_path / "state.json", NEW_TEXT)

    assert _entries(tmp_path) == []


# ---------------------------------------------------------------------------
# create_text_atomic: filesystem without hard links
# ---------------------------------------------------------------------------


_ERROR_INVALID_FUNCTION = 1
"""The Windows error exFAT returns for a hard link; CPython maps it to ``EINVAL``."""

_ERROR_INVALID_PARAMETER = 87
"""A Windows error CPython also maps to ``EINVAL``, for a cause other than missing links."""


class _WindowsOSError(OSError):
    """An ``OSError`` carrying the Windows error code that non-Windows stubs omit."""

    def __init__(self, code: int, message: str, winerror: int) -> None:
        super().__init__(code, message)
        self.winerror = winerror


def _refuse_hard_links(
    monkeypatch: pytest.MonkeyPatch, code: int, winerror: int | None = None
) -> list[object]:
    attempts: list[object] = []

    def refusing_link(src: object, dst: object, *args: object, **kwargs: object) -> None:
        attempts.append(dst)
        if winerror is None:
            raise OSError(code, os.strerror(code))
        raise _WindowsOSError(code, os.strerror(code), winerror)

    monkeypatch.setattr("os.link", refusing_link)
    return attempts


@pytest.mark.parametrize(
    ("platform", "code", "winerror"),
    [
        pytest.param(sys.platform, errno.EPERM, None, id="eperm"),
        pytest.param("win32", errno.EINVAL, _ERROR_INVALID_FUNCTION, id="windows-invalid-function"),
    ],
)
def test_create_text_atomic_when_hard_links_refused_does_still_create_the_file(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    code: int,
    winerror: int | None,
):
    monkeypatch.setattr("sys.platform", platform)
    _refuse_hard_links(monkeypatch, code, winerror)
    path = tmp_path / "state.json"

    create_text_atomic(path, NEW_TEXT)

    assert path.read_bytes() == NEW_TEXT.encode("utf-8")
    assert _entries(tmp_path) == ["state.json"]


@pytest.mark.parametrize(
    ("platform", "code", "winerror"),
    [
        pytest.param(sys.platform, errno.EACCES, None, id="eacces"),
        pytest.param(
            "win32", errno.EINVAL, _ERROR_INVALID_PARAMETER, id="windows-einval-other-cause"
        ),
    ],
)
def test_create_text_atomic_when_link_fails_otherwise_does_raise_creating_nothing(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    code: int,
    winerror: int | None,
):
    monkeypatch.setattr("sys.platform", platform)
    _refuse_hard_links(monkeypatch, code, winerror)

    with pytest.raises(OSError, match=re.escape(os.strerror(code))) as caught:
        create_text_atomic(tmp_path / "state.json", NEW_TEXT)

    assert caught.value.errno == code
    assert _entries(tmp_path) == []


def test_create_text_atomic_when_hard_links_refused_and_target_exists_does_raise_keeping_it(
    target: Path, monkeypatch: pytest.MonkeyPatch
):
    _refuse_hard_links(monkeypatch, errno.EPERM)

    with pytest.raises(FileExistsError):
        create_text_atomic(target, NEW_TEXT)

    assert target.read_text(encoding="utf-8") == OLD_TEXT
    assert _entries(target.parent) == ["state.json"]


def test_create_text_atomic_when_hard_links_refused_and_fallback_write_fails_does_leave_directory_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    link_attempts = _refuse_hard_links(monkeypatch, errno.EPERM)
    real_fsync = os.fsync

    def fsync_failing_after_link(fd: int) -> None:
        if link_attempts:
            msg = "disk full"
            raise OSError(msg)
        real_fsync(fd)

    monkeypatch.setattr("os.fsync", fsync_failing_after_link)

    with pytest.raises(OSError, match="disk full"):
        create_text_atomic(tmp_path / "state.json", NEW_TEXT)

    assert _entries(tmp_path) == []


# ---------------------------------------------------------------------------
# write_text_atomic: umask without owner-write
# ---------------------------------------------------------------------------

needs_non_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores missing write permission"
)


@pytest.fixture
def dir_under_read_only_umask(tmp_path: Path) -> Iterator[Path]:
    """``tmp_path``, with a ``0o277`` umask set after it exists so new files lack owner-write."""
    previous = os.umask(0o277)
    yield tmp_path
    os.umask(previous)


@needs_posix_file_modes
@needs_non_root
def test_write_text_atomic_when_umask_strips_owner_write_does_write_the_text_without_leftover_temp(
    dir_under_read_only_umask: Path,
):
    path = dir_under_read_only_umask / "state.json"

    write_text_atomic(path, NEW_TEXT)

    assert path.read_bytes() == NEW_TEXT.encode("utf-8")
    assert _entries(dir_under_read_only_umask) == ["state.json"]
