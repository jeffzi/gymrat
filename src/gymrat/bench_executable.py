"""Check that the executable a bench command starts can run, without running the bench.

The command is split the way the platform's shell splits it. A command whose
executable only the shell can settle is left unchecked.
"""

import os
import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from gymrat.utils import is_regular_file, os_error_reason

_SHELL_OPERATOR_RE = re.compile(r"[;&|(){}<>\n]")
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")

# Builtins that can start a bench: the shell runs them itself, so whether a file of
# the same name exists says nothing about the bench.
_POSIX_BUILTIN_RE = re.compile(
    r"[.:\[]|alias|bg|break|builtin|cd|command|continue|echo|eval|exec|exit|export|false|fc|fg"
    r"|hash|jobs|kill|printf|pwd|read|readonly|return|set|shift|source|test|times|trap|true|type"
    r"|ulimit|umask|unset|wait"
)
_CMD_BUILTIN_RE = re.compile(
    r"assoc|break|call|cd|chdir|cls|color|copy|date|del|dir|echo|erase|exit|for|goto|if|md|mkdir"
    r"|mklink|move|path|pause|prompt|rd|rem|ren|rename|rmdir|set|shift|start|time|title|type|ver"
    r"|verify|vol",
    re.IGNORECASE,
)

# The extensions cmd.exe tries when PATHEXT is unset.
_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD"


@dataclass(frozen=True, slots=True)
class ExecutableProbe:
    """Whether a bench's executable can run, and a line that names it and says why."""

    can_run: bool
    detail: str


def _only_shell_resolves(word: str) -> bool:
    """Whether ``word`` is a builtin of the platform's shell, or holds text the shell expands."""
    if word.startswith("~") or "$" in word or "`" in word:
        return True
    if sys.platform == "win32":
        return "%" in word or _CMD_BUILTIN_RE.fullmatch(word) is not None
    return _POSIX_BUILTIN_RE.fullmatch(word) is not None


def _first_command_word(bench: str) -> str | None:
    """Extract the first real executable from a shell command string.

    The executable check is meaningless for compound shell expressions
    (operators or several lines) and for a word only the shell can resolve
    (``~``, a variable, a command substitution, a builtin), so those yield no
    word. On win32 a backslash is a path separator, not an escape, so the bench
    is split without POSIX escaping.

    Args:
        bench: The shell command string to extract the first token from.

    Returns:
        The first token that is not an env-var assignment (``VAR=val``), or
        ``None`` when no executable can be checked statically.
    """
    if _SHELL_OPERATOR_RE.search(bench):
        return None

    posix = sys.platform != "win32"
    try:
        tokens = shlex.split(bench, posix=posix)
    except ValueError:
        return None

    word = next((token for token in tokens if not _ASSIGNMENT_RE.match(token)), None)
    if word is None or _only_shell_resolves(word):
        return None
    # Non-POSIX splitting keeps a token's quotes; the executable is what they enclose.
    return word if posix else word.strip('"')


def _files_run_for(executable: str, base_dir: str) -> list[Path]:
    """The files the shell tries, in order, for ``executable`` read from ``base_dir``."""
    target = Path(base_dir, executable)
    if sys.platform != "win32":
        return [target]

    extensions = (os.environ.get("PATHEXT") or _DEFAULT_PATHEXT).split(os.pathsep)
    with_extension = [Path(f"{target}{extension}") for extension in extensions if extension]
    # cmd.exe never runs a file that has no extension.
    has_extension = PureWindowsPath(executable).suffix != ""
    return [target, *with_extension] if has_extension else with_extension


def _find_by_name(executable: str, base_dir: str) -> str | None:
    """Where the shell, run in ``base_dir``, finds a bare ``executable``, or ``None``."""
    windows = sys.platform == "win32"
    # cmd.exe searches its working directory before PATH, unless this variable is set.
    if (
        windows
        and "NoDefaultCurrentDirectoryInExePath" not in os.environ
        and any(
            is_regular_file(candidate) is True for candidate in _files_run_for(executable, base_dir)
        )
    ):
        return "in the bench's directory"

    path = os.environ.get("PATH")
    if path is None and not windows:
        found = shutil.which(executable) is not None
    else:
        # For a bare name, `shutil.which` searches from this process's directory, so each PATH
        # entry is joined to the name and made absolute. A relative entry is read from
        # `base_dir`, as is an empty POSIX entry. An empty PATH has no entries.
        found = any(
            shutil.which(str(Path(base_dir, entry, executable).absolute())) is not None
            for entry in (path.split(os.pathsep) if path else [])
            if entry or not windows
        )
    return "on PATH" if found else None


def probe_bench_executable(bench: str, base_dir: str) -> ExecutableProbe | None:
    """Look up the executable ``bench`` starts: a bare name by search, a path on disk.

    A bare name is searched for on PATH; on win32, ``base_dir`` is searched first,
    as cmd.exe does.

    Args:
        bench: The shell command string whose executable is looked up.
        base_dir: The directory the bench runs in. An executable given as a path
            and relative PATH entries are resolved against it.

    Returns:
        The outcome of the lookup, or ``None`` when no executable can be
        checked statically.
    """
    executable = _first_command_word(bench)
    if executable is None:
        return None

    is_path = any(sep and sep in executable for sep in (os.sep, os.altsep))
    if not is_path:
        where = _find_by_name(executable, base_dir)
        outcome = "was not found on PATH" if where is None else f"is available {where}"
        return ExecutableProbe(can_run=where is not None, detail=f"{executable} {outcome}")

    for candidate in _files_run_for(executable, base_dir):
        is_file = is_regular_file(candidate)
        if isinstance(is_file, OSError):
            return ExecutableProbe(
                can_run=False, detail=f"Could not check {executable}: {os_error_reason(is_file)}"
            )
        if not is_file:
            continue
        if os.access(candidate, os.X_OK):
            return ExecutableProbe(can_run=True, detail=f"{executable} is executable")
        return ExecutableProbe(can_run=False, detail=f"{executable} is not executable")
    return ExecutableProbe(can_run=False, detail=f"{executable} was not found")
