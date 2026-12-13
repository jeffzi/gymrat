import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from gymrat.cli.options import OutputFormat
from gymrat.cli.run_setup import SharedFlags
from gymrat.config import (
    MAX_TIMEOUT_SECONDS,
    BenchlessConfig,
    CliFlags,
    KindEntry,
    MetricEntry,
    StopConfig,
    absolute_config_env,
    config_trace_args,
    find_implicit_base,
    inspect_config,
    resolve_config,
)
from gymrat.errors import GymratError
from tests._config import benchless_config
from tests._git import run_git
from tests._platform import needs_symlinks
from tests.config._toml import write_config, write_raw

# ---------------------------------------------------------------------------
# GYMRAT_* environment variables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EnvCase:
    """One GYMRAT_* precedence case.

    Bundles the variable under test, the flags/config that compete with it, and
    the settled field to read back, so a parametrized test takes a single case
    argument instead of one parameter per column.
    """

    env_var: str
    env_value: str
    settled_field: str
    expected: object
    flags: CliFlags = field(default_factory=CliFlags)
    config: dict[str, object] | None = None


def _arrange_env_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: EnvCase) -> None:
    if case.config is not None:
        write_config(tmp_path, case.config)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(case.env_var, case.env_value)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            EnvCase(
                "GYMRAT_PREPARE",
                "env-prepare",
                "prepare",
                "env-prepare",
                config={"bench": "b", "prepare": "config-prepare"},
            ),
            id="beats-config-prepare",
        ),
        pytest.param(
            EnvCase(
                "GYMRAT_TIMEOUT",
                "900",
                "timeout_seconds",
                900,
                config={"bench": "b", "timeout_seconds": 3600},
            ),
            id="beats-config-timeout",
        ),
        pytest.param(
            EnvCase(
                "GYMRAT_PREPARE",
                "env-prepare",
                "prepare",
                "flag-prepare",
                flags=CliFlags(bench="b", prepare="flag-prepare"),
            ),
            id="flag-wins-prepare",
        ),
        pytest.param(
            EnvCase("GYMRAT_SAMPLES", "abc", "samples", 5, flags=CliFlags(bench="b", samples=5)),
            id="flag-skips-validation-invalid-int",
        ),
    ],
)
def test_resolve_config_when_env_var_set_does_settle_by_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: EnvCase
):
    _arrange_env_case(tmp_path, monkeypatch, case)

    result = resolve_config(case.flags)

    assert getattr(result, case.settled_field) == case.expected


# ---------------------------------------------------------------------------
# settlement failures match inspect_config
# ---------------------------------------------------------------------------


def test_resolve_config_when_settlement_fails_does_raise_first_inspect_config_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {"samples": "bad"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GYMRAT_TIMEOUT", "abc")
    flags = CliFlags(bench="my-bench")
    first_problem = inspect_config(flags).problems[0]

    with pytest.raises(GymratError) as exc:
        resolve_config(flags)

    assert str(exc.value) == first_problem


# ---------------------------------------------------------------------------
# resolve_config — precedence and the bench requirement
# ---------------------------------------------------------------------------


def test_resolve_config_when_bench_missing_from_flags_and_config_does_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {})
    monkeypatch.chdir(tmp_path)

    with pytest.raises(GymratError):
        resolve_config(CliFlags())


def test_resolve_config_when_stop_sets_only_max_iterations_under_geomean_does_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {"bench": "config-bench", "stop": {"max_iterations": 5}})
    monkeypatch.chdir(tmp_path)

    result = resolve_config(CliFlags())

    assert result.stop == StopConfig(max_iterations=5)


# ---------------------------------------------------------------------------
# inspect_config — shared helpers
# ---------------------------------------------------------------------------

# The fully defaulted settled config: what inspect_config yields when neither
# flags nor a config file supply any value. bench lives on ConfigInspection, not
# on the settled BenchlessConfig, so it never appears here.
DEFAULT_CONFIG = benchless_config()


# ---------------------------------------------------------------------------
# inspect_config — settled configuration
# ---------------------------------------------------------------------------


def test_inspect_config_when_no_file_or_flags_does_settle_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags())

    assert result.config_path is None
    assert result.config == DEFAULT_CONFIG


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(
            {"adapter": "custom-adapter", "samples": 20, "timeout_seconds": 3600},
            benchless_config(adapter="custom-adapter", samples=20, timeout_seconds=3600),
            id="flag-backed-keys",
        ),
        pytest.param(
            {
                "unstable_noise_pct": 150.5,
                "filter": "npm run bench -- {names}",
                "primary": "decode/time",
                "stop": {"target_value": 1.5},
                "metrics": {"decode/time": {"direction": "higher"}},
                "kinds": {"memory": {"gating": False}},
            },
            benchless_config(
                unstable_noise_pct=150.5,
                filter="npm run bench -- {names}",
                primary="decode/time",
                stop=StopConfig(target_value=1.5),
                metrics={"decode/time": MetricEntry(direction="higher")},
                kinds={"memory": KindEntry(gating=False)},
            ),
            id="file-only-keys",
        ),
        pytest.param(
            {
                "env": {
                    "node26": {"vars": {"NODE_VERSION": "26.12.1", "NODE_OPTIONS": ""}},
                    "no-vars": {},
                }
            },
            benchless_config(
                env={"node26": {"NODE_VERSION": "26.12.1", "NODE_OPTIONS": ""}, "no-vars": {}}
            ),
            id="env-variables-by-name",
        ),
    ],
)
def test_inspect_config_when_valid_file_provides_values_does_settle_from_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: dict[str, object],
    expected: BenchlessConfig,
):
    write_config(tmp_path, {"bench": "config-bench", **content})
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags())

    assert result.config == expected
    assert result.bench == "config-bench"
    assert result.config_path == str(tmp_path / "gymrat.toml")


def test_inspect_config_when_flags_override_file_does_use_flag_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(
        tmp_path,
        {"bench": "config-bench", "adapter": "config-adapter", "samples": 20},
    )
    monkeypatch.chdir(tmp_path)

    result = inspect_config(
        CliFlags(bench="flag-bench", adapter="flag-adapter", samples=5, timeout=30)
    )

    assert result.config == benchless_config(adapter="flag-adapter", samples=5, timeout_seconds=30)
    assert result.bench == "flag-bench"


def test_inspect_config_when_base_dir_given_does_read_base_dir_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    write_config(base_dir, {"bench": "base-bench"})
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    write_config(cwd_dir, {"bench": "cwd-bench"})
    monkeypatch.chdir(cwd_dir)

    result = inspect_config(CliFlags(), str(base_dir))

    assert result.bench == "base-bench"


def test_inspect_config_when_config_flag_relative_to_cwd_does_read_named_file_over_base_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    nested_dir = tmp_path / "packages" / "core"
    nested_dir.mkdir(parents=True)
    write_config(tmp_path, {"bench": "a-bench", "checks": "base-checks"})
    write_config(nested_dir, {"bench": "a-bench", "checks": "cwd-checks"})
    write_config(nested_dir, {"bench": "a-bench", "checks": "named-checks"}, name="custom.toml")
    monkeypatch.chdir(nested_dir)

    result = inspect_config(CliFlags(config="custom.toml"), str(tmp_path))

    assert result.config is not None
    assert result.config.checks == "named-checks"


def test_inspect_config_when_cwd_inside_git_repo_does_find_config_at_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_git(["init"], str(tmp_path))
    write_config(tmp_path, {"bench": "repo-bench", "checks": "repo-checks"})
    nested_dir = tmp_path / "packages" / "core"
    nested_dir.mkdir(parents=True)
    monkeypatch.chdir(nested_dir)

    result = inspect_config(CliFlags(bench="flag-bench"))

    assert result.config is not None
    assert result.config.checks == "repo-checks"


def test_inspect_config_when_config_flag_names_file_in_other_dir_does_resolve_runbook_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_dir = tmp_path / "settings"
    config_dir.mkdir()
    (tmp_path / "docs").mkdir()
    runbook = "../docs/RUNBOOK.md"
    write_config(config_dir, {"bench": "a-bench", "runbook": runbook})
    (config_dir / runbook).write_text("# Steps\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags(config="settings/gymrat.toml"))

    assert result.config is not None
    assert result.config.runbook == str(tmp_path / "docs" / "RUNBOOK.md")


# ---------------------------------------------------------------------------
# find_implicit_base
# ---------------------------------------------------------------------------


def test_find_implicit_base_when_git_declines_for_cwd_does_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / ".git").write_text("banana\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(GymratError):
        find_implicit_base()


# ---------------------------------------------------------------------------
# inspect_config — collected problems (a config problem never raises)
# ---------------------------------------------------------------------------


def _names_reported_once(problems: list[str], names: list[str]) -> list[str]:
    # The names exactly one problem carries; callers compare the problem count too,
    # so a missing or extra problem fails as well.
    return [name for name in names if sum(name in problem for problem in problems) == 1]


def _name_config_by_flag(_monkeypatch: pytest.MonkeyPatch, config_path: str) -> CliFlags:
    return CliFlags(bench="my-bench", config=config_path)


def _name_config_by_env_var(monkeypatch: pytest.MonkeyPatch, config_path: str) -> CliFlags:
    monkeypatch.setenv("GYMRAT_CONFIG", config_path)
    return CliFlags(bench="my-bench")


@pytest.mark.parametrize(
    "name_config",
    [
        pytest.param(_name_config_by_flag, id="flag"),
        pytest.param(_name_config_by_env_var, id="env-var"),
    ],
)
def test_inspect_config_when_config_source_names_missing_path_does_report_naming_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name_config: Callable[[pytest.MonkeyPatch, str], CliFlags],
):
    missing_path = tmp_path / "typo.toml"
    flags = name_config(monkeypatch, str(missing_path))

    result = inspect_config(flags)

    assert result.config_path == str(missing_path)
    assert len(result.problems) == 1
    assert str(missing_path) in result.problems[0]


def test_inspect_config_when_relative_config_path_crosses_a_symlink_does_keep_the_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    write_config(real_dir, {"bench": "a-bench"})
    (tmp_path / "linked").symlink_to(real_dir, target_is_directory=True)
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags(config="linked/gymrat.toml"))

    assert result.config_path == str(tmp_path / "linked" / "gymrat.toml")


def test_inspect_config_when_target_value_with_geomean_primary_does_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(
        tmp_path,
        {"bench": "config-bench", "stop": {"target_value": 1.5}, "primary": "geomean"},
    )
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags())

    assert len(result.problems) == 1


@pytest.mark.parametrize(
    "runbook",
    [pytest.param("missing.md", id="missing"), pytest.param("docs", id="directory")],
)
def test_inspect_config_when_runbook_not_an_existing_file_does_report_naming_field_and_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runbook: str
):
    write_config(tmp_path, {"bench": "config-bench", "runbook": runbook})
    (tmp_path / "docs").mkdir()
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags())

    assert len(result.problems) == 1
    assert "runbook" in result.problems[0]
    assert result.problems[0].endswith(f'"{runbook}"')


def test_inspect_config_when_runbook_path_cannot_be_read_does_report_naming_the_path_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {"bench": "config-bench", "runbook": "runbook.md"})
    monkeypatch.chdir(tmp_path)
    real_stat = Path.stat

    def stat_denied_for_the_runbook(path: Path, **kwargs: bool) -> os.stat_result:
        if path.name == "runbook.md":
            raise PermissionError(13, "Permission denied")
        return real_stat(path, **kwargs)

    monkeypatch.setattr(
        Path, "stat", create_autospec(Path.stat, side_effect=stat_denied_for_the_runbook)
    )

    result = inspect_config(CliFlags())

    assert len(result.problems) == 1
    assert '"runbook.md"' in result.problems[0]
    assert result.problems[0].endswith(": Permission denied")


def test_inspect_config_when_runbook_embeds_nul_does_report_problem_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_raw(tmp_path, 'bench = "config-bench"\nrunbook = "a\\u0000b"\n')
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags())

    assert len(result.problems) == 1
    assert '"a\\u0000b"' in result.problems[0]


def test_inspect_config_when_flag_holds_blank_string_does_report_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    names = ["--config"]

    result = inspect_config(CliFlags(config="   "))

    assert (len(result.problems), _names_reported_once(result.problems, names)) == (
        len(names),
        names,
    )


#: Only the information separators U+001C-U+001F, which ``str.strip`` treats as whitespace.
_SEPARATORS_ONLY = "\x1c\x1d\x1e\x1f"


def _bench_in_file(tmp_path: Path, _monkeypatch: pytest.MonkeyPatch) -> CliFlags:
    write_config(tmp_path, {"bench": _SEPARATORS_ONLY})
    return CliFlags()


def _bench_by_flag(_tmp_path: Path, _monkeypatch: pytest.MonkeyPatch) -> CliFlags:
    return CliFlags(bench=_SEPARATORS_ONLY)


def _bench_by_env_var(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CliFlags:
    monkeypatch.setenv("GYMRAT_BENCH", _SEPARATORS_ONLY)
    return CliFlags()


@pytest.mark.parametrize(
    ("set_bench", "name"),
    [
        pytest.param(_bench_in_file, "bench", id="gymrat-toml"),
        pytest.param(_bench_by_flag, "--bench", id="flag"),
        pytest.param(_bench_by_env_var, "GYMRAT_BENCH", id="env-var"),
    ],
)
def test_inspect_config_when_bench_only_information_separators_does_reject_as_blank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    set_bench: Callable[[Path, pytest.MonkeyPatch], CliFlags],
    name: str,
):
    flags = set_bench(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)

    result = inspect_config(flags)

    assert len(result.problems) == 1
    assert name in result.problems[0]


def test_inspect_config_when_config_flag_blank_does_not_load_implicit_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {"bench": "cwd-bench"})
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags(bench="b", config="   "))

    # A blank --config is a broken source, not an absent one: the gymrat.toml
    # sitting in the working directory must not be picked up in its place.
    assert result.config_path is None


def test_inspect_config_when_every_step_fails_does_report_flags_env_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {"filter": "npm run bench", "runbook": "missing.md"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GYMRAT_SAMPLES", "abc")
    names = ["--adapter", "GYMRAT_SAMPLES", "filter", "runbook"]

    result = inspect_config(CliFlags(bench="my-bench", adapter=""))

    assert (len(result.problems), _names_reported_once(result.problems, names)) == (
        len(names),
        names,
    )
    assert result.config is None


def test_inspect_config_when_file_fails_its_schema_does_stop_before_the_loop_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(tmp_path, {"samples": "bad", "filter": "npm run bench", "runbook": "missing.md"})
    monkeypatch.chdir(tmp_path)

    result = inspect_config(CliFlags(bench="my-bench"))

    assert _names_reported_once(result.problems, ["samples"]) == ["samples"]
    assert len(result.problems) == 1


# ---------------------------------------------------------------------------
# paths whose `..` follows a symlink
# ---------------------------------------------------------------------------


def _link_directory(link: Path, target: Path) -> None:
    """Link a directory; a junction on Windows, which needs no extra privileges there."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603 -- fixed command plus test-chosen paths
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],  # noqa: S607 -- cmd from PATH
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The parent of the directory that ``linked`` in the working directory links to."""
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    real_dir = tmp_path / "elsewhere" / "real"
    real_dir.mkdir(parents=True)
    _link_directory(launch_dir / "linked", real_dir)
    monkeypatch.chdir(launch_dir)
    return real_dir.parent


@needs_symlinks
@pytest.mark.parametrize(
    "name_config",
    [
        pytest.param(_name_config_by_flag, id="flag"),
        pytest.param(_name_config_by_env_var, id="env-var"),
    ],
)
def test_inspect_config_when_config_path_leaves_a_symlink_does_read_the_file_beside_its_target(
    elsewhere: Path,
    monkeypatch: pytest.MonkeyPatch,
    name_config: Callable[[pytest.MonkeyPatch, str], CliFlags],
):
    write_config(Path.cwd(), {"checks": "beside-the-link"})
    config_path = write_config(elsewhere, {"checks": "beside-the-target"})
    flags = name_config(monkeypatch, "linked/../gymrat.toml")

    result = inspect_config(flags)

    assert result.config is not None
    assert result.config.checks == "beside-the-target"
    assert result.config_path == str(config_path)


@needs_symlinks
def test_inspect_config_when_config_path_crosses_a_symlink_after_leaving_one_does_keep_the_later(
    elsewhere: Path,
):
    write_config(elsewhere / "real", {"bench": "a-bench"})
    (elsewhere / "alias").symlink_to(elsewhere / "real", target_is_directory=True)

    result = inspect_config(CliFlags(config="linked/../alias/gymrat.toml"))

    assert result.config_path == str(elsewhere / "alias" / "gymrat.toml")


@needs_symlinks
@pytest.mark.parametrize(
    "config_path",
    [
        pytest.param("linked/../typo.toml", id="file-missing-beside-the-target"),
        pytest.param("nowhere/../typo.toml", id="directory-missing"),
        pytest.param("loop/../typo.toml", id="symlink-loop"),
    ],
)
@pytest.mark.usefixtures("elsewhere")
def test_inspect_config_when_config_path_opens_no_file_does_report_despite_one_beside_the_link(
    config_path: str,
):
    loop = Path("loop")
    loop.symlink_to(loop)
    write_config(Path.cwd(), {"bench": "a-bench"}, name="typo.toml")

    result = inspect_config(CliFlags(bench="my-bench", config=config_path))

    assert len(result.problems) == 1
    assert "typo.toml" in result.problems[0]


@needs_symlinks
def test_absolute_config_env_when_config_path_leaves_a_symlink_does_name_the_file_beside_its_target(
    elsewhere: Path, monkeypatch: pytest.MonkeyPatch
):
    write_config(Path.cwd(), {"bench": "beside-the-link"})
    config_path = write_config(elsewhere, {"bench": "beside-the-target"})
    monkeypatch.setenv("GYMRAT_CONFIG", "linked/../gymrat.toml")

    child_env = absolute_config_env()

    assert child_env == {"GYMRAT_CONFIG": str(config_path)}


def test_inspect_config_when_runbook_leaves_a_symlinked_config_dir_does_resolve_beside_the_real_dir(
    elsewhere: Path,
):
    write_config(elsewhere / "real", {"bench": "a-bench", "runbook": "../RUNBOOK.md"})
    Path("RUNBOOK.md").write_text("# Beside the link\n", encoding="utf-8")
    runbook = elsewhere / "RUNBOOK.md"
    runbook.write_text("# Beside the target\n", encoding="utf-8")

    result = inspect_config(CliFlags(config="linked/gymrat.toml"))

    assert result.config is not None
    assert result.config.runbook == str(runbook)


@needs_symlinks
@pytest.mark.parametrize(
    ("runbook", "shown_runbook"),
    [
        pytest.param("../RUNBOOK.md", "../RUNBOOK.md", id="missing-beside-the-real-dir"),
        pytest.param("loop/../RUNBOOK.md", "loop/../RUNBOOK.md", id="symlink-loop"),
        pytest.param("a\0b/../RUNBOOK.md", "a\\u0000b/../RUNBOOK.md", id="nul"),
    ],
)
def test_inspect_config_when_runbook_opens_no_file_does_report_despite_one_where_the_text_points(
    elsewhere: Path, runbook: str, shown_runbook: str
):
    loop = elsewhere / "real" / "loop"
    loop.symlink_to(loop)
    write_config(elsewhere / "real", {"bench": "a-bench", "runbook": runbook})
    for decoy_dir in (Path.cwd(), elsewhere / "real"):
        (decoy_dir / "RUNBOOK.md").write_text("# Decoy\n", encoding="utf-8")

    result = inspect_config(CliFlags(config="linked/gymrat.toml"))

    assert len(result.problems) == 1
    assert f'"{shown_runbook}"' in result.problems[0]


# ---------------------------------------------------------------------------
# inspect_config — GYMRAT_* environment variables
# ---------------------------------------------------------------------------


def test_inspect_config_when_config_env_var_blank_does_report_naming_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GYMRAT_CONFIG", "  \n  ")
    names = ["GYMRAT_CONFIG"]

    result = inspect_config(CliFlags(bench="b"))

    assert (len(result.problems), _names_reported_once(result.problems, names)) == (
        len(names),
        names,
    )


def test_inspect_config_when_integer_env_var_exceeds_cap_does_report_the_rejected_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cap = MAX_TIMEOUT_SECONDS
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GYMRAT_TIMEOUT", str(cap + 1))
    names = ["GYMRAT_TIMEOUT"]

    result = inspect_config(CliFlags(bench="my-bench"))

    assert (len(result.problems), _names_reported_once(result.problems, names)) == (
        len(names),
        names,
    )
    assert result.problems[0].endswith(f'"{cap + 1}"')


# ---------------------------------------------------------------------------
# config_trace_args
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param(CliFlags(samples=0, timeout=0), {"samples": 0, "timeout": 0}, id="zero-kept"),
        pytest.param(
            SharedFlags(samples=5, format=OutputFormat.json),
            {"samples": 5},
            id="subclass-fields-left-out",
        ),
    ],
)
def test_config_trace_args_when_flags_vary_does_keep_only_the_set_overrides(
    flags: CliFlags, expected: dict[str, object]
):
    args = config_trace_args(flags)

    assert args == expected


def test_config_trace_args_when_given_extras_does_append_the_set_ones_in_order():
    flags = CliFlags(samples=5)

    args = config_trace_args(flags, baseline="main", message=None, allow_unimproved=True)

    assert list(args.items())[-2:] == [("baseline", "main"), ("allow_unimproved", True)]
