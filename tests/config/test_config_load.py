import json
from collections.abc import Callable
from pathlib import Path

import pytest

from gymrat.config import (
    ConfigFile,
    load_config_file_collecting,
    validate_config_dict,
)
from gymrat.errors import GymratError
from tests.config._toml import write_config, write_raw

#: A document whose decimal integer literal has more digits than the
#: interpreter converts, so the TOML parser raises a plain ``ValueError``.
DIGIT_LIMIT_DOCUMENT = "samples = 1" + "0" * 5000

#: A document nested deeper than the interpreter's recursion limit, so the TOML
#: parser raises ``RecursionError``.
DEEP_NESTING_DOCUMENT = "bench = " + "[" * 100_000 + "]" * 100_000

# ---------------------------------------------------------------------------
# valid TOML with known keys
# ---------------------------------------------------------------------------


def test_load_config_file_collecting_when_integral_float_given_does_parse_it_as_an_integer(
    tmp_path: Path,
):
    config_path = write_raw(tmp_path, "samples = 5.0")

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, problems) == (ConfigFile(samples=5), [])


# ---------------------------------------------------------------------------
# documents the TOML parser rejects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "document",
    [
        pytest.param(DIGIT_LIMIT_DOCUMENT, id="integer-past-digit-limit"),
        pytest.param(DEEP_NESTING_DOCUMENT, id="nesting-past-recursion-limit"),
    ],
)
def test_load_config_file_collecting_when_parser_rejects_document_does_report_parse_problem(
    tmp_path: Path, document: str
):
    config_path = write_raw(tmp_path, document)

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert str(config_path) in problems[0]


# ---------------------------------------------------------------------------
# unknown keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "key_path"),
    [
        pytest.param({"bench": "name", "badKey": "value"}, "badKey", id="top-level"),
        pytest.param({"hooks": {"badKey": "value"}}, "hooks.badKey", id="nested-table"),
    ],
)
def test_load_config_file_collecting_when_key_unknown_does_report_its_path(
    tmp_path: Path, config: dict[str, object], key_path: str
):
    config_path = write_config(tmp_path, config)

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert problems[0].endswith(f": {key_path}")


# ---------------------------------------------------------------------------
# values of the wrong type or out of range
# ---------------------------------------------------------------------------


def test_load_config_file_collecting_when_metrics_not_a_mapping_does_name_key_path_and_rejected_value(
    tmp_path: Path,
):
    config_path = write_config(tmp_path, {"metrics": 42})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert "metrics" in problems[0]
    assert problems[0].endswith("42")


def test_load_config_file_collecting_when_multiple_fields_invalid_does_report_every_problem(
    tmp_path: Path,
):
    config_path = write_config(tmp_path, {"bench": 42, "samples": 0})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert config_file is None
    assert len(problems) == 2
    assert any("bench" in problem for problem in problems)
    assert any("samples" in problem for problem in problems)


# ---------------------------------------------------------------------------
# section keys
# ---------------------------------------------------------------------------


def test_load_config_file_collecting_when_section_key_embeds_line_break_does_report_key_not_shape(
    tmp_path: Path,
):
    smuggled = "latency\ndirection: 999, gating: 0"
    config_path = write_config(tmp_path, {"metrics": {smuggled: {"gating": False}}})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    # The rejected value is an object; only its key is bad, so the message names
    # the escaped key instead of echoing the whole rejected object.
    assert (config_file, len(problems)) == (None, 1)
    assert "metrics" in problems[0]
    assert json.dumps(smuggled) in problems[0]
    assert json.dumps({smuggled: {"gating": False}}) not in problems[0]


# ---------------------------------------------------------------------------
# envs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variable", "value", "shown_variable"),
    [
        pytest.param("", "26", '""', id="empty-name"),
        pytest.param("NODE=VERSION", "26", "NODE=VERSION", id="equals-sign-in-name"),
        pytest.param("NODE\0VERSION", "26", "NODE\\u0000VERSION", id="nul-in-name"),
        pytest.param("NODE_VERSION", "2\x006", "NODE_VERSION", id="nul-in-value"),
    ],
)
def test_load_config_file_collecting_when_env_variable_unusable_does_report_its_location(
    tmp_path: Path, variable: str, value: str, shown_variable: str
):
    config_path = write_config(tmp_path, {"env": {"node26": {"vars": {variable: value}}}})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert "node26" in problems[0]
    assert shown_variable in problems[0]


@pytest.mark.parametrize(
    ("name", "shown_name"),
    [
        pytest.param("  ", '"  "', id="blank"),
        pytest.param("NODE_VERSION=26", "NODE_VERSION=26", id="equals-sign"),
    ],
)
def test_load_config_file_collecting_when_env_name_unusable_does_report_the_name(
    tmp_path: Path, name: str, shown_name: str
):
    config_path = write_config(tmp_path, {"env": {name: {"vars": {"NODE_OPTIONS": ""}}}})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert shown_name in problems[0]


def test_load_config_file_collecting_when_env_name_embeds_line_break_does_not_blame_an_equals_sign(
    tmp_path: Path,
):
    config_path = write_config(tmp_path, {"env": {"node\n26": {"vars": {"NODE_OPTIONS": ""}}}})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert "node\\n26" in problems[0]
    assert "=" not in problems[0]


def test_load_config_file_collecting_when_env_name_and_contents_invalid_does_report_contents_first(
    tmp_path: Path,
):
    config_path = write_config(tmp_path, {"env": {"node\n26": {"vars": {"NODE=VERSION": "26"}}}})

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert config_file is None
    assert "NODE=VERSION" in problems[0]


# ---------------------------------------------------------------------------
# validate_config_dict
# ---------------------------------------------------------------------------


def test_validate_config_dict_when_config_valid_does_not_raise():
    validate_config_dict({"bench": "npm run bench"})


@pytest.mark.parametrize(
    ("config", "first", "later"),
    [
        pytest.param(
            {"samples": "bad", "timeout_seconds": "bad", "filter": "npm run bench"},
            "samples",
            "timeout_seconds",
            id="schema",
        ),
        pytest.param(
            {"filter": "npm run bench", "primary": "geomean", "stop": {"target_value": 1.5}},
            "filter",
            "stop.target_value",
            id="loop-keys",
        ),
    ],
)
def test_validate_config_dict_when_several_problems_does_raise_the_first(
    config: dict[str, object], first: str, later: str
):
    with pytest.raises(GymratError) as exc_info:
        validate_config_dict(config)

    message = str(exc_info.value)
    assert (first in message, later in message) == (True, False)


# ---------------------------------------------------------------------------
# missing, unreadable and undecodable files
# ---------------------------------------------------------------------------


def _read_failure_reason(path: Path) -> str:
    # The OS and the codec word these failures themselves (a directory is refused
    # differently on Windows), so the expected reason comes from the running ones.
    try:
        path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return exc.strerror or str(exc)
    except ValueError as exc:
        return str(exc)
    pytest.fail(f"{path} read without error")


def _directory(tmp_path: Path) -> Path:
    return tmp_path


def _utf16_file(tmp_path: Path) -> Path:
    config_path = tmp_path / "gymrat.toml"
    config_path.write_bytes('bench = "hello"'.encode("utf-16"))
    return config_path


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_directory, id="path-is-a-directory"),
        pytest.param(_utf16_file, id="file-is-utf16"),
    ],
)
def test_load_config_file_collecting_when_file_cannot_be_read_does_report_path_and_reason(
    tmp_path: Path, arrange: Callable[[Path], Path]
):
    config_path = arrange(tmp_path)

    config_file, problems = load_config_file_collecting(config_path, required=False)

    assert (config_file, len(problems)) == (None, 1)
    assert str(config_path) in problems[0]
    assert problems[0].endswith(f": {_read_failure_reason(config_path)}")
