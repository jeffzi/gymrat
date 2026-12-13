"""Behavioral tests for the generic helpers in :mod:`gymrat.utils`."""

import datetime as dt
import errno
import io
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import override

import pytest
from pydantic import TypeAdapter

from gymrat.config import MAX_SAFE_INTEGER
from gymrat.utils import (
    ENDPOINT_ENV,
    LINE_TERMINATORS,
    TRACES_ENDPOINT_ENV,
    NonFiniteNumberError,
    Number,
    SamplingEta,
    abbreviate_home,
    balanced_counts_around,
    balancing_cycle,
    collapse_whitespace,
    color_from_env,
    env_with,
    error_message,
    expected_got,
    fan_out,
    finite_or_none,
    first_line,
    format_duration,
    fraction_of_median,
    is_balanced,
    is_broken_pipe,
    is_positive_integer,
    is_tty,
    limit_output,
    loads_strict_json,
    median,
    medians_by_name,
    os_error_reason,
    otlp_traces_url,
    parse_bounded_positive_int,
    pluralize,
    point_stream_at_devnull,
    stderr_text_of,
    stream_color_from_env,
    warn_to_stderr,
)
from tests._streams import FakeStream

LIMIT_BYTES = 8192


def _error_with(message: str, **streams: str | bytes) -> Exception:
    """Build a plain exception carrying the given ``stdout``/``stderr`` attributes."""
    error = Exception(message)
    for name, value in streams.items():
        setattr(error, name, value)
    return error


# ---------------------------------------------------------------------------
# finite_or_none
# ---------------------------------------------------------------------------


def test_finite_or_none_when_value_is_finite_does_return_it_unchanged():
    assert finite_or_none(0.0) == 0.0


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(math.nan, id="not-a-number"),
        pytest.param(math.inf, id="positive-infinity"),
    ],
)
def test_finite_or_none_when_value_is_not_finite_does_return_none(value: float):
    assert finite_or_none(value) is None


# ---------------------------------------------------------------------------
# sample balance: balancing_cycle, is_balanced, balanced_counts_around
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        pytest.param(1, 1, id="one-target"),
        pytest.param(4, 4, id="even"),
        pytest.param(3, 6, id="odd"),
    ],
)
def test_balancing_cycle_when_given_a_target_count_does_return_its_cycle_length(
    targets: int, expected: int
):
    result = balancing_cycle(targets)

    assert result == expected


@pytest.mark.parametrize(
    ("samples", "targets", "expected"),
    [
        pytest.param(12, 3, True, id="multiple-of-the-cycle"),
        pytest.param(9, 3, False, id="multiple-of-n-but-not-2n"),
        pytest.param(0, 2, False, id="zero"),
    ],
)
def test_is_balanced_when_given_a_sample_count_does_require_a_positive_multiple_of_the_cycle(
    samples: int, targets: int, expected: bool
):
    result = is_balanced(samples, targets)

    assert result is expected


@pytest.mark.parametrize(
    ("samples", "targets", "expected"),
    [
        pytest.param(10, 3, (6, 12), id="both-sides"),
        pytest.param(4, 3, (6,), id="below-would-be-zero"),
    ],
)
def test_balanced_counts_around_when_count_is_unbalanced_does_return_the_nearest_valid_counts(
    samples: int, targets: int, expected: tuple[int, ...]
):
    result = balanced_counts_around(samples, targets)

    assert result == expected


# ---------------------------------------------------------------------------
# fraction_of_median
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("numerator", "median", "expected"),
    [
        pytest.param(5.0, -20.0, 25.0, id="scaled-by-the-median-magnitude"),
        pytest.param(1.0, 0.0, None, id="median-zero"),
        pytest.param(1.0, 5e-324, None, id="fraction-overflows"),
    ],
)
def test_fraction_of_median_when_given_a_median_does_scale_the_fraction_or_report_none(
    numerator: float, median: float, expected: float | None
):
    fraction = fraction_of_median(numerator, median, scale=100)

    assert fraction == expected


# ---------------------------------------------------------------------------
# expected_got
# ---------------------------------------------------------------------------

# An integer whose decimal form has more digits than the interpreter converts.
HUGE_INTEGER = 1 << 20_000


@pytest.mark.parametrize(
    ("value", "rendered"),
    [
        pytest.param(True, "true", id="boolean"),
    ],
)
def test_expected_got_when_value_is_json_encodable_does_render_it_as_json(
    value: object, rendered: str
):
    result = expected_got("a string", value)

    assert result.endswith(rendered)


def test_expected_got_when_value_is_not_json_encodable_does_render_its_repr():
    result = expected_got("an integer", dt.date(1979, 5, 27))

    assert "an integer" in result
    assert result.endswith("datetime.date(1979, 5, 27)")


@pytest.mark.parametrize(
    ("value", "rendered"),
    [
        pytest.param(HUGE_INTEGER, "a 20001-bit integer", id="integer"),
        pytest.param([HUGE_INTEGER], "a list too large to display", id="list-holding-it"),
    ],
)
def test_expected_got_when_integer_exceeds_digit_limit_does_render_a_bounded_description(
    value: object, rendered: str
):
    result = expected_got("a number at or below 5", value)

    assert result.endswith(rendered)


# ---------------------------------------------------------------------------
# abbreviate_home
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        pytest.param(".", "~", id="home-itself"),
        pytest.param("work/repo", "~/work/repo", id="under-home"),
    ],
)
def test_abbreviate_home_when_path_under_home_does_use_a_tilde(
    relative: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert abbreviate_home(str(tmp_path / relative)) == expected


def test_abbreviate_home_when_path_outside_home_does_return_it_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    outside = str(tmp_path / "elsewhere" / "repo")

    assert abbreviate_home(outside) == outside


def test_abbreviate_home_when_home_cannot_be_found_does_return_path_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    def no_home() -> Path:
        msg = "Could not determine home directory."
        raise RuntimeError(msg)

    monkeypatch.setattr(Path, "home", no_home)

    assert abbreviate_home("/srv/repo") == "/srv/repo"


class _WindowsPath(PureWindowsPath):
    """A Windows-flavoured path whose home is a fixed user directory."""

    @classmethod
    def home(cls) -> "_WindowsPath":
        """The fixed home directory every host sees."""
        return cls(r"C:\Users\ada")


def test_abbreviate_home_when_windows_path_under_home_does_use_forward_slashes(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("gymrat.utils.Path", _WindowsPath)

    assert abbreviate_home(r"C:\Users\ada\work\repo") == "~/work/repo"


# ---------------------------------------------------------------------------
# pluralize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "noun", "expected"),
    [
        pytest.param(1, "metric", "1 metric", id="one"),
        pytest.param(0, "file", "0 files", id="zero"),
    ],
)
def test_pluralize_when_count_varies_does_add_s_unless_the_count_is_one(
    count: int, noun: str, expected: str
):
    assert pluralize(count, noun) == expected


# ---------------------------------------------------------------------------
# warn_to_stderr
# ---------------------------------------------------------------------------


def test_warn_to_stderr_when_called_does_write_message_with_newline_to_stderr(
    capsys: pytest.CaptureFixture[str],
):
    warn_to_stderr("hello")

    captured = capsys.readouterr()
    assert captured.err == "hello\n"


# ---------------------------------------------------------------------------
# os_error_reason
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            OSError(errno.EACCES, "Permission denied", "/tmp/session.jsonl"),
            "Permission denied",
            id="os-error-with-strerror",
        ),
        pytest.param(OSError("disk full"), "disk full", id="os-error-with-bare-message"),
    ],
)
def test_os_error_reason_when_error_varies_does_prefer_strerror_over_the_message(
    error: OSError, expected: str
):
    assert os_error_reason(error) == expected


# ---------------------------------------------------------------------------
# error_message
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "paths"),
    [
        pytest.param(
            PermissionError(errno.EACCES, "Permission denied", r"C:\Users\me\lock.json"),
            [r"C:\Users\me\lock.json"],
            id="one-path",
        ),
        pytest.param(
            PermissionError(errno.EACCES, "Permission denied", r"C:\a\x.tmp", None, r"C:\a\x"),
            [r"C:\a\x.tmp", r"C:\a\x"],
            id="two-paths",
        ),
    ],
)
def test_error_message_when_os_error_names_paths_does_write_them_as_given(
    error: OSError, paths: list[str]
):
    message = error_message(error)

    assert "Permission denied" in message
    assert [path for path in paths if path not in message] == []


def test_error_message_when_error_names_no_path_does_return_its_message():
    error = RuntimeError("boom")

    assert error_message(error) == "boom"


# ---------------------------------------------------------------------------
# fan_out
# ---------------------------------------------------------------------------


class _Event:
    """A distinct object whose identity the subscribers can check."""


def _raise_boom(_: _Event) -> None:
    msg = "boom"
    raise RuntimeError(msg)


def test_fan_out_when_called_does_dispatch_to_subscribers_in_order():
    calls: list[str] = []
    errors: list[Exception] = []

    def first(_event: _Event) -> None:
        calls.append("first")

    def second(_event: _Event) -> None:
        calls.append("second")

    dispatch = fan_out([first, second], errors.append)

    dispatch(_Event())

    assert calls == ["first", "second"]


def test_fan_out_when_subscriber_raises_does_report_the_error():
    errors: list[Exception] = []
    dispatch = fan_out([_raise_boom], errors.append)

    dispatch(_Event())

    assert [type(error) for error in errors] == [RuntimeError]


def test_fan_out_when_subscriber_raises_does_still_call_later_subscribers():
    received: list[_Event] = []
    dispatch = fan_out([_raise_boom, received.append], lambda _error: None)
    event = _Event()

    dispatch(event)

    assert received == [event]


# ---------------------------------------------------------------------------
# SamplingEta
# ---------------------------------------------------------------------------


def test_sampling_eta_advanced_when_called_does_return_an_accumulated_copy() -> None:
    eta = SamplingEta(total=4)

    advanced = eta.advanced(100.0).advanced(300.0)

    assert (advanced.completed, advanced.total_time_ms) == (2, 400.0)


@pytest.mark.parametrize(
    ("completed", "total_time_ms", "total", "expected"),
    [
        pytest.param(0, 0.0, 5, None, id="no-finished-pass"),
        pytest.param(2, 300.0, 5, 450.0, id="average-times-remaining"),
        pytest.param(5, 500.0, 5, None, id="nothing-remaining"),
        pytest.param(6, 600.0, 5, None, id="completed-past-total"),
    ],
)
def test_sampling_eta_eta_ms_when_given_state_does_project_the_average_over_remaining_passes_or_none(
    completed: int, total_time_ms: float, total: int, expected: float | None
) -> None:
    eta = SamplingEta(completed=completed, total_time_ms=total_time_ms, total=total)

    assert eta.eta_ms == expected


# ---------------------------------------------------------------------------
# format_duration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        pytest.param(59_999, "59s", id="floors-below-a-minute"),
        pytest.param(60_000, "1m 0s", id="keeps-zero-seconds"),
        pytest.param(3_900_000, "1h 05m", id="pads-minutes-in-hour-tier"),
        pytest.param(-1, "0s", id="negative-renders-zero"),
    ],
)
def test_format_duration_when_given_milliseconds_does_floor_to_two_tiers_keeping_a_zero_remainder(
    ms: float, expected: str
) -> None:
    assert format_duration(ms) == expected


# ---------------------------------------------------------------------------
# limit_output
# ---------------------------------------------------------------------------


_HUNDRED_A_LINE = "a" * 100 + "\n"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "a short line\nand another\n", "a short line\nand another\n", id="within-budget"
        ),
        pytest.param(
            _HUNDRED_A_LINE * 200,
            (_HUNDRED_A_LINE * (LIMIT_BYTES // len(_HUNDRED_A_LINE))).removesuffix("\n"),
            id="multi-line-overrun-cuts-at-the-last-whole-line",
        ),
        pytest.param("a" * 9000, "a" * LIMIT_BYTES, id="single-long-line-cuts-at-a-char"),
        pytest.param(
            "\n" + "a" * 9000,
            "\n" + "a" * (LIMIT_BYTES - 1),
            id="only-newline-at-byte-zero-cuts-at-a-char",
        ),
        pytest.param(
            "\N{EURO SIGN}" * 3000,
            "\N{EURO SIGN}" * (LIMIT_BYTES // 3),
            id="cut-inside-a-multi-byte-char-drops-it",
        ),
    ],
)
def test_limit_output_when_given_text_does_keep_it_within_the_byte_budget(
    text: str, expected: str
) -> None:
    result = limit_output(text)

    assert result == expected


# ---------------------------------------------------------------------------
# stderr_text_of
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            subprocess.CalledProcessError(1, ["git"], stderr=b"fatal: bad thing\n"),
            "fatal: bad thing",
            id="stderr-bytes-over-message",
        ),
        pytest.param(ValueError("plain message"), "plain message", id="stderr-absent"),
        pytest.param(
            subprocess.CalledProcessError(
                1, ["git", "commit"], output="hook rejected the commit\n", stderr=""
            ),
            "hook rejected the commit",
            id="blank-stderr-falls-back-to-stdout-str",
        ),
        pytest.param(
            subprocess.CalledProcessError(
                1, ["git", "commit"], output="on stdout", stderr="on stderr\n"
            ),
            "on stderr",
            id="both-non-blank-prefers-stderr",
        ),
        pytest.param(
            _error_with("real message", stdout="  \n\t", stderr=""),
            "real message",
            id="both-blank-falls-back-to-message",
        ),
    ],
)
def test_stderr_text_of_when_streams_vary_does_prefer_stderr_then_stdout_then_message(
    error: Exception, expected: str
):
    assert stderr_text_of(error) == expected


# ---------------------------------------------------------------------------
# color_from_env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("force_color", "no_color", "expected"),
    [
        pytest.param(None, None, None, id="neither-defers"),
        pytest.param(None, "", False, id="no-color-empty-still-present"),
        pytest.param("1", "1", True, id="force-color-beats-no-color"),
        pytest.param("", None, False, id="force-color-empty"),
        pytest.param("FALSE", None, False, id="force-color-false-uppercase"),
    ],
)
def test_color_from_env_when_variables_vary_does_apply_the_shared_precedence(
    color_env: Callable[[str | None, str | None], None],
    force_color: str | None,
    no_color: str | None,
    expected: bool | None,
):
    color_env(force_color, no_color)

    assert color_from_env() is expected


# ---------------------------------------------------------------------------
# is_tty
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        pytest.param(FakeStream(tty=True), True, id="tty"),
        pytest.param(FakeStream(tty=False), False, id="non-tty"),
        pytest.param(object(), False, id="no-isatty"),
    ],
)
def test_is_tty_when_called_does_reflect_the_streams_isatty(stream: object, expected: bool):
    assert is_tty(stream) is expected


# ---------------------------------------------------------------------------
# stream_color_from_env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("force_color", "no_color", "tty", "expected"),
    [
        pytest.param(None, None, True, True, id="tty-alone"),
        pytest.param(None, None, False, False, id="redirect-alone"),
        pytest.param("1", None, False, True, id="force-color-on-a-redirect"),
        pytest.param("0", None, True, False, id="force-color-zero-on-a-tty"),
    ],
)
def test_stream_color_from_env_when_environment_and_tty_vary_does_let_the_environment_win(
    color_env: Callable[[str | None, str | None], None],
    force_color: str | None,
    no_color: str | None,
    tty: bool,
    expected: bool,
):
    color_env(force_color, no_color)

    assert stream_color_from_env(FakeStream(tty=tty)) is expected


# ---------------------------------------------------------------------------
# otlp_traces_url
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("endpoint", "environment", "expected"),
    [
        pytest.param(
            "http://given:4318",
            {TRACES_ENDPOINT_ENV: "http://traces/v1", ENDPOINT_ENV: "http://base:4318"},
            "http://given:4318/v1/traces",
            id="explicit-endpoint-over-traces-variable",
        ),
        pytest.param(
            None,
            {TRACES_ENDPOINT_ENV: "http://traces/custom", ENDPOINT_ENV: "http://base:4318"},
            "http://traces/custom",
            id="traces-variable-over-base",
        ),
        pytest.param(
            None,
            {ENDPOINT_ENV: "http://base:4318"},
            "http://base:4318/v1/traces",
            id="base-joined-with-the-path",
        ),
        pytest.param(
            None,
            {ENDPOINT_ENV: "http://base:4318/"},
            "http://base:4318/v1/traces",
            id="trailing-slash-base",
        ),
        pytest.param(None, {}, None, id="unset"),
        pytest.param(
            "  http://given:4318\n",
            {},
            "http://given:4318/v1/traces",
            id="padded-explicit-endpoint",
        ),
        pytest.param(
            "  \t",
            {ENDPOINT_ENV: "http://base:4318"},
            None,
            id="blank-explicit-endpoint-reads-no-variable",
        ),
        pytest.param(
            None,
            {TRACES_ENDPOINT_ENV: "  http://traces/custom\n"},
            "http://traces/custom",
            id="padded-traces-variable",
        ),
        pytest.param(
            None,
            {TRACES_ENDPOINT_ENV: "  \t", ENDPOINT_ENV: "http://base:4318"},
            "http://base:4318/v1/traces",
            id="blank-traces-variable-falls-back-to-base",
        ),
    ],
)
def test_otlp_traces_url_when_endpoints_vary_does_follow_the_exporter_precedence(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str | None,
    environment: dict[str, str],
    expected: str | None,
):
    monkeypatch.delenv(TRACES_ENDPOINT_ENV, raising=False)
    monkeypatch.delenv(ENDPOINT_ENV, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    url = otlp_traces_url(endpoint)

    assert url == expected


# ---------------------------------------------------------------------------
# loads_strict_json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "literal"),
    [
        pytest.param('{"a":NaN}', "NaN", id="nan-literal"),
        pytest.param('{"a":1e999}', "1e999", id="overflowing-literal"),
    ],
)
def test_loads_strict_json_when_a_number_is_not_finite_does_raise_naming_the_literal(
    line: str, literal: str
):
    with pytest.raises(NonFiniteNumberError) as excinfo:
        loads_strict_json(line)

    assert literal in str(excinfo.value)


def test_loads_strict_json_when_numbers_finite_does_decode_them_unchanged():
    decoded = loads_strict_json('{"a":1.5}')

    assert decoded == {"a": 1.5}


# ---------------------------------------------------------------------------
# median
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([1.7e308, 1.7e308], 1.7e308, id="pair-near-float-max"),
        pytest.param([-1.7e308, 1.7e308], 0.0, id="pair-spanning-float-range"),
    ],
)
def test_median_when_middle_pair_sum_overflows_does_return_a_finite_midpoint(
    values: list[float], expected: float
):
    result = median(values)

    assert result == expected


# ---------------------------------------------------------------------------
# medians_by_name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rounds", "expected"),
    [
        pytest.param(
            ({"total_ms": 100, "alloc_bytes": 40}, {"total_ms": 300}),
            {"total_ms": 200, "alloc_bytes": 40},
            id="even-count",
        ),
        pytest.param(
            ({"total_ms": 300, "alloc_bytes": 40}, {"total_ms": 100}, {"total_ms": 200}),
            {"total_ms": 200, "alloc_bytes": 40},
            id="odd-count",
        ),
    ],
)
def test_medians_by_name_when_a_round_omits_a_metric_does_median_only_the_rounds_that_report_it(
    rounds: tuple[dict[str, float], ...], expected: dict[str, float]
):
    medians = medians_by_name(rounds)

    assert medians == expected


# ---------------------------------------------------------------------------
# first_line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("first\nsecond\nthird", "first", id="line-feed-ends-the-line"),
        pytest.param("first\u2028second", "first\u2028second", id="line-separator-does-not"),
    ],
)
def test_first_line_when_text_has_several_lines_does_return_the_text_before_the_first_newline(
    text: str, expected: str
):
    assert first_line(text) == expected


# ---------------------------------------------------------------------------
# collapse_whitespace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("fatal:\tnot\r\na\n\nrepo", "fatal: not a repo", id="tab-crlf-and-blank-line"),
    ],
)
def test_collapse_whitespace_when_text_has_whitespace_runs_does_join_words_with_one_space(
    text: str, expected: str
):
    collapsed = collapse_whitespace(text)

    assert collapsed == expected


# ---------------------------------------------------------------------------
# Number
# ---------------------------------------------------------------------------


def test_number_when_validating_an_integer_does_keep_it_an_integer():
    validated = TypeAdapter(Number).validate_python(42)

    assert (validated, type(validated)) == (42, int)


# ---------------------------------------------------------------------------
# is_positive_integer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("+5", id="plus-sign"),
        pytest.param("\N{ARABIC-INDIC DIGIT FIVE}", id="non-ascii-digit"),
        pytest.param("0", id="zero"),
    ],
)
def test_is_positive_integer_when_not_bare_positive_digits_does_reject(raw: str):
    accepted = is_positive_integer(raw)

    assert accepted is False


# ---------------------------------------------------------------------------
# parse_bounded_positive_int
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "maximum", "expected"),
    [
        pytest.param("1" * 4301, MAX_SAFE_INTEGER, None, id="past-int-conversion-limit"),
        pytest.param("10", 10, 10, id="ceiling"),
        pytest.param("007", 10, 7, id="leading-zeros"),
    ],
)
def test_parse_bounded_positive_int_when_digits_given_does_return_the_value_within_the_ceiling(
    raw: str, maximum: int, expected: int | None
):
    parsed = parse_bounded_positive_int(raw, maximum)

    assert parsed == expected


# ---------------------------------------------------------------------------
# LINE_TERMINATORS
# ---------------------------------------------------------------------------


def test_line_terminators_when_scanning_every_code_point_does_match_exactly_splitlines_breaks():
    code_points = [chr(code) for code in range(sys.maxunicode + 1)]

    matched = {char for char in code_points if LINE_TERMINATORS.search(char)}

    assert matched == {char for char in code_points if len(f"a{char}b".splitlines()) == 2}


# ---------------------------------------------------------------------------
# is_broken_pipe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "platform", "expected"),
    [
        pytest.param(BrokenPipeError(), "linux", True, id="posix-broken-pipe"),
        pytest.param(OSError(errno.EINVAL, "Invalid argument"), "win32", True, id="windows-einval"),
        pytest.param(OSError(errno.EINVAL, "Invalid argument"), "linux", False, id="posix-einval"),
        pytest.param(OSError(errno.EACCES, "Access denied"), "win32", False, id="windows-eacces"),
        pytest.param(ValueError("banana"), "win32", False, id="not-an-os-error"),
    ],
)
def test_is_broken_pipe_when_platform_and_error_vary_does_recognize_the_closed_pipe_error(
    monkeypatch: pytest.MonkeyPatch, error: BaseException, platform: str, expected: bool
):
    monkeypatch.setattr("sys.platform", platform)

    assert is_broken_pipe(error) is expected


# ---------------------------------------------------------------------------
# env_with
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        pytest.param("win32", ["own"], id="windows-replaces-it"),
        pytest.param("linux", ["inherited", "own"], id="posix-keeps-both"),
    ],
)
def test_env_with_when_variable_differs_from_an_inherited_one_by_case_does_follow_the_platform(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected: list[str]
):
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setenv("SETUP_MODE", "inherited")

    environment = env_with({"Setup_Mode": "own"})

    values = [value for name, value in environment.items() if name.upper() == "SETUP_MODE"]
    assert values == expected


# ---------------------------------------------------------------------------
# point_stream_at_devnull
# ---------------------------------------------------------------------------


class _BadDescriptorStream(io.StringIO):
    """A stream whose descriptor is invalid, so redirecting it fails."""

    @override
    def fileno(self) -> int:
        return -1


def _open_descriptors() -> set[str]:
    """Snapshot this process's open descriptors from ``/dev/fd``, to compare for leaks."""
    return {entry.name for entry in Path("/dev/fd").iterdir()}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor semantics")
def test_point_stream_at_devnull_when_redirected_does_point_descriptor_at_devnull_leaking_none(
    tmp_path: Path,
):
    with (tmp_path / "out.txt").open("w") as stream:
        before = _open_descriptors()

        point_stream_at_devnull(stream)

        assert os.path.samestat(os.fstat(stream.fileno()), Path(os.devnull).stat())
        assert _open_descriptors() == before


def test_point_stream_at_devnull_when_stream_has_no_descriptor_does_return_without_raising():
    stream = io.StringIO()

    point_stream_at_devnull(stream)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor semantics")
def test_point_stream_at_devnull_when_redirect_fails_does_raise_leaking_no_descriptor():
    before = _open_descriptors()

    with pytest.raises(OSError, match=os.strerror(errno.EBADF)) as caught:
        point_stream_at_devnull(_BadDescriptorStream())

    assert caught.value.errno == errno.EBADF
    assert _open_descriptors() == before
