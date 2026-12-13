"""Behavioral tests for the payload helpers in :mod:`gymrat.adapters.payload_entry`."""

import json
import math
import sys

import pytest
from pydantic import BaseModel

from gymrat.adapters.contract import TIME_SUFFIX, AdapterError
from gymrat.adapters.mitata import mitata_adapter
from gymrat.adapters.payload_entry import (
    JsonArrayAdapter,
    NameWording,
    accepts_metric_prefix,
    error_tail,
    first_problem,
    is_finite_or_warn,
    named_subject,
    record_metric,
)
from gymrat.adapters.repset import repset_adapter
from gymrat.adapters.tinybench import tinybench_adapter
from gymrat.metric_name import EmptyPathSegmentError
from gymrat.utils import WarnSink, expected_got, phrase_for_error
from tests._validation import validation_error
from tests.adapters._inputs import (
    STEPPED_ADAPTER,
    VALID_BENCHMARK,
    VALID_RESULT,
    VALID_TASK,
    benchmark,
    build_repset_stdout,
    build_stdout,
    build_tinybench_stdout,
    repset_result,
    task,
)


def _copy_entry(
    entry: object, metrics: dict[str, float], _steps: dict[str, float], _warn: WarnSink
) -> None:
    if isinstance(entry, dict):
        metrics.update(entry)


_FIRST = JsonArrayAdapter(
    name="items", key="items", last=False, extract=_copy_entry, empty_msg="No items yielded"
)
_LAST = JsonArrayAdapter(
    name="items", key="items", last=True, extract=_copy_entry, empty_msg="No items yielded"
)

_WORDING = NameWording(
    skipped="entry",
    label="Entry name",
    origin='"origin"',
    hash_note=" (hash note)",
    terminator_note=" (terminator note)",
)


def _payload(*entries: object) -> str:
    return json.dumps({"items": list(entries)})


_OVERSIZED_INT = "1" * (sys.get_int_max_str_digits() + 1)


# ---------------------------------------------------------------------------
# error_tail
# ---------------------------------------------------------------------------


def test_error_tail_when_string_holds_a_line_terminator_does_escape_only_the_terminator():
    tail = error_tail('naïve "x"\nboom')

    assert tail == r' (naïve "x"\nboom)'


def test_error_tail_when_value_is_not_a_string_does_render_it_as_json():
    tail = error_tail({"code": 7})

    assert tail == ' ({"code": 7})'


@pytest.mark.parametrize(
    "error",
    [
        pytest.param("", id="empty-string"),
        pytest.param({}, id="empty-object"),
        pytest.param(None, id="none"),
    ],
)
def test_error_tail_when_error_carries_no_detail_does_add_nothing(error: object):
    tail = error_tail(error)

    assert tail == ""


# ---------------------------------------------------------------------------
# record_metric
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("recorded", "warned"),
    [
        pytest.param("total_ms", True, id="name-already-recorded"),
        pytest.param("alloc_bytes", False, id="name-new"),
    ],
)
def test_record_metric_when_name_new_or_already_recorded_does_keep_the_reading_warning_only_on_a_collision(
    recorded: str, warned: bool
):
    metrics = {recorded: 1.0}
    warnings: list[str] = []

    record_metric(metrics, "total_ms", 2.0, warnings.append, "rename the runs")

    assert metrics["total_ms"] == 2.0
    assert [("total_ms" in w, "rename the runs" in w) for w in warnings] == (
        [(True, True)] if warned else []
    )


# ---------------------------------------------------------------------------
# named_subject
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param({"alias": "line\u2028break"}, 'benchmark "line\\u2028break"', id="string"),
        pytest.param({"alias": 3}, "benchmark", id="not-a-string"),
        pytest.param(None, "benchmark", id="not-an-object"),
    ],
)
def test_named_subject_when_entry_varies_does_name_it_only_by_a_string_field(
    entry: object, expected: str
):
    assert named_subject("benchmark", entry, "alias") == expected


# ---------------------------------------------------------------------------
# is_finite_or_warn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "finite"),
    [
        pytest.param(1.5, True, id="finite"),
        pytest.param(math.inf, False, id="infinity"),
        pytest.param(10**400, False, id="integer-overflows-float"),
    ],
)
def test_is_finite_or_warn_when_reading_finite_or_not_does_warn_only_when_not_finite(
    value: float, finite: bool
):
    warnings: list[str] = []

    result = is_finite_or_warn(value, warnings.append, "run", "stats.p50")

    assert result is finite
    assert ["stats.p50" in w for w in warnings] == ([] if finite else [True])


# ---------------------------------------------------------------------------
# first_problem
# ---------------------------------------------------------------------------


class _Task(BaseModel):
    name: str


def _phrase_of(value: object) -> str:
    """The phrase ``phrase_for_error`` gives the first error validating ``value`` as a task."""
    return phrase_for_error(validation_error(_Task, value).errors()[0])


@pytest.mark.parametrize(
    ("value", "prefix", "expected"),
    [
        pytest.param({}, (), " with missing name", id="missing-key"),
        pytest.param(
            {"name": 1},
            (),
            f" with invalid name: {expected_got(_phrase_of({'name': 1}), 1)}",
            id="invalid-key",
        ),
        pytest.param(None, (), f": {expected_got(_phrase_of(None), None)}", id="invalid-root"),
        pytest.param({}, ("result",), " with missing result.name", id="prefixed"),
    ],
)
def test_first_problem_when_validation_fails_does_phrase_the_first_error_as_a_tail(
    value: object, prefix: tuple[str, ...], expected: str
):
    error = validation_error(_Task, value)

    tail = first_problem(error, prefix)

    assert tail == expected


# ---------------------------------------------------------------------------
# non-finite numbers in a payload
# ---------------------------------------------------------------------------

_VALID_TIME = f"valid{TIME_SUFFIX}"


@pytest.mark.parametrize(
    ("adapter", "stdout", "key", "expected"),
    [
        pytest.param(
            mitata_adapter,
            build_stdout([benchmark("bad", p50=math.inf), VALID_BENCHMARK]),
            "stats.p50",
            {_VALID_TIME: 1},
            id="mitata-time",
        ),
        pytest.param(
            mitata_adapter,
            build_stdout([benchmark("bad", stats={"p50": 42, "heap": {"avg": math.inf}})]),
            "heap.avg",
            {f"bad{TIME_SUFFIX}": 42},
            id="mitata-memory",
        ),
        pytest.param(
            repset_adapter,
            build_repset_stdout([repset_result("bad", median=math.inf), VALID_RESULT]),
            "time.median",
            {f"node/{_VALID_TIME}": 1000},
            id="repset-time",
        ),
        pytest.param(
            repset_adapter,
            build_repset_stdout([repset_result("bad", median=30, memory=math.inf)]),
            "memory.median",
            {f"node/bad{TIME_SUFFIX}": 30},
            id="repset-memory",
        ),
        pytest.param(
            repset_adapter,
            build_repset_stdout([repset_result("bad", median=30, resolution=math.inf)]),
            "time.resolution",
            {f"node/bad{TIME_SUFFIX}": 30},
            id="repset-resolution",
        ),
        pytest.param(
            tinybench_adapter,
            build_tinybench_stdout([task("bad", p50=math.inf), VALID_TASK]),
            "latency.p50",
            {_VALID_TIME: 500_000},
            id="tinybench-time",
        ),
    ],
)
def test_parse_when_payload_number_is_infinite_does_skip_its_metric_expecting_a_number(
    adapter: JsonArrayAdapter, stdout: str, key: str, expected: dict[str, float]
):
    warnings: list[str] = []

    result = adapter.parse(stdout, warnings.append).metrics

    assert result == expected
    assert len(warnings) == 1
    assert f"{key}: {expected_got('a number', math.inf)}" in warnings[0]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(math.nan, id="nan"),
        pytest.param(10**400, id="integer-overflows-float"),
    ],
)
def test_parse_when_payload_number_is_nan_or_past_float_range_does_skip_its_metric_expecting_a_number(
    value: float,
):
    stdout = build_stdout([benchmark("bad", p50=value), VALID_BENCHMARK])
    warnings: list[str] = []

    result = mitata_adapter.parse(stdout, warnings.append).metrics

    assert result == {_VALID_TIME: 1}
    assert len(warnings) == 1
    assert f"stats.p50: {expected_got('a number', value)}" in warnings[0]


# ---------------------------------------------------------------------------
# locating the payload in stdout
# ---------------------------------------------------------------------------

_PAYLOAD = _payload({"a": 1})


def test_parse_when_key_holds_no_list_does_skip_that_object():
    stdout = f"{json.dumps({'items': 'done'})}\n{_PAYLOAD}"

    assert _FIRST.parse(stdout).metrics == {"a": 1}


@pytest.mark.parametrize(
    ("adapter", "expected"),
    [
        pytest.param(_FIRST, {"first": 1}, id="first"),
        pytest.param(_LAST, {"second": 2}, id="last"),
    ],
)
def test_parse_when_several_objects_carry_the_key_does_pick_by_last_flag(
    adapter: JsonArrayAdapter, expected: dict[str, float]
):
    stdout = f"{_payload({'first': 1})}\n{_payload({'second': 2})}"

    assert adapter.parse(stdout).metrics == expected


# ---------------------------------------------------------------------------
# per-metric steps
# ---------------------------------------------------------------------------


def test_parse_when_extractor_states_steps_does_return_them_for_those_metrics_only():
    stdout = _payload(
        {"metrics": {"a": 1}, "steps": {"a": 0.5}},
        {"metrics": {"b": 2}, "steps": {}},
    )

    parsed = STEPPED_ADAPTER.parse(stdout)

    assert (parsed.metrics, parsed.steps) == ({"a": 1, "b": 2}, {"a": 0.5})


# ---------------------------------------------------------------------------
# payload check
# ---------------------------------------------------------------------------


def test_parse_when_check_given_does_hand_it_the_winning_payload_and_array():
    checked: list[tuple[dict[str, object], list[object]]] = []

    def check(payload: dict[str, object], array: list[object], _warn: WarnSink) -> None:
        checked.append((payload, array))

    adapter = JsonArrayAdapter(
        name="items",
        key="items",
        last=True,
        extract=_copy_entry,
        empty_msg="No items yielded",
        check=check,
    )
    stdout = f"{_payload({'first': 1})}\n{_payload({'second': 2})}"

    adapter.parse(stdout)

    assert checked == [({"items": [{"second": 2}]}, [{"second": 2}])]


# ---------------------------------------------------------------------------
# decode failures
# ---------------------------------------------------------------------------


def test_parse_when_truncated_json_has_nested_object_does_report_decode_failure():
    # Truncated outer JSON — raw_decode at position 0 fails. The inner
    # {"name":"encode"} is valid JSON but carries no "items" key. The adapter
    # should prefer the decode failure (explaining WHY the real payload could not
    # parse) over the generic "JSON missing items array".
    truncated = '{"items":[{"name":"encode"}],"extra":'
    with pytest.raises(json.JSONDecodeError) as decode_info:
        json.JSONDecoder().raw_decode(truncated)

    with pytest.raises(AdapterError) as exc_info:
        _FIRST.parse(truncated)

    assert str(decode_info.value) in str(exc_info.value)


def test_parse_when_decoy_holds_oversized_integer_does_skip_it():
    stdout = f'{{"count": {_OVERSIZED_INT}}}\n{_PAYLOAD}'

    assert _FIRST.parse(stdout).metrics == {"a": 1}


def test_parse_when_pathological_nesting_does_raise_adapter_error_not_recursion_error():
    # A bare run of ``{`` is refused at the first key without descending, so the
    # depth comes from arrays under one key; one ``{`` keeps it to one attempt.
    stdout = '{"a":' + "[" * 500_000

    with pytest.raises(AdapterError, match="Exceeded maximum recursion"):
        _FIRST.parse(stdout)


def test_parse_when_several_candidates_fail_does_report_the_first_failure():
    long_bad = '{"padding":"' + ("x" * 100) + '","bad":@}'
    stdout = f"{long_bad} noise {{!}}"
    with pytest.raises(json.JSONDecodeError) as decode_info:
        json.JSONDecoder().raw_decode(long_bad)

    with pytest.raises(AdapterError) as exc_info:
        _FIRST.parse(stdout)

    assert str(decode_info.value) in str(exc_info.value)


# ---------------------------------------------------------------------------
# no usable payload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        pytest.param("not valid json at all", r"^No JSON object found", id="no-json-object"),
        pytest.param(json.dumps({"something": "else"}), r"missing items array", id="key-missing"),
        pytest.param(_payload(), r"^items array is empty", id="array-empty"),
        pytest.param(_payload("not-an-object"), r"^No items yielded$", id="no-entry-yields"),
    ],
)
def test_parse_when_stdout_has_no_usable_payload_does_raise_adapter_error(
    stdout: str, message: str
):
    with pytest.raises(AdapterError, match=message):
        _FIRST.parse(stdout)


# ---------------------------------------------------------------------------
# accepts_metric_prefix
# ---------------------------------------------------------------------------


def test_accepts_metric_prefix_when_prefix_is_clean_does_accept_without_warning():
    warnings: list[str] = []

    accepted = accepts_metric_prefix("a/b", warnings.append, _WORDING)

    assert (accepted, warnings) == (True, [])


def test_accepts_metric_prefix_when_prefix_contains_hash_does_raise_on_one_line():
    # The line terminator proves the '#' check runs first and escapes the prefix.
    prefix = "a#b\u2028c"
    warnings: list[str] = []

    with pytest.raises(AdapterError) as exc_info:
        accepts_metric_prefix(prefix, warnings.append, _WORDING)

    message = str(exc_info.value)
    assert message.startswith(f"{_WORDING.label} {json.dumps(prefix)}")
    assert message.endswith(_WORDING.hash_note)


@pytest.mark.parametrize(
    ("prefix", "inserted"),
    [
        pytest.param("a\u2028b", ('"origin" (terminator note)',), id="line-terminator"),
        pytest.param("a//b", ('"a//b"', EmptyPathSegmentError.flaw), id="empty-path-segment"),
    ],
)
def test_accepts_metric_prefix_when_prefix_unusable_does_reject_with_one_warning(
    prefix: str, inserted: tuple[str, ...]
):
    warnings: list[str] = []

    accepted = accepts_metric_prefix(prefix, warnings.append, _WORDING)

    assert (accepted, len(warnings)) == (False, 1)
    assert all(part in warnings[0] for part in inserted)
