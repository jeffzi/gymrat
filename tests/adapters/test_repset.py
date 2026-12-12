import json
from typing import Any

import pytest

from gymrat.adapters.contract import MEMORY_SUFFIX, TIME_SUFFIX, AdapterError
from gymrat.adapters.repset import repset_adapter
from tests.adapters._inputs import VALID_RESULT, build_repset_stdout, repset_result

_VALID_METRICS = {f"node/valid{TIME_SUFFIX}": 1000}


def _without(entry: dict[str, Any], key: str) -> dict[str, Any]:
    return {name: value for name, value in entry.items() if name != key}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_parse_when_result_ok_does_emit_time_and_memory_metrics_named_by_runtime():
    stdout = build_repset_stdout([repset_result("sort/set", median=19166.99, memory=24945.625)])

    assert repset_adapter.parse(stdout).metrics == {
        f"node/sort/set{TIME_SUFFIX}": 19166.99,
        f"node/sort/set{MEMORY_SUFFIX}": 24945.625,
    }


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param(
            {**repset_result("case/a", memory=512), "time": None},
            {f"node/case/a{MEMORY_SUFFIX}": 512},
            id="time-null",
        ),
        pytest.param(
            repset_result("case/a", median=30),
            {f"node/case/a{TIME_SUFFIX}": 30},
            id="memory-null",
        ),
    ],
)
def test_parse_when_time_or_memory_is_null_does_emit_the_other_metric_silently(
    entry: dict[str, Any], expected: dict[str, float]
):
    stdout = build_repset_stdout([entry])
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == expected
    assert warnings == []


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------


def test_parse_when_result_ok_does_state_time_resolution_as_step_of_time_metric_only():
    stdout = build_repset_stdout([repset_result("case/a", resolution=40.99, memory=128)])

    assert repset_adapter.parse(stdout).steps == {f"node/case/a{TIME_SUFFIX}": 40.99}


def _with_resolution(resolution: object) -> dict[str, Any]:
    entry = repset_result("case/a", median=30)
    return {**entry, "time": {**entry["time"], "resolution": resolution}}


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(
            {**repset_result("case/a", median=30), "time": {"unit": "ns/call", "median": 30}},
            id="missing",
        ),
        pytest.param(_with_resolution(float("inf")), id="infinity"),
        pytest.param(_with_resolution(0), id="zero"),
    ],
)
def test_parse_when_resolution_unreadable_does_keep_time_metric_without_step_with_one_warning(
    entry: dict[str, Any],
):
    stdout = build_repset_stdout([entry])
    warnings: list[str] = []

    parsed = repset_adapter.parse(stdout, warnings.append)

    assert (parsed.metrics, parsed.steps) == ({f"node/case/a{TIME_SUFFIX}": 30}, {})
    assert len(warnings) == 1
    assert "case/a" in warnings[0]


def test_parse_when_time_metric_name_repeats_does_pair_later_median_with_later_step_only():
    earlier = repset_result("x", runtime="rt", median=10, resolution=1)
    later = {**repset_result("x", runtime="rt"), "time": {"unit": "ns/call", "median": 20}}
    stdout = build_repset_stdout([earlier, later])
    warnings: list[str] = []

    parsed = repset_adapter.parse(stdout, warnings.append)

    assert (parsed.metrics, parsed.steps) == ({f"rt/x{TIME_SUFFIX}": 20}, {})
    assert len(warnings) == 2


# ---------------------------------------------------------------------------
# unreadable memory median
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "median",
    [
        pytest.param(None, id="null"),
        pytest.param("big", id="string"),
        pytest.param(float("inf"), id="infinity"),
    ],
)
def test_parse_when_memory_median_unreadable_does_keep_time_metric_with_one_warning(
    median: object,
):
    entry = {**repset_result("case/a", median=30), "memory": {"unit": "B/call", "median": median}}
    stdout = build_repset_stdout([entry])
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == {f"node/case/a{TIME_SUFFIX}": 30}
    assert len(warnings) == 1
    assert "case/a" in warnings[0]


# ---------------------------------------------------------------------------
# skipped results
# ---------------------------------------------------------------------------


def test_parse_when_result_failed_does_skip_it_with_one_warning_naming_id_and_error():
    failed = {
        **repset_result("case/a", memory=128),
        "status": "failed",
        "error": {"message": "boom"},
    }
    stdout = build_repset_stdout([failed, VALID_RESULT])
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == _VALID_METRICS
    assert len(warnings) == 1
    assert "case/a" in warnings[0]
    assert "boom" in warnings[0]


_NAMED = repset_result("case/a", memory=128)

_MALFORMED_NAMED_RESULTS = [
    pytest.param(_without(_NAMED, "runtime"), id="runtime-missing"),
    pytest.param({**_NAMED, "runtime": {"version": "1.0.0"}}, id="runtime-name-missing"),
    pytest.param({**_NAMED, "runtime": "node"}, id="runtime-string"),
    pytest.param({**_NAMED, "runtime": {"name": ["node"], "version": "1.0.0"}}, id="name-list"),
    pytest.param({**_NAMED, "status": "skipped"}, id="status-unknown"),
    pytest.param(_without(_NAMED, "time"), id="time-key-missing"),
    pytest.param(_without(_NAMED, "memory"), id="memory-key-missing"),
    pytest.param({**_NAMED, "time": {**_NAMED["time"], "median": "fast"}}, id="median-string"),
    pytest.param(
        {**_NAMED, "time": {**_NAMED["time"], "median": float("inf")}}, id="median-infinity"
    ),
]


@pytest.mark.parametrize("bad_result", _MALFORMED_NAMED_RESULTS)
def test_parse_when_result_malformed_does_skip_it_with_one_warning_naming_id(
    bad_result: dict[str, Any],
):
    stdout = build_repset_stdout([bad_result, VALID_RESULT])
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == _VALID_METRICS
    assert len(warnings) == 1
    assert "case/a" in warnings[0]


@pytest.mark.parametrize(
    "bad_result",
    [
        pytest.param(_without(_NAMED, "id"), id="id-missing"),
        pytest.param({**_NAMED, "id": ["case/a"]}, id="id-list"),
        pytest.param("case/a", id="not-an-object"),
    ],
)
def test_parse_when_result_has_no_string_id_does_skip_it_with_one_warning(bad_result: object):
    stdout = build_repset_stdout([bad_result, VALID_RESULT])
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == _VALID_METRICS
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# report fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("schema", "inserted"),
    [
        pytest.param(2, "2", id="newer"),
        pytest.param("1", '"1"', id="string"),
        pytest.param(True, "true", id="bool"),
    ],
)
def test_parse_when_schema_is_not_1_does_raise_adapter_error_naming_it(
    schema: object, inserted: str
):
    stdout = json.dumps({"schema": schema, "interrupted": False, "results": [VALID_RESULT]})

    with pytest.raises(AdapterError) as exc_info:
        repset_adapter.parse(stdout)

    assert inserted in str(exc_info.value)


def test_parse_when_schema_absent_does_raise_adapter_error():
    stdout = json.dumps({"interrupted": False, "results": [VALID_RESULT]})

    with pytest.raises(AdapterError):
        repset_adapter.parse(stdout)


def test_parse_when_report_interrupted_does_warn_once_keeping_results():
    stdout = build_repset_stdout([VALID_RESULT], interrupted=True)
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == _VALID_METRICS
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# runtime versions
# ---------------------------------------------------------------------------


_OLDER = repset_result("case/a", median=10, version="22.11.0")
_NEWER = repset_result("case/a", median=20, version="24.1.0")


def test_parse_when_one_result_failed_on_two_versions_of_runtime_does_raise_naming_both():
    failed_newer = {**_NEWER, "status": "failed", "error": {"message": "boom"}}
    stdout = build_repset_stdout([_OLDER, failed_newer])

    with pytest.raises(AdapterError) as exc_info:
        repset_adapter.parse(stdout)

    message = str(exc_info.value)
    assert "node" in message
    assert "22.11.0" in message
    assert "24.1.0" in message


@pytest.mark.parametrize(
    ("other", "other_metric"),
    [
        pytest.param(
            repset_result("case/b", median=20, version="24.1.0"), "node/case/b", id="other-case"
        ),
        pytest.param(
            repset_result("case/a", runtime="bun", median=20, version="24.1.0"),
            "bun/case/a",
            id="other-runtime",
        ),
    ],
)
def test_parse_when_versions_differ_across_cases_or_runtimes_does_emit_both_metrics(
    other: dict[str, Any], other_metric: str
):
    stdout = build_repset_stdout([_OLDER, other])

    result = repset_adapter.parse(stdout).metrics

    assert result == {
        f"node/case/a{TIME_SUFFIX}": 10,
        f"{other_metric}{TIME_SUFFIX}": 20,
    }


_RUNTIMES_WITHOUT_STRING_VERSION = [
    pytest.param({"name": "node"}, id="absent"),
    pytest.param({"name": "node", "version": 24}, id="number"),
]


@pytest.mark.parametrize("runtime", _RUNTIMES_WITHOUT_STRING_VERSION)
def test_parse_when_repeated_case_has_no_string_version_does_keep_last_with_one_warning(
    runtime: dict[str, Any],
):
    stdout = build_repset_stdout([_OLDER, {**_NEWER, "runtime": runtime}])
    warnings: list[str] = []

    result = repset_adapter.parse(stdout, warnings.append).metrics

    assert result == {f"node/case/a{TIME_SUFFIX}": 20}
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# runtimes
# ---------------------------------------------------------------------------


def test_parse_when_results_share_runtimes_does_list_each_version_once_in_first_named_order():
    stdout = build_repset_stdout(
        [
            repset_result("case/a", runtime="node", version="26.12.1"),
            repset_result("case/a", runtime="bun", version="1.3.0"),
            repset_result("case/b", runtime="node", version="26.12.1"),
            repset_result("case/c", runtime="node", version="24.1.0"),
        ]
    )

    assert repset_adapter.parse(stdout).runtimes == ("node 26.12.1", "bun 1.3.0", "node 24.1.0")


@pytest.mark.parametrize(
    "status",
    [
        pytest.param("failed", id="failed"),
        pytest.param("skipped", id="status-unknown"),
    ],
)
def test_parse_when_result_yields_no_metric_does_still_list_its_runtime(status: str):
    without_metric = {
        **repset_result("case/a", runtime="bun", version="1.3.0"),
        "status": status,
        "error": {"message": "boom"},
    }
    stdout = build_repset_stdout([without_metric, VALID_RESULT])

    parsed = repset_adapter.parse(stdout, lambda _: None)

    assert (parsed.metrics, parsed.runtimes) == (_VALID_METRICS, ("bun 1.3.0", "node 1.0.0"))


def test_parse_when_version_holds_line_breaks_does_list_the_runtime_on_one_line():
    stdout = build_repset_stdout([repset_result("case/a", version="26.12.1\u2028nightly\n")])

    assert repset_adapter.parse(stdout).runtimes == ("node 26.12.1 nightly",)


@pytest.mark.parametrize("runtime", _RUNTIMES_WITHOUT_STRING_VERSION)
def test_parse_when_runtime_has_no_string_version_does_list_no_runtime_keeping_metrics(
    runtime: dict[str, Any],
):
    unversioned = {**repset_result("case/a", median=30), "runtime": runtime}
    stdout = build_repset_stdout([unversioned, VALID_RESULT])

    parsed = repset_adapter.parse(stdout)

    assert parsed.metrics == {f"node/case/a{TIME_SUFFIX}": 30, **_VALID_METRICS}
    assert parsed.runtimes == ("node 1.0.0",)
