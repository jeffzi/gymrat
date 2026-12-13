"""The ``repset`` adapter, which reads the schema-1 report ``repset --output -`` writes.

The report is an object holding ``schema``, ``interrupted`` and a ``results``
array with one entry per case and runtime. Each ok result becomes
``<runtime>/<id>#time`` from ``time.median``, in nanoseconds, with
``time.resolution`` as its step, and ``<runtime>/<id>#memory`` from
``memory.median``, in bytes, when repset measured memory. The runtime always leads
the name, so a case keeps one metric name whatever runtimes a revision runs. The
runtime's version stays out of the name, so a report measuring one case on two
versions of a runtime is refused: both would land on the same metric. Each runtime
and version the results name is listed beside the metrics instead. The last
object carrying a ``results`` list wins: repset writes its report once, when
the run ends, after anything a wrapper such as ``npm run`` prints.
"""

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StrictStr, ValidationError

from gymrat.adapters.contract import MEMORY_SUFFIX, TIME_SUFFIX, AdapterError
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
from gymrat.utils import Number, WarnSink, collapse_whitespace, warn_skip

_SCHEMA = 1
_COLLISION_ADVICE = "give the cases distinct ids"


class _Runtime(BaseModel):
    """The part of a result's ``runtime`` object a metric name needs; other keys are ignored."""

    name: StrictStr


class _Result(BaseModel):
    """One entry of the top-level ``results`` array.

    repset writes every key, with ``null`` where a value does not apply, so a
    missing ``time`` or ``memory`` key marks a malformed result rather than a
    measurement that did not run.

    Attributes:
        status: Whether the case ran to completion.
        error: The raw ``error`` object, read only when the case failed.
        time: The raw ``time`` object, ``None`` when repset measured memory alone;
            validated against :class:`_Time` and :class:`_Step` on its own, so an
            unreadable step costs only the step.
        memory: The raw ``memory`` value, ``None`` when repset did not measure
            memory; validated against :class:`_Memory` on its own, so a malformed
            one costs only the ``#memory`` metric.
    """

    id: StrictStr
    runtime: _Runtime
    status: Literal["ok", "failed"]
    error: object = None
    time: dict[str, object] | None
    memory: object


class _Time(BaseModel):
    """The readings of a result's ``time`` object a ``#time`` metric needs."""

    median: Number


class _Step(BaseModel):
    """The timer's resolution per call, in nanoseconds, from a result's ``time`` object."""

    resolution: Annotated[Number, Field(gt=0)]


class _Memory(BaseModel):
    """A result's ``memory`` object; ``median`` is ``null`` when no sample pair was GC-free."""

    median: Number | None


def _refuse_mixed_versions(results: list[Any]) -> None:
    versions: dict[tuple[str, str], str] = {}
    for entry in results:
        # An entry without a string id, runtime name or version names no version to compare.
        match entry:
            case {"id": str(case_id), "runtime": {"name": str(runtime), "version": str(version)}}:
                first = versions.setdefault((runtime, case_id), version)
                if version != first:
                    msg = (
                        f"The repset report measures case {json.dumps(case_id)} on two versions "
                        f"of runtime {json.dumps(runtime)}: {json.dumps(first)} and "
                        f"{json.dumps(version)} (run one version per bench command; to compare "
                        "the two, give each a [variants.<name>] table in gymrat.toml and pass "
                        "both names with --variant)"
                    )
                    raise AdapterError(msg)


def _check_report(payload: dict[str, object], results: list[object], warn: WarnSink) -> None:
    try:
        schema = payload["schema"]
    except KeyError:
        msg = f"The repset report has no schema (the repset adapter reads schema {_SCHEMA})"
        raise AdapterError(msg) from None
    # ``type`` rather than ``isinstance``: ``true`` parses to a bool, which equals 1.
    if type(schema) is not int or schema != _SCHEMA:
        msg = (
            f"The repset report has schema {json.dumps(schema)} "
            f"(the repset adapter reads schema {_SCHEMA})"
        )
        raise AdapterError(msg)
    _refuse_mixed_versions(results)
    if payload.get("interrupted") is True:
        warn(
            "warning: the repset report was interrupted: it holds only the results that "
            "finished, so a case it dropped is missing from the comparison"
        )


def _named_runtimes(results: list[Any]) -> tuple[str, ...]:
    # A dict rather than a set: it keeps the order the report first names them in.
    labels: dict[str, None] = {}
    for entry in results:
        match entry:
            case {"runtime": {"name": str(name), "version": str(version)}}:
                # A report shows a label on one line, so a line break in it becomes a space.
                labels[collapse_whitespace(f"{name} {version}")] = None
    return tuple(labels)


def _time_median(time: dict[str, object], subject: str, warn: WarnSink) -> float | None:
    try:
        median = _Time.model_validate(time).median
    except ValidationError as exc:
        warn_skip(warn, subject, first_problem(exc, ("time",)))
        return None
    if not is_finite_or_warn(median, warn, subject, "time.median"):
        return None
    return median


def _record_step(
    time: dict[str, object], name: str, quoted: str, steps: dict[str, float], warn: WarnSink
) -> None:
    # The step pairs with the median just recorded under ``name``: when a later
    # result displaced an earlier one, the earlier result's step must not survive it.
    steps.pop(name, None)
    subject = f"step of {quoted}"
    try:
        resolution = _Step.model_validate(time).resolution
    except ValidationError as exc:
        warn_skip(warn, subject, first_problem(exc, ("time",)))
        return
    if is_finite_or_warn(resolution, warn, subject, "time.resolution"):
        steps[name] = resolution


def _record_memory(
    memory: object, prefix: str, quoted: str, metrics: dict[str, float], warn: WarnSink
) -> None:
    if memory is None:
        return
    subject = f"memory metric of {quoted}"
    try:
        median = _Memory.model_validate(memory).median
    except ValidationError as exc:
        warn_skip(warn, subject, first_problem(exc, ("memory",)))
        return
    if median is None:
        tail = ": memory.median is null (no pair of samples was free of a garbage collection)"
        warn_skip(warn, subject, tail)
        return
    if is_finite_or_warn(median, warn, subject, "memory.median"):
        record_metric(metrics, f"{prefix}{MEMORY_SUFFIX}", median, warn, _COLLISION_ADVICE)


def _extract_result_metrics(
    entry: object, metrics: dict[str, float], steps: dict[str, float], warn: WarnSink
) -> None:
    try:
        result = _Result.model_validate(entry)
    except ValidationError as exc:
        warn_skip(warn, named_subject("result", entry, "id"), first_problem(exc))
        return

    prefix = f"{result.runtime.name}/{result.id}"
    quoted = f"result {json.dumps(prefix)}"
    if result.status == "failed":
        error = result.error
        message = error.get("message") if isinstance(error, dict) else error
        warn_skip(warn, "result", f" with an error: {json.dumps(prefix)}{error_tail(message)}")
        return

    median = None
    if result.time is not None:
        median = _time_median(result.time, quoted, warn)
        if median is None:
            return

    wording = NameWording(skipped="result", label="Metric prefix", origin=json.dumps(prefix))
    if not accepts_metric_prefix(prefix, warn, wording):
        return

    if result.time is not None and median is not None:
        name = f"{prefix}{TIME_SUFFIX}"
        record_metric(metrics, name, median, warn, _COLLISION_ADVICE)
        _record_step(result.time, name, quoted, steps, warn)
    _record_memory(result.memory, prefix, quoted, metrics, warn)


repset_adapter = JsonArrayAdapter(
    name="repset",
    key="results",
    last=True,
    extract=_extract_result_metrics,
    empty_msg="No valid repset results found",
    check=_check_report,
    runtimes=_named_runtimes,
)
"""A result that failed, carries a malformed ``id``/``runtime``/``status``/``time``
shape, lacks its ``time`` or ``memory`` key, or whose metric name holds a line
terminator or an empty path segment is skipped rather than failing the parse. An
unreadable ``time.resolution`` drops only the step, and an unreadable or ``null``
``memory.median`` only the ``#memory`` metric. Every skip warns, as does an
interrupted report and a collision between two results landing on one metric
name; on a collision the last result wins.

A report whose ``schema`` is not 1, a report holding one case measured on two
versions of one runtime (whatever the status of either result), or a metric
prefix containing ``#`` (reserved as the metric-type separator) aborts the parse
with :class:`~gymrat.adapters.contract.AdapterError`.
"""
