"""What the adapters for harnesses that print a JSON payload share.

``mitata``, ``tinybench`` and ``repset`` each print their results as a JSON object
holding one array. The payload is located by attempting
``json.JSONDecoder().raw_decode`` at each ``{`` position in stdout, so banner text a
harness prints around it — including unbalanced braces like ``cpu: {model`` — does
not prevent the real payload from being found. :class:`JsonArrayAdapter` can hand
the payload object and its array to a per-harness check first, then hands every array entry to a
per-harness extractor, which validates it with pydantic, skips a malformed entry
with a warning, checks each metric name it builds with :func:`accepts_metric_prefix`,
and can state a step for each metric it adds.

The extractors validate each entry, word the warning that skips a malformed one,
and store the metrics that survive through the helpers here, so all three
harnesses phrase a skipped entry the same way.
"""

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ValidationError

from gymrat.adapters.contract import AdapterError, ParsedOutput
from gymrat.metric_name import MetricNameError, flaw_tail
from gymrat.metric_name import parse as parse_metric_name
from gymrat.utils import (
    LINE_TERMINATORS,
    WarnSink,
    describe_key,
    expected_got,
    phrase_for_error,
    warn_skip,
    warn_to_stderr,
)

_JSON_DECODER = json.JSONDecoder()


def _scan_json_objects(text: str) -> tuple[list[dict[str, object]], str | None]:
    """Scan ``text`` for JSON objects in a single pass.

    Each ``{`` in ``text`` is tried via ``raw_decode``, so unbalanced braces and
    banner text like ``cpu: {model}`` are rejected by the JSON decoder itself.
    Successes become candidates; the first failure is captured so
    ``_extract_array`` can surface an actionable diagnostic without a second
    scan.

    Args:
        text: The bench output to scan.

    Returns:
        A ``(candidates, first_failure)`` pair: the objects that parsed, and the
        error message from the first failed attempt (or ``None``).
    """
    candidates: list[dict[str, object]] = []
    first_failure: str | None = None
    pos = text.find("{")
    while pos != -1:
        try:
            # Every attempt starts at a ``{``, so a successful raw_decode can only
            # have produced a JSON object — no non-dict shape check is needed.
            parsed, end = _JSON_DECODER.raw_decode(text, pos)
        # ValueError, not just JSONDecodeError: an integer literal past the
        # interpreter's int-string digit limit raises a bare ValueError mid-decode.
        except ValueError as exc:
            failure = str(exc)
        except RecursionError:
            failure = f"Exceeded maximum recursion depth while parsing at position {pos}"
        else:
            candidates.append(parsed)
            pos = text.find("{", end)
            continue
        if first_failure is None:
            first_failure = failure
        pos = text.find("{", pos + 1)
    return candidates, first_failure


def _extract_array(stdout: str, key: str, *, last: bool) -> tuple[dict[str, object], list[object]]:
    """Find a harness's result array under ``key`` using :func:`_scan_json_objects`.

    A candidate carrying a ``key`` list wins over any record that does not, so a
    decoy object printed around the harness's own output cannot shadow the real
    payload. Mitata prints its payload first, while a tinybench script prints it
    after every task function has run, so an object a task logs comes before it.

    When no candidate has a ``key`` list but a decode failure exists alongside a
    record that lacks it, the failure diagnostic takes priority — the real
    payload was likely truncated or malformed, and the parse error is more
    actionable than a generic "missing array".

    When :func:`_scan_json_objects` returns no candidates, every ``{`` in
    ``stdout`` failed to start a valid JSON object. The diagnostic names the
    failure of the first attempt — the ``{`` spanning the most remaining text is
    most likely to be the real payload.

    Args:
        stdout: The bench command's captured stdout.
        key: The top-level key holding the result array, named in the messages.
        last: Whether the last carrier of a ``key`` list wins rather than the first.

    Returns:
        The winning JSON object and its non-empty ``key`` list.

    Raises:
        AdapterError: When no JSON object is found, the most promising candidate
            failed to parse, or the winning ``key`` array is missing or empty.
    """
    candidates, first_failure = _scan_json_objects(stdout)

    carriers = [
        (candidate, value)
        for candidate in candidates
        if isinstance(value := candidate.get(key), list)
    ]
    if carriers:
        payload, array = carriers[-1 if last else 0]
        if not array:
            msg = f"{key} array is empty"
            raise AdapterError(msg)
        return payload, array

    if first_failure is not None:
        msg = f"Failed to parse JSON: {first_failure}"
    elif candidates:
        msg = f"JSON missing {key} array"
    else:
        msg = "No JSON object found in stdout"
    raise AdapterError(msg)


@dataclass(frozen=True, slots=True)
class JsonArrayAdapter:
    """Adapter for a harness that prints its results as a JSON array under one key.

    Each instance documents what its harness's entries yield and when one is skipped.

    Attributes:
        name: The adapter's identifier, as named by the ``adapter`` config key.
        key: The top-level key holding the result array.
        last: Whether the last carrier of a ``key`` list wins rather than the first.
        extract: Adds one array entry's metrics to the metric map and the step of
            each one whose step the entry states to the step map, warning on a
            skip.
        empty_msg: The error message when no entry yields a metric.
        check: Inspects the winning payload object and its ``key`` array before any
            entry is extracted, warning through the sink or raising :class:`AdapterError`
            to abort the parse; ``None`` for no check.
        versions: Lists each distinct version the ``key`` array names, in
            the order it first names them; ``None`` for a harness that names none.
    """

    name: str
    key: str
    last: bool
    extract: Callable[[object, dict[str, float], dict[str, float], WarnSink], None]
    empty_msg: str
    check: Callable[[dict[str, object], list[object], WarnSink], None] | None = None
    versions: Callable[[list[object]], tuple[str, ...]] | None = None

    def parse(self, stdout: str, warn: WarnSink = warn_to_stderr) -> ParsedOutput:
        """Parse the ``key`` array in ``stdout``.

        ``check``, when set, sees the winning payload object and its array once,
        before any entry. Every array entry then goes through ``extract``, which skips a
        malformed entry with a warning rather than failing the parse. ``versions``,
        when set, sees the whole array, skipped entries included.

        Args:
            stdout: The bench script's full standard output.
            warn: Where to send a complaint about a skipped entry; defaults to
                stderr.

        Returns:
            One value per metric name, the step ``extract`` stated for each
            metric that has one, and the versions the array names.

        Raises:
            AdapterError: When no JSON object is found, the JSON is malformed, the
                ``key`` array is missing or empty, ``check`` rejects the payload,
                a metric name contains more than one ``#``, or no entry yields a
                usable metric.
        """
        payload, array = _extract_array(stdout, self.key, last=self.last)
        if self.check is not None:
            self.check(payload, array, warn)

        metrics: dict[str, float] = {}
        steps: dict[str, float] = {}
        for entry in array:
            self.extract(entry, metrics, steps, warn)

        if not metrics:
            raise AdapterError(self.empty_msg)

        versions = () if self.versions is None else self.versions(array)
        return ParsedOutput(metrics=metrics, steps=steps, versions=versions)


@dataclass(frozen=True, slots=True)
class NameWording:
    """How one adapter words the problems :func:`accepts_metric_prefix` reports.

    Each message names what the user wrote in their harness: a mitata alias, a
    tinybench task name.

    Attributes:
        skipped: What a skip warning names as skipped, e.g. ``"run"``.
        label: How the reserved-``#`` error introduces the prefix, e.g.
            ``"Metric prefix"``.
        origin: The JSON-escaped source text the line-terminator warning names.
            Escaped with ``ensure_ascii`` on, so every ``LINE_TERMINATORS`` entry
            is escaped and the warning stays on one line.
        hash_note: Text closing the reserved-``#`` error.
        terminator_note: Text closing the line-terminator warning.
    """

    skipped: str
    label: str
    origin: str
    hash_note: str = ""
    terminator_note: str = ""


def accepts_metric_prefix(prefix: str, warn: WarnSink, wording: NameWording) -> bool:
    """Check a metric-name prefix built from harness output, warning when it is skipped.

    Args:
        prefix: The metric name before its ``#`` kind.
        warn: The sink that receives the warning about a prefix to skip.
        wording: How the calling adapter words each problem.

    Returns:
        ``True`` when ``prefix`` is usable, ``False`` when the entry is to be
        skipped.

    Raises:
        AdapterError: When ``prefix`` contains ``#``, which the adapter appends
            itself as the metric-type separator.
    """
    if "#" in prefix:
        msg = (
            f"{wording.label} {json.dumps(prefix)} contains '#', which is reserved as the "
            f"metric-type separator{wording.hash_note}"
        )
        raise AdapterError(msg)
    if LINE_TERMINATORS.search(prefix):
        # Check every entry of LINE_TERMINATORS, not just ``\n`` and ``\r``: a
        # harness's JSON can carry any of them inside a name.
        warn_skip(
            warn,
            wording.skipped,
            flaw_tail("a line terminator", f"{wording.origin}{wording.terminator_note}"),
        )
        return False
    try:
        parse_metric_name(prefix)
    except MetricNameError as exc:
        warn_skip(warn, wording.skipped, flaw_tail(exc.flaw, json.dumps(prefix)))
        return False
    return True


def record_metric(
    metrics: dict[str, float], name: str, value: float, warn: WarnSink, advice: str
) -> None:
    """Store ``value`` under ``name``, warning when it displaces an earlier reading.

    A collision means two readings resolved to one metric name, so the report
    would otherwise silently show only the last one's value.

    Args:
        metrics: The readings collected so far, updated in place.
        name: The resolved metric name.
        value: The reading to store.
        warn: The sink that receives the collision warning.
        advice: How the user separates the colliding readings in their harness,
            closing the warning.
    """
    if name in metrics:
        warn(f"warning: duplicate metric name: {name} (keeping the last value; {advice})")
    metrics[name] = value


def _escape_line_terminator(match: re.Match[str]) -> str:
    return json.dumps(match.group())[1:-1]


_EMPTY_ERRORS: Final[tuple[object, ...]] = (None, "", {})
"""Error values that carry no detail.

``JSON.stringify`` writes an ``Error`` as ``{}``, so an errored entry reads as
``{}`` unless the bench script put something readable in its place.
"""


def error_tail(error: object) -> str:
    r"""Phrase a harness's error value as the tail of an errored entry's skip warning.

    The value (mitata's ``run.error``, tinybench's ``result.error``) is read from
    parsed JSON, so it can be any JSON value, not just a string: a non-string is
    rendered with ``json.dumps``, which cannot fail since the value round-trips
    from ``json.loads``, instead of a Python repr. A string is written as-is so a
    plain message reads naturally, except that each character of
    ``LINE_TERMINATORS`` becomes its JSON escape (``\n``, ``\u000b``, ``\f``,
    ``\r``, ``\u001c`` to ``\u001e``, ``\u0085``, ``\u2028``, ``\u2029``): the
    warning must stay on one line. ``json.dumps`` keeps ``ensure_ascii`` on, so a
    non-string value is already escaped the same way.

    Args:
        error: The error value as parsed from JSON.

    Returns:
        The rendered error in parentheses, after a space, or an empty string when
        the value carries no detail.
    """
    if error in _EMPTY_ERRORS:
        return ""
    if isinstance(error, str):
        return f" ({LINE_TERMINATORS.sub(_escape_line_terminator, error)})"
    return f" ({json.dumps(error)})"


def _invalid_value_tail(key: str, phrase: str, value: object) -> str:
    """Phrase a rejected value as the tail of a skip warning.

    Args:
        key: The dotted path of the rejected value; empty for the entry itself.
        phrase: What was expected, such as ``"a number"``.
        value: The rejected value.

    Returns:
        The text that follows the skipped entry's name in the warning.
    """
    detail = expected_got(phrase, value)
    return f" with invalid {key}: {detail}" if key else f": {detail}"


def first_problem(exc: ValidationError, prefix: tuple[str, ...] = ()) -> str:
    """Phrase the first problem pydantic found as the tail of a skip warning.

    Args:
        exc: The validation failure.
        prefix: The path of the validated value inside the entry (a mitata run,
            a tinybench task), prepended to each error location.

    Returns:
        The text that follows the skipped entry's name in the warning.
    """
    error = exc.errors()[0]
    key = describe_key((*prefix, *error["loc"]))
    if error["type"] == "missing":
        return f" with missing {key}"
    return _invalid_value_tail(key, phrase_for_error(error), error["input"])


def validate_or_warn[ModelT: BaseModel](
    model: type[ModelT], value: object, warn: WarnSink, subject: str, prefix: tuple[str, ...] = ()
) -> ModelT | None:
    """Validate part of a payload against ``model``, sending a skip warning when it does not fit.

    Args:
        model: The pydantic model to validate against.
        value: The raw value as parsed from JSON.
        warn: The sink that receives the warning.
        subject: What is being skipped, as for :func:`~gymrat.utils.warn_skip`.
        prefix: The path of ``value`` inside the entry, as for :func:`first_problem`.

    Returns:
        The validated model, or ``None`` when ``subject`` is to be skipped.
    """
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        warn_skip(warn, subject, first_problem(exc, prefix))
        return None


def is_finite_or_warn(value: float, warn: WarnSink, subject: str, key: str) -> bool:
    """Tell whether ``value`` is finite, sending a skip warning for ``subject`` when not.

    Args:
        value: The reading to check.
        warn: The sink that receives the warning.
        subject: What is being skipped, as for :func:`~gymrat.utils.warn_skip`.
        key: The dotted path of ``value``, named in the warning.

    Returns:
        ``False`` when ``value`` is not finite, or is an integer too large to
        convert to a float, and the entry is to be skipped.
    """
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if finite:
        return True
    warn_skip(warn, subject, _invalid_value_tail(key, "a finite number", value))
    return False


def named_subject(kind: str, entry: object, key: str) -> str:
    """Name a skipped entry by its ``key`` field when that field is a string.

    Args:
        kind: What the entry is, e.g. ``"benchmark"``.
        entry: The raw entry as parsed from JSON.
        key: The field naming the entry, e.g. ``"alias"``.

    Returns:
        ``kind`` followed by the JSON-escaped name, or ``kind`` alone.
    """
    name = entry.get(key) if isinstance(entry, dict) else None
    return f"{kind} {json.dumps(name)}" if isinstance(name, str) else kind
