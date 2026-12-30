"""Generic helpers that depend on nothing else in the project.

Nothing here imports a project module or names a project type: each helper
would make sense pasted unchanged into an unrelated repository that has the
same dependencies.
"""

import contextlib
import errno
import io
import json
import math
import os
import re
import secrets
import stat
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Annotated, NamedTuple, NoReturn, Self

from pydantic import (
    BaseModel,
    Field,
    Strict,
    TypeAdapter,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)
from pydantic_core import ErrorDetails

SECONDS_PER_MINUTE = 60
"""Seconds in one minute.

Shared by every module that converts between nanoseconds, milliseconds and clock tiers, so the
conversion factors are declared once.
"""
MS_PER_SECOND = 1000
"""Milliseconds in one second; shared conversion factor, declared once."""
NS_PER_MS = 1_000_000
"""Nanoseconds in one millisecond; shared conversion factor, declared once."""
MS_PER_MINUTE = SECONDS_PER_MINUTE * MS_PER_SECOND
"""Milliseconds in one minute; shared conversion factor, declared once."""
_MINUTES_PER_HOUR = 60

ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
"""Environment variable naming the base OTLP endpoint.

``otlp_traces_url`` falls back to it when the caller passes no endpoint and
``TRACES_ENDPOINT_ENV`` is unset or blank.
"""
TRACES_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
"""Environment variable naming the full traces URL; it takes precedence over ``ENDPOINT_ENV``.

An endpoint the caller passes to ``otlp_traces_url`` takes precedence over both.
"""
_OTLP_TRACES_PATH = "v1/traces"
"""The path ``otlp_traces_url`` appends to a base endpoint to reach its span receiver."""

# The budget is measured in bytes, not characters: downstream consumers size
# their buffers in bytes, so a multi-byte-heavy string that "looks short" can
# still blow past the limit. Keep this module-private: the byte budget is an
# internal knob, not something a caller should tune.
_OUTPUT_LIMIT_BYTES = 8192

# ``[0-9]`` rather than ``\d``: ``\d`` matches every Unicode decimal digit, and
# ``float`` converts those too, so a non-ASCII digit would parse as a number.
ASCII_DECIMAL_PATTERN = r"[0-9]+(?:\.[0-9]+)?"
"""An unsigned decimal written in ASCII digits, with an optional fractional part."""

SHORT_SHA_LENGTH = 7
"""How many leading characters of a commit SHA an abbreviation keeps."""

LINE_TERMINATORS = re.compile("[\\n\\v\\f\\r\\x1c-\\x1e\\x85\\u2028\\u2029]")
"""Every line boundary :meth:`str.splitlines` breaks on.

That is LF, VT (U+000B), FF (U+000C), CR, U+001C to U+001E, U+0085, U+2028, and
U+2029. Text holding one splits across lines in any message or record line that
carries it, and LF, CR, U+2028, and U+2029 are line terminators to a JavaScript
regular-expression engine, so an anchored check on a record field could never
match such a value. Written as escapes so the source stays plain ASCII.
"""

type WarnSink = Callable[[str], None]
"""Where a caller sends a complaint about output it could not read.

The caller owns the destination so a warning can be interleaved with whatever
else is on the terminal — the CLI's progress line, for one — instead of landing
on stderr wherever the cursor happens to be.
"""


class StyledSegment[R](NamedTuple):
    """One run of text together with the style role it renders under.

    Text built away from the rich view layer carries a role rather than a theme
    style; the view maps each role to a style, and a plain renderer joins the
    texts.

    Attributes:
        text: The run's text.
        role: The style role the text renders under.
    """

    text: str
    role: R


# ---------------------------------------------------------------------------
# Text and number helpers
# ---------------------------------------------------------------------------


def abbreviate_home(path: str) -> str:
    """Shorten a path under the user's home directory to a ``~`` prefix.

    Args:
        path: The path to abbreviate.

    Returns:
        The ``~``-prefixed path, or *path* unchanged when it is not under home.
    """
    try:
        rel = Path(path).relative_to(Path.home()).as_posix()
    except (ValueError, RuntimeError):
        return path
    return "~" if rel == "." else f"~/{rel}"


def pluralize(count: int, noun: str) -> str:
    """Inflect ``noun`` for ``count`` by appending ``s``.

    A count of one keeps ``noun`` as given; any other count — zero and
    negatives included — takes the plural form. No other suffix rule is
    applied, so ``noun`` must be one whose plural is a plain ``s``.

    Args:
        count: The count that determines singular vs. plural form.
        noun: The singular form of the noun.

    Returns:
        The count followed by the inflected noun.
    """
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def format_cost(usd: float) -> str:
    """Format a USD amount as a two-decimal dollar string."""
    return f"${usd:.2f}"


def balancing_cycle(treatments: int) -> int:
    """Return how many rounds a Williams order needs to balance ``treatments``.

    Over one cycle every treatment holds every position and follows every
    other treatment equally often. An odd count of three or more needs a
    doubled cycle, because a single Latin square cannot balance first-order
    carryover for it.

    Args:
        treatments: How many treatments rotate through each round; at least 1.

    Returns:
        ``treatments`` for one treatment or an even count, ``2 * treatments``
        for an odd count of three or more.
    """
    if treatments == 1 or treatments % 2 == 0:
        return treatments
    return 2 * treatments


def is_balanced(count: int, treatments: int) -> bool:
    """Tell whether ``count`` rounds balance ``treatments``.

    Args:
        count: The number of rounds.
        treatments: How many treatments rotate through each round; at least 1.

    Returns:
        True when ``count`` is a positive multiple of :func:`balancing_cycle`.
    """
    return count > 0 and count % balancing_cycle(treatments) == 0


def balanced_counts_around(count: int, treatments: int) -> tuple[int, ...]:
    """Return the balanced round counts nearest to ``count``.

    Args:
        count: The number of rounds to place; not negative.
        treatments: How many treatments rotate through each round; at least 1.

    Returns:
        The largest multiple of :func:`balancing_cycle` at or below ``count``
        followed by the next multiple above it. The first is left out when it
        would be zero, so the tuple holds one or two counts in ascending order.
    """
    cycle = balancing_cycle(treatments)
    below = count // cycle * cycle
    above = below + cycle
    return (below, above) if below else (above,)


def first_line(text: str) -> str:
    """The text up to the first newline; other line terminators do not end the line."""
    return text.split("\n", maxsplit=1)[0]


def collapse_whitespace(text: str) -> str:
    """The text on one line: every whitespace run becomes one space, and the ends are trimmed."""
    return " ".join(text.split())


def escape_lone_surrogates(text: str) -> str:
    r"""Replace each lone surrogate, which UTF-8 cannot encode, with its ``\udc80``-style escape.

    The escape is the one Python's stderr prints, and is also a valid JSON string
    escape.

    Args:
        text: The text to escape.

    Returns:
        ``text`` with every other character unchanged.
    """
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def toml_basic_string(text: str) -> str:
    """Quote ``text`` as a TOML basic string.

    ``json.dumps`` escapes quotes, backslashes, and C0 control characters, and DEL
    is escaped on top since TOML forbids it raw. Non-ASCII characters are written
    as-is: JSON would escape a character outside the Basic Multilingual Plane as a
    surrogate pair, which TOML rejects.

    Args:
        text: The text to quote.

    Returns:
        The quoted string, valid as a TOML value or a quoted TOML key.
    """
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


UNICODE_LINE_BREAKS = str.maketrans(
    {
        "\N{NEXT LINE}": "\\u0085",
        "\N{LINE SEPARATOR}": "\\u2028",
        "\N{PARAGRAPH SEPARATOR}": "\\u2029",
    }
)
"""Translation table for the non-ASCII characters ``str.splitlines`` breaks on.

Inside a JSON document they occur only within strings, so translating a
serialized line through this table is lossless and keeps one document on one
line for any reader that splits with ``str.splitlines``.
"""


class NonFiniteNumberError(ValueError):
    """A JSON document holds a number that does not load as a finite float."""


def _reject_non_finite(literal: str) -> NoReturn:
    message = f"{literal} is a non-finite number, which is not valid JSON"
    raise NonFiniteNumberError(message)


def _parse_finite_float(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):
        message = f"{literal} overflows a float"
        raise NonFiniteNumberError(message)
    return value


def loads_strict_json(text: str) -> object:
    """Decode one JSON document as strict JSON, refusing every non-finite number.

    Python's decoder accepts the non-standard ``NaN``, ``Infinity`` and
    ``-Infinity`` literals, and decodes a number literal too large for a float,
    such as ``1e999``, to infinity. Neither is valid JSON, so both are refused
    like any other malformed document rather than loading a non-finite value.

    Args:
        text: The JSON document to decode.

    Returns:
        The decoded JSON value.

    Raises:
        NonFiniteNumberError: When the document holds a non-finite number, at
            any depth.
        ValueError: When the text is not JSON.
    """
    return json.loads(text, parse_constant=_reject_non_finite, parse_float=_parse_finite_float)


def expected_got(phrase: str, value: object) -> str:
    """Word a rejected value against the shape that was expected of it.

    The value is shown as JSON, or through ``repr`` when JSON cannot encode it.
    An integer with more decimal digits than the interpreter converts to text
    is described by its bit length, and a container holding one by its type, so
    the wording never raises and never grows with the integer.

    Args:
        phrase: What was expected, such as ``"a number"``.
        value: The rejected value.

    Returns:
        The text ``expected {phrase}, got {value}``.
    """
    return f"expected {phrase}, got {_displayed(value)}"


def _displayed(value: object) -> str:
    with contextlib.suppress(TypeError, ValueError):
        return json.dumps(value)
    with contextlib.suppress(ValueError):
        return repr(value)
    if isinstance(value, int):
        return f"a {value.bit_length()}-bit integer"
    return f"a {type(value).__name__} too large to display"


def finite_or_none(value: float) -> float | None:
    """Swap a float that is not a finite number for ``None``.

    JSON serialization writes any non-finite float as ``null`` whatever the
    writer intended. Making the substitution in memory keeps the value a caller
    holds identical to the one read back from a serialized copy, and never lets
    a number stand where there was no measurement.

    Args:
        value: The float to check, possibly ``NaN`` or infinite.

    Returns:
        ``value`` itself, or ``None`` when it is ``NaN`` or either infinity.
    """
    return value if math.isfinite(value) else None


def null_non_finite(value: object) -> object:
    """Copy a JSON-like value with every non-finite float replaced by ``None``.

    Mirrors pydantic's JSON mode, which writes NaN and infinities as ``null``:
    ``json.dumps`` emits bare ``NaN`` and ``Infinity`` literals, which a strict
    decoder rejects.

    Args:
        value: The value to copy; dicts, lists and tuples are searched at any depth.

    Returns:
        The copy, with each tuple turned into a list and dict keys unchanged.
    """
    if isinstance(value, float):
        return finite_or_none(value)
    if isinstance(value, dict):
        return {key: null_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [null_non_finite(item) for item in value]
    return value


def fraction_of_median(numerator: float, median: float, scale: float) -> float | None:
    """A value as a scaled fraction of a median's magnitude.

    The scale is applied after the division so a large numerator alone cannot
    overflow.

    Args:
        numerator: The value to express as a fraction of the median.
        median: The median whose magnitude is the denominator.
        scale: The factor applied to the fraction.

    Returns:
        The scaled fraction, or ``None`` when ``median`` is zero or the scaled
        fraction is not finite.
    """
    if median == 0:
        return None
    fraction = (numerator / abs(median)) * scale
    return finite_or_none(fraction)


def medians_by_name(rounds: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """The median each name came to over the rounds that reported it.

    A round that omits a name contributes nothing to that name's median rather
    than a zero, and a name no round reported has no entry at all.

    Args:
        rounds: One mapping of name to value per round.

    Returns:
        Each reported name mapped to its median, in the order the rounds first
        named them.
    """
    readings: dict[str, list[float]] = {}
    for round_ in rounds:
        for name, value in round_.items():
            readings.setdefault(name, []).append(value)
    return {name: median(values) for name, values in readings.items()}


def median(values: Sequence[float]) -> float:
    """The middle value of ``values``, or the midpoint of the middle two.

    Unlike :func:`statistics.median`, two finite middle values whose sum
    overflows still give their finite midpoint.

    Args:
        values: The values, in any order; at least one.

    Returns:
        The median of ``values``.
    """
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    low, high = ordered[middle - 1], ordered[middle]
    total = low + high
    # A comparison, unlike ``math.isinf``, accepts an integer past the float range.
    if abs(total) > sys.float_info.max:
        # Halving first keeps a finite midpoint for two finite values near the
        # float maximum; adding first stays exact for subnormal values, which
        # halving would round away.
        return low / 2 + high / 2
    return total / 2


def own_values(samples: Sequence[dict[str, float]], name: str) -> list[float]:
    """Collect the values a side reported for ``name``, skipping rounds without it.

    Args:
        samples: One metric record per round.
        name: The metric to extract.

    Returns:
        The reported values for ``name``, in round order.
    """
    return [record[name] for record in samples if name in record]


def first_set[T](*values: T | None, default: T) -> T:
    """The first value that is set, in precedence order, else ``default``.

    Args:
        *values: The candidates, highest precedence first; ``None`` means unset.
        default: What to return when every candidate is unset.

    Returns:
        The first candidate that is not ``None``, or ``default``.
    """
    return next((value for value in values if value is not None), default)


def coerce_integer(value: object) -> object:
    """Fold an integral float into ``int`` so it satisfies strict integer validation.

    Only the fold happens here; accepting or rejecting the value stays the
    model's job.

    Args:
        value: The value to coerce.

    Returns:
        The coerced ``int`` when ``value`` is an integral float, otherwise
        ``value`` unchanged.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def is_positive_integer(raw: str) -> bool:
    """Whether ``raw`` names a positive integer written as bare ASCII digits.

    ``int`` alone is too lenient: it accepts surrounding whitespace, a sign,
    ``_`` separators, and non-ASCII digits.

    Args:
        raw: The text as the user wrote it.

    Returns:
        ``True`` when ``raw`` is only ASCII digits and not all of them are zero.
    """
    return raw.isascii() and raw.isdigit() and raw.strip("0") != ""


def parse_bounded_positive_int(raw: str, maximum: int) -> int | None:
    """Parse a positive integer no larger than ``maximum``.

    Args:
        raw: The text as the user wrote it.
        maximum: Largest accepted value.

    Returns:
        The integer, or ``None`` when ``raw`` fails :func:`is_positive_integer`
        or names a value above ``maximum``.
    """
    if not is_positive_integer(raw):
        return None
    # More significant digits than ``maximum`` means above it; comparing lengths
    # first keeps ``int`` away from a run past the interpreter's conversion limit.
    digits = raw.lstrip("0")
    if len(digits) > len(str(maximum)) or int(digits) > maximum:
        return None
    return int(digits)


# ---------------------------------------------------------------------------
# Subprocess output
# ---------------------------------------------------------------------------


def limit_output(text: str) -> str:
    """Return at most ``_OUTPUT_LIMIT_BYTES`` bytes of ``text`` (UTF-8).

    Decoding the cut with ``errors="ignore"`` drops the trailing bytes of a
    character the cut split, so a multi-byte character is never severed and no
    U+FFFD replacement character is emitted.

    Args:
        text: The text to cap.

    Returns:
        The original text when it fits the budget. Otherwise the prefix up to
        the last newline inside the first ``_OUTPUT_LIMIT_BYTES`` bytes, with
        that newline dropped; when no usable newline exists (a single long
        line, or the only newline at byte 0), the prefix up to the last whole
        character.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= _OUTPUT_LIMIT_BYTES:
        return text

    head = encoded[:_OUTPUT_LIMIT_BYTES]
    last_newline = head.rfind(b"\n")
    # Require the newline past byte 0 so a leading-newline single line still
    # relays its content instead of collapsing to an empty string.
    if last_newline > 0:
        return head[:last_newline].decode("utf-8")

    return head.decode("utf-8", errors="ignore")


def stderr_text_of(error: object) -> str:
    """The diagnostics a failed child process wrote to its output streams.

    ``subprocess.CalledProcessError`` and ``TimeoutExpired`` attach the child's
    captured output separately from the exception message, which carries
    ``Command '...' returned non-zero exit status`` noise. Preferring the raw
    stderr keeps the child's own diagnostics — the text a caller classifies
    the failure on — instead of that wrapper noise.

    Stdout is the fallback because some tools explain a failure there instead
    (git's "nothing to commit", a commit hook's rejection message), leaving
    stderr an empty or whitespace-only string.

    Args:
        error: The caught value.

    Returns:
        The trimmed stderr when it is present and non-blank, else the trimmed
        stdout on the same terms, else the message.
    """
    for stream_name in ("stderr", "stdout"):
        stream = getattr(error, stream_name, None)
        if isinstance(stream, str) and stream.strip():
            return stream.strip()
    return str(error)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def platform_env(variables: Mapping[str, str]) -> dict[str, str]:
    """Spell each variable's name the way the platform tells names apart.

    Windows ignores the case of a name, so there every name is upper-cased, as
    ``os.environ`` holds it; elsewhere a name is kept as written.

    Args:
        variables: The values, keyed by variable name.

    Returns:
        A new mapping. Of two names the platform does not tell apart, the later
        one's value is kept.
    """
    if sys.platform == "win32":
        return {name.upper(): value for name, value in variables.items()}
    return dict(variables)


def env_with(variables: Mapping[str, str]) -> dict[str, str]:
    """Lay ``variables`` over the environment this process holds.

    Args:
        variables: The values to add or replace, keyed by variable name.

    Returns:
        A new environment, its names spelled as :func:`platform_env` spells them.
    """
    return platform_env(os.environ) | platform_env(variables)


def otlp_traces_url(endpoint: str | None = None) -> str | None:
    """Resolve the URL spans are posted to, as the OTLP exporter's environment precedence does.

    An explicit endpoint wins, then ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` as
    written, then ``OTEL_EXPORTER_OTLP_ENDPOINT``; a base endpoint is joined
    with the traces path. Every endpoint is trimmed of surrounding whitespace,
    and one left blank counts as unset; a blank explicit endpoint still wins,
    so it reads no variable.

    Args:
        endpoint: The OTLP base endpoint passed in, or ``None`` to read the
            environment.

    Returns:
        The traces URL, or ``None`` when no endpoint is configured.
    """
    if endpoint is None:
        traces_endpoint = os.environ.get(TRACES_ENDPOINT_ENV, "").strip()
        if traces_endpoint:
            return traces_endpoint
        endpoint = os.environ.get(ENDPOINT_ENV)
    base = (endpoint or "").strip()
    if not base:
        return None
    return f"{base.removesuffix('/')}/{_OTLP_TRACES_PATH}"


def color_from_env() -> bool | None:
    """The color preference the environment declares, or ``None`` to defer to the caller.

    One precedence rule, shared by every color surface so they never disagree:
    ``FORCE_COLOR`` (any value but ``0``/``false``/empty) forces color on even
    when ``NO_COLOR`` is also present; ``FORCE_COLOR`` set to a rejected value
    (``0``/``false``/empty) explicitly disables color — this must override
    Rich's presence-based detection which treats any ``FORCE_COLOR`` as "on";
    ``NO_COLOR`` (present, any value) then forces it off; with neither the
    answer is ``None`` so the caller decides from the stream's own TTY state.

    Returns:
        ``True`` for forced color, ``False`` for suppressed color, or ``None``
        when neither environment variable is set.
    """
    force_color = os.environ.get("FORCE_COLOR")
    if force_color is not None:
        return force_color.lower() not in {"", "0", "false"}
    if "NO_COLOR" in os.environ:
        return False
    return None


def is_tty(stream: object) -> bool:
    """Whether ``stream`` reports itself as an interactive terminal."""
    isatty = getattr(stream, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def stream_color_from_env(stream: object) -> bool:
    """Whether ``stream`` carries color when no flag decides it.

    Args:
        stream: The output stream whose TTY status is the fallback.

    Returns:
        What :func:`color_from_env` declares, or the stream's own TTY status
        when the environment declares nothing.
    """
    declared = color_from_env()
    return declared if declared is not None else is_tty(stream)


# ---------------------------------------------------------------------------
# Stream writes
# ---------------------------------------------------------------------------


def write_and_flush(stream: IO[str], data: str) -> None:
    """Write ``data`` to ``stream`` and flush it so an immediate exit cannot truncate it."""
    stream.write(data)
    stream.flush()


def is_broken_pipe(error: BaseException) -> bool:
    """Whether ``error`` is a write to a pipe whose reading end has closed.

    POSIX reports it as ``BrokenPipeError``. Windows reports it as a plain
    ``OSError`` with ``EINVAL``: the C runtime maps the ``ERROR_NO_DATA`` a write
    to a closed pipe fails with onto that errno, so no ``BrokenPipeError`` is
    ever raised there.

    Args:
        error: The exception a stream write or flush raised.

    Returns:
        ``True`` when ``error`` means the pipe's reader is gone.
    """
    if isinstance(error, BrokenPipeError):
        return True
    return sys.platform == "win32" and isinstance(error, OSError) and error.errno == errno.EINVAL


_ERROR_INVALID_NAME = 123


def is_invalid_name_error(error: OSError) -> bool:
    """Whether Windows refused a path for holding a character file names forbid there.

    Args:
        error: The failure a filesystem call raised.

    Returns:
        ``True`` for Windows error 123, so always ``False`` elsewhere, where
        ``OSError`` carries no ``winerror``.
    """
    return getattr(error, "winerror", None) == _ERROR_INVALID_NAME


def point_stream_at_devnull(stream: IO[str]) -> None:
    """Redirect ``stream``'s file descriptor to devnull; a stream without one is left alone.

    The interpreter flushes a stream's unwritten buffer at shutdown. After a
    failed write that flush would fail again and turn the exit status into 120;
    a devnull descriptor lets it succeed.

    Args:
        stream: The stream whose descriptor is redirected.
    """
    try:
        fd = stream.fileno()
    except io.UnsupportedOperation:
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
    finally:
        os.close(devnull)


def warn_to_stderr(message: str) -> None:
    """Default :data:`WarnSink` for callers called without an explicit one.

    Args:
        message: The text to write to stderr, followed by a newline.
    """
    sys.stderr.write(f"{message}\n")


def warn_skip(warn: WarnSink, subject: str, tail: str) -> None:
    """Send a ``warning: skipping <subject><tail>`` warning.

    Args:
        warn: The sink that receives the warning.
        subject: What is being skipped, e.g. ``'run of "my-bench"'``. Any name it
            quotes must already be JSON-escaped, so a line terminator in it cannot
            split the warning.
        tail: The reason, starting with the text that joins it to the subject,
            e.g. ``" with missing name"``.
    """
    warn(f"warning: skipping {subject}{tail}")


def os_error_reason(error: Exception) -> str:
    """Why a filesystem call failed, for a message that names the path itself.

    An ``OSError`` raised by the OS carries ``strerror`` (``"Permission
    denied"``), which reads cleanly after a message that already names the
    path. One raised with a bare message has no ``strerror``, so its message is
    the reason, as it is for any other error.

    Args:
        error: The failure to describe.

    Returns:
        The OS's wording when it gave one, else the error's message.
    """
    return (isinstance(error, OSError) and error.strerror) or str(error)


def is_regular_file(path: Path) -> bool | OSError:
    """Whether ``path`` leads to a regular file, without raising.

    Args:
        path: The path to check; symlinks are followed.

    Returns:
        ``False`` when nothing is there or something else is, and the error
        when the path could not be checked.
    """
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        # A ValueError is a path no file can have, such as one holding a NUL.
        return False
    except OSError as error:
        return error


def error_message(error: BaseException) -> str:
    """The message of ``error``, with any path it names written as given.

    ``str()`` of an ``OSError`` that names a path writes the path as a Python
    string literal, which doubles every backslash of a Windows path. Here the
    OS's reason is followed by the path as given, or by both paths, joined by
    ``->``, of a two-path call such as a rename. Any other error keeps its
    message.

    Args:
        error: The failure to describe.

    Returns:
        The message to show the user.
    """
    if not isinstance(error, OSError) or error.filename is None:
        return str(error)
    paths = [error.filename] if error.filename2 is None else [error.filename, error.filename2]
    return f"{os_error_reason(error)}: {' -> '.join(str(path) for path in paths)}"


# ---------------------------------------------------------------------------
# Callback and file helpers
# ---------------------------------------------------------------------------


def fan_out[E](
    subscribers: Iterable[Callable[[E], None]],
    on_error: Callable[[Exception], None],
) -> Callable[[E], None]:
    """Build a callback that dispatches each event to every subscriber in order.

    Every subscriber receives the identical event object. A subscriber that
    raises never silences the others: its exception goes to ``on_error`` and
    dispatch continues with the next subscriber. With no subscribers the
    callback is a no-op.

    Args:
        subscribers: The callbacks to dispatch each event to, in call order.
            They are snapshotted when ``fan_out`` is called.
        on_error: The sink that receives each exception a subscriber raises.

    Returns:
        A callback that dispatches each event to all subscribers.
    """
    subs = tuple(subscribers)

    def dispatch(event: E) -> None:
        for subscriber in subs:
            try:
                subscriber(event)
            except Exception as error:  # noqa: BLE001 - reported through on_error; one failure must not break the chain
                on_error(error)

    return dispatch


# Requested for a file that did not exist; the umask filters it, as for a plain write.
_NEW_FILE_MODE = 0o666


def write_text_atomic(path: Path, text: str) -> None:
    """Replace *path* with *text*, encoded as UTF-8, as :func:`write_bytes_atomic` does.

    Args:
        path: The file to write. Its directory must already exist.
        text: The content to write.

    Raises:
        OSError: When the temporary file cannot be created, written, synced,
            or renamed over *path*.
    """
    write_bytes_atomic(path, text.encode("utf-8"))


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Replace *path* with *data* in one atomic step.

    The data goes to a temporary sibling that is flushed and fsynced before it
    is renamed over *path*, so a reader sees either the previous content or the
    full new content. On failure *path* is left untouched and the temporary
    file is removed.

    The file ends up with the mode a plain write would leave: an existing
    *path* keeps its mode, and a new one gets ``0o666`` filtered by the umask.
    The temporary file is never more permissive than an existing *path*, so
    the new content is not readable by anyone the old content was closed to.

    Args:
        path: The file to write. Its directory must already exist.
        data: The content to write.

    Raises:
        OSError: When the temporary file cannot be created, written, synced,
            or renamed over *path*.
    """
    try:
        target_mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        target_mode = None
    tmp_path = _synced_temp_sibling(
        path, data, _NEW_FILE_MODE if target_mode is None else target_mode
    )
    try:
        if target_mode is not None:
            # Restores the bits the umask removed from the requested mode.
            tmp_path.chmod(target_mode)
        tmp_path.replace(path)
    except BaseException:
        # The original error is what the caller needs; a failed cleanup must not mask it.
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


# Errors a filesystem without hard links returns from link(2). They say nothing
# about the target, so creation falls back to writing it directly.
_HARD_LINKS_REFUSED = frozenset({errno.EPERM, errno.ENOTSUP, errno.ENOSYS})

# What Windows returns from CreateHardLink on a volume without hard links
# (exFAT). CPython maps it to EINVAL, which other causes share, so the Windows
# code itself is what marks the refusal.
_ERROR_INVALID_FUNCTION = 1


def _refuses_hard_links(error: OSError) -> bool:
    if error.errno in _HARD_LINKS_REFUSED:
        return True
    # winerror exists only on Windows builds of CPython.
    return sys.platform == "win32" and getattr(error, "winerror", None) == _ERROR_INVALID_FUNCTION


def create_text_atomic(path: Path, text: str) -> None:
    """Create *path* holding *text*, encoded as UTF-8, unless something is already there.

    The text goes to a temporary sibling that is flushed and fsynced, then
    hard-linked to *path*. Unlike a rename, the link never replaces an entry
    that appeared after the caller looked, so a reader sees either no file or
    the full content. The new file gets ``0o666`` filtered by the umask. The
    temporary file is removed whether or not the link succeeds.

    On a filesystem that refuses hard links, *path* is instead created
    exclusively and written in place. It still never replaces an existing
    entry, and a failed write removes the partial file, but a reader may see
    *path* before it holds the full content.

    Args:
        path: The file to create. Its directory must already exist.
        text: The content to write.

    Raises:
        FileExistsError: When an entry already exists at *path*; it is left
            untouched.
        OSError: When the temporary file cannot be created, written, synced,
            or linked to *path*, or when the direct write fails.
    """
    data = text.encode("utf-8")
    tmp_path = _synced_temp_sibling(path, data, _NEW_FILE_MODE)
    try:
        os.link(tmp_path, path)
    except OSError as error:
        if not _refuses_hard_links(error):
            raise
    else:
        return
    finally:
        # Once linked, *path* already holds the full content: a stray temporary
        # file is a lesser harm than reporting a write that happened as failed.
        with contextlib.suppress(OSError):
            tmp_path.unlink()
    _create_synced(path, data, _NEW_FILE_MODE)


def _synced_temp_sibling(path: Path, data: bytes, mode: int) -> Path:
    tmp_path = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    _create_synced(tmp_path, data, mode)
    return tmp_path


def _create_synced(path: Path, data: bytes, mode: int) -> None:
    # Opened directly rather than through tempfile, which forces 0o600: here the
    # kernel applies the umask to the requested mode, and reading the umask any
    # other way means changing it for the whole process. Requesting the target's
    # own mode at creation is what keeps the content out of a wider file; a
    # chmod after the write would leave it exposed until then.
    #
    # The write goes through the handle that created the file: the umask may
    # strip owner-write, so reopening the file by name can be refused.
    #
    # A file that already holds the name is not this call's to remove, so the
    # cleanup below runs only once the exclusive creation has succeeded.
    created = False
    try:
        with open(path, "xb", opener=lambda name, flags: os.open(name, flags, mode)) as file:
            created = True
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        if created:
            # The original error is what the caller needs; a failed cleanup must not mask it.
            with contextlib.suppress(OSError):
                path.unlink()
        raise


# ---------------------------------------------------------------------------
# Durations and ETAs
# ---------------------------------------------------------------------------

# format_duration reports elapsed time and floors to whole seconds while always
# keeping a zero remainder ("1m 0s"). It and the progress bar's media-player
# clock ("07:45", "1:07:45") build on the tier splits below, which the CLI's
# timestamp and ETA formatters share.


@dataclass(frozen=True, slots=True)
class SamplingEta:
    """Remaining-time estimate built from the average of finished passes.

    A pure value: it accumulates finished-pass durations and divides them over
    the work that is left.

    Attributes:
        total: Passes the run expects in all.
        completed: Passes finished so far; every one of them contributed a
            sample to ``total_time_ms``.
        total_time_ms: Sum of the sampled durations, in milliseconds.
    """

    total: int
    completed: int = 0
    total_time_ms: float = 0.0

    @property
    def eta_ms(self) -> float | None:
        """Estimate the milliseconds of work left from the passes finished so far.

        Returns:
            The average finished-pass duration multiplied by the passes that
            remain, or None while no pass has finished and once nothing remains.
        """
        remaining = self.total - self.completed
        if remaining <= 0 or self.completed == 0:
            return None
        return (self.total_time_ms / self.completed) * remaining

    def advanced(self, duration_ms: float) -> Self:
        """Return a copy that counts one more finished pass.

        Args:
            duration_ms: Duration of the pass that just finished, in milliseconds.

        Returns:
            A new estimate; this one is left unchanged.
        """
        return replace(
            self,
            completed=self.completed + 1,
            total_time_ms=self.total_time_ms + duration_ms,
        )


def hours_minutes_seconds(total_seconds: int) -> tuple[int, int, int]:
    """Split a whole-second count into clock tiers.

    Args:
        total_seconds: The duration in whole seconds.

    Returns:
        ``(hours, minutes, seconds)``, where minutes and seconds stay below 60
        and hours are unbounded.
    """
    minutes, seconds = divmod(total_seconds, SECONDS_PER_MINUTE)
    hours, minutes = divmod(minutes, _MINUTES_PER_HOUR)
    return hours, minutes, seconds


def floored_clock_tiers(ms: float) -> tuple[int, int, int]:
    """Clamp a negative elapsed input to zero, floor to whole seconds, and split into tiers."""
    return hours_minutes_seconds(math.floor(max(0.0, ms) / MS_PER_SECOND))


def minutes_to_ms(minutes: float) -> int:
    """Convert minutes to milliseconds, truncating toward zero via ``int()``."""
    return int(minutes * MS_PER_MINUTE)


def format_duration(ms: float) -> str:
    """Format an elapsed duration, flooring to whole seconds.

    Uses at most two tiers and always shows a zero remainder in the lower tier
    (``60_000`` renders ``"1m 0s"``, ``3_600_000`` renders ``"1h 00m"``).  The
    hour tier zero-pads the minute remainder to two digits.

    Args:
        ms: The elapsed duration in milliseconds.

    Returns:
        The formatted duration string (e.g. ``"5s"``, ``"1m 0s"``, ``"1h 00m"``).
    """
    hours, minutes, seconds = floored_clock_tiers(ms)

    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_time_left(remaining_ms: float, max_minutes: float) -> str:
    """Format how much of a session's time budget is left, as the agent reads it.

    Args:
        remaining_ms: Milliseconds left until the deadline.
        max_minutes: The budget's total, in minutes.

    Returns:
        The ``"<remaining> left of <total>m"`` line.
    """
    return f"{format_duration(remaining_ms)} left of {max_minutes:g}m"


def now_ns() -> int:
    """Nanoseconds since the epoch, the unit every log record and event stamps with."""
    return time.time_ns()


def now_ms() -> int:
    """Milliseconds since the epoch, for budgets, deadlines, and log-file names."""
    return int(time.time() * MS_PER_SECOND)


def monotonic_ms() -> float:
    """Milliseconds from an arbitrary, ever-increasing reference point.

    Unaffected by system clock adjustments (NTP corrections, DST shifts), so
    bracketing a measurement's start and end with this instead of
    :func:`now_ms` cannot yield a skewed or negative duration.

    Returns:
        Milliseconds as a float, comparable only with other
        :func:`monotonic_ms` readings.
    """
    return time.perf_counter() * MS_PER_SECOND


def read_sidecar[Model: BaseModel](path: Path, model: type[Model]) -> Model | None:
    """Read and validate one JSON sidecar file.

    A sidecar is advisory state another process may be rewriting or may have
    left behind, so a file that cannot be used is not an error.

    Args:
        path: The sidecar file to read.
        model: The pydantic model the file's JSON must validate against.

    Returns:
        The validated model, or ``None`` when the file is missing, unreadable,
        not UTF-8, or does not validate.
    """
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, OSError, UnicodeDecodeError):
        return None


def remove_sidecar(path: Path, label: str, warn: WarnSink) -> None:
    """Remove one sidecar file, best-effort.

    A missing file is a silent success, and a refused removal is never raised.

    Args:
        path: The sidecar file to remove.
        label: What the file is, as the warning names it.
        warn: Sink that receives the message when the removal fails.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        warn(f"warning: could not remove the {label} {path}: {error}")


# Rendering pydantic ``ErrorDetails`` as worded problems: a dotted location, and the
# expected-shape phrase an error's ``type`` and ``ctx`` imply.

NON_BLANK_PATTERN = r"[^\s\x1c-\x1f]"
"""String ``pattern`` constraint that rejects a blank value: empty or whitespace-only.

pydantic's regex engine reads ``\\s`` as the Unicode ``White_Space`` property, which
leaves out the information separators U+001C-U+001F that ``str.strip`` removes as
whitespace; the pattern names them so a string of them is blank too. Check a value
outside a pydantic model with :func:`is_blank`, which runs this same pattern, never
with ``str.strip``.
"""

_NON_BLANK_STR: TypeAdapter[str] = TypeAdapter(Annotated[str, Field(pattern=NON_BLANK_PATTERN)])


def is_blank(value: str) -> bool:
    """Tell whether ``value`` is blank, as a :data:`NON_BLANK_PATTERN` field would judge it.

    Args:
        value: The string to check.

    Returns:
        Whether ``value`` is empty or holds only whitespace. A lone surrogate, which
        stands for a byte that is not UTF-8, is not whitespace.
    """
    try:
        _NON_BLANK_STR.validate_python(value)
    except ValidationError as error:
        # pydantic refuses a lone surrogate before it tries the pattern, so only a
        # pattern mismatch means blank.
        return error.errors()[0]["type"] == "string_pattern_mismatch"
    return False


VALUE_ERROR_PREFIX = "Value error, "
"""Prefix pydantic prepends to a model validator's ``ValueError`` message."""

_TYPE_PHRASES: dict[str, str] = {
    "int_type": "an integer",
    "float_type": "a number",
    "finite_number": "a number",
    "string_type": "a string",
    # NON_BLANK_PATTERN is the only pattern a field carries.
    "string_pattern_mismatch": "a non-empty string",
    "bool_type": "a boolean",
    "dict_type": "an object",
    "dataclass_type": "an object",
    "model_type": "an object",
    "list_type": "an array",
    "tuple_type": "an array",
}

# Templates filled from the error ``ctx``, which carries the constraint's own value.
_CONSTRAINT_PHRASES: dict[str, str] = {
    "greater_than": "a number above {gt}",
    "greater_than_equal": "a number at or above {ge}",
    "less_than_equal": "a number at or below {le}",
    "literal_error": "{expected}",
}


def _needs_quoting(part: str) -> bool:
    """Whether a location part would not read back as itself unquoted.

    An empty part would vanish into a bare dot; a part carrying a dot, a quote,
    or whitespace would read as a deeper path (or a truncated one) than the
    writer actually named; a character that does not print, such as NUL or the
    start of a terminal escape sequence, would not show at all.

    Args:
        part: One segment of an error location.

    Returns:
        Whether the part needs quoting to survive a round-trip.
    """
    return part == "" or any(
        char in '."' or char.isspace() or not char.isprintable() for char in part
    )


def describe_key(loc: tuple[str | int, ...]) -> str:
    """Join an error location into a dotted key path.

    Parts that would be misread bare are quoted with :func:`json.dumps`, which
    also escapes the quotes, backslashes, line terminators and control characters
    a part may carry, so the rendered path stays on one line and prints as text.

    Args:
        loc: The error location parts to join; a list index is written as its
            digits.

    Returns:
        The dot-joined key path.
    """
    parts = (str(part) for part in loc)
    return ".".join(json.dumps(part) if _needs_quoting(part) else part for part in parts)


def phrase_for_error(error: ErrorDetails) -> str:
    """Describe the value shape a pydantic error says was expected.

    The phrase is derived from the error ``type`` and its ``ctx`` constraint
    values alone, so every field sharing a constraint shares its wording.

    Args:
        error: The pydantic error detail to describe.

    Returns:
        The phrase that completes ``expected ...``, such as ``"an integer"`` or
        ``"a number at or above 1"``, or ``"a valid value"`` when the error
        type implies no shape (``missing``, or any type not mapped here).
    """
    error_type = error["type"]
    ctx = error.get("ctx", {})
    if error_type in _CONSTRAINT_PHRASES:
        # Pydantic reports a bound on a float field as a float, so ``gt=0`` arrives as
        # ``0.0``; print a whole bound as its integer. Never reach for ``:g`` here: it
        # turns an integer cap like 2**53 - 1 into exponent notation.
        bounds = {key: coerce_integer(value) for key, value in ctx.items()}
        return _CONSTRAINT_PHRASES[error_type].format_map(bounds)
    return _TYPE_PHRASES.get(error_type, "a valid value")


def _keep_integer(value: object, handler: ValidatorFunctionWrapHandler) -> float:
    number: float = handler(value)
    # Strict float validation widens an int to float; the int is kept so a
    # whole-number reading is written back as ``42``, not ``42.0``.
    return value if isinstance(value, int) else number


Number = Annotated[float, Strict(), Field(allow_inf_nan=False), WrapValidator(_keep_integer)]
"""A finite JSON number; strict, so ``bool`` is rejected as JavaScript's ``typeof`` would.

``NaN``, either infinity, and an integer too large to convert to a float are rejected.
"""
