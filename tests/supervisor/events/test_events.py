"""Behavioral tests for the supervisor event vocabulary and helpers.

Events are frozen pydantic models whose base ``_EventModel`` carries a per-event
``type`` discriminator and ``at: int`` (nanoseconds since epoch). The
``to_json_line`` tests pin the escaped U+2028 line separator, the escape of every
non-ASCII character when the event holds a lone surrogate, and a NaN or
infinite float nested in a free-form payload written as ``null`` on that
fallback path; ``event_from_wire`` inverts it and returns ``None`` for anything
it cannot reconstruct; ``combine_observers`` sends every observer failure to its
warn sink.

The event-log writer, ``create_event_log_writer``, appends one ``to_json_line``
line per event to a log file; its tests pin the file-writing side effects, the
lazy directory creation (including re-creation after the directory is removed),
and the failure surface, alongside the up-front write check
``probe_event_log_path``.
"""

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel

from gymrat.errors import GymratError
from gymrat.supervisor.events import (
    SessionObserver,
    TextDeltaEvent,
    ToolStartEvent,
    UsageUpdateEvent,
    combine_observers,
    create_event_log_writer,
    event_from_wire,
    probe_event_log_path,
    to_json_line,
)
from gymrat.utils import loads_strict_json
from tests.supervisor._fixtures import (
    make_launch,
    raising_observer,
    read_log_lines,
)

# ---------------------------------------------------------------------------
# to_json_line — escaping and non-finite floats
# ---------------------------------------------------------------------------

#: Text holding a lone surrogate, which forces the ASCII-escaping fallback
#: serializer, next to a raw non-ASCII character it must escape.
_SURROGATE_TEXT = "café \ud800"


class _Limit(BaseModel):
    """A model nested in a free-form payload: JSON mode keeps its float field's NaN/inf."""

    max: float


def test_to_json_line_when_text_holds_a_line_separator_does_escape_it():
    event = TextDeltaEvent(at=5_000_000_000, chunk="a\u2028b")

    line = to_json_line(event)

    assert "\\u2028" in line
    assert json.loads(line)["chunk"] == "a\u2028b"


def test_to_json_line_when_lone_surrogate_beside_nested_non_finite_floats_does_write_ascii_with_null_numbers():
    event = ToolStartEvent(
        at=2_000_000_000,
        tool_use_id="t1",
        tool_name="Probe",
        input={"weights": [float("nan"), 1.5, float("-inf")], "limit": _Limit(max=float("inf"))},
        input_summary=_SURROGATE_TEXT,
    )

    line = to_json_line(event)

    assert line.isascii()
    assert loads_strict_json(line) == {
        "type": "tool_start",
        "at": 2_000_000_000,
        "tool_use_id": "t1",
        "tool_name": "Probe",
        "input": {"weights": [None, 1.5, None], "limit": {"max": None}},
        "input_summary": _SURROGATE_TEXT,
    }


def test_to_json_line_when_a_lone_surrogate_sits_in_an_input_key_does_write_the_event():
    event = ToolStartEvent(
        at=2_000_000_000,
        tool_use_id="t1",
        tool_name="Probe",
        input={_SURROGATE_TEXT: Path("bench")},
        input_summary="probe",
    )

    line = to_json_line(event)

    assert line.isascii()
    assert json.loads(line)["input"] == {_SURROGATE_TEXT: "bench"}


# ---------------------------------------------------------------------------
# event_from_wire — snake_case wire
# ---------------------------------------------------------------------------


def test_event_from_wire_when_given_serialized_launch_does_reconstruct_it():
    event = make_launch()

    reconstructed = event_from_wire(json.loads(to_json_line(event)))

    assert reconstructed == event


def _launch_wire_keyed_by_field_name() -> dict[str, object]:
    """A serialized launch event carrying ``schema_version`` in place of its ``schema`` alias."""
    wire = json.loads(to_json_line(make_launch()))
    wire["schema_version"] = wire.pop("schema")
    return wire


@pytest.mark.parametrize(
    "obj",
    [
        pytest.param([1, 2, 3], id="non-dict-list"),
        pytest.param(_launch_wire_keyed_by_field_name(), id="launch-keyed-by-field-name"),
        pytest.param({"at": 1}, id="missing-type"),
        pytest.param(
            {"type": "usage_update", "at": 6_000_000_000, "cost_usd": 0.01, "schema": 1},
            id="schema-on-non-launch-event",
        ),
    ],
)
def test_event_from_wire_when_input_unrecognized_does_return_none(obj: object):
    reconstructed = event_from_wire(obj)

    assert reconstructed is None


# ---------------------------------------------------------------------------
# combine_observers
# ---------------------------------------------------------------------------


_OBSERVER_FAILURE = "observer failure"


def test_combine_observers_when_an_observer_raises_does_send_the_failure_to_the_sink():
    messages: list[str] = []
    combined = combine_observers(raising_observer(_OBSERVER_FAILURE), warn=messages.append)

    combined(UsageUpdateEvent(at=1_000_000_000, cost_usd=0.01))

    assert [_OBSERVER_FAILURE in message for message in messages] == [True]


# ---------------------------------------------------------------------------
# create_event_log_writer
# ---------------------------------------------------------------------------


def test_create_event_log_writer_when_created_does_not_create_the_parent_before_a_write(
    tmp_path: Path,
):
    log_path = tmp_path / "nested" / "events.jsonl"

    create_event_log_writer(log_path)

    assert not log_path.parent.exists()


def _removed_after_a_write(tmp_path: Path) -> tuple[SessionObserver, Path]:
    """A writer whose parent directory is removed after its first write."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_path = log_dir / "events.jsonl"
    writer = create_event_log_writer(log_path)
    writer(UsageUpdateEvent(at=1_000_000_000_000, cost_usd=0.01))
    shutil.rmtree(log_dir)
    return writer, log_path


def test_create_event_log_writer_when_parent_missing_does_create_it_on_write(tmp_path: Path):
    writer, log_path = _removed_after_a_write(tmp_path)
    event = UsageUpdateEvent(at=2_000_000_000_000, cost_usd=0.02)

    writer(event)

    assert read_log_lines(log_path) == [json.loads(to_json_line(event))]


def test_create_event_log_writer_when_write_fails_does_raise_gymrat_error_naming_path_from_os_error(
    tmp_path: Path,
):
    log_path = tmp_path / "a-directory"
    log_path.mkdir()
    writer = create_event_log_writer(log_path)

    with pytest.raises(GymratError, match=re.escape(str(log_path))) as exc_info:
        writer(UsageUpdateEvent(at=1_000_000_000_000, cost_usd=0.01))

    assert isinstance(exc_info.value.__cause__, OSError)


# ---------------------------------------------------------------------------
# probe_event_log_path — up-front write check
# ---------------------------------------------------------------------------


def _log_under_a_file(tmp_path: Path) -> Path:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("I am a file", encoding="utf-8")
    return blocker / "events.jsonl"


def _log_at_a_directory(tmp_path: Path) -> Path:
    log_path = tmp_path / "a-directory"
    log_path.mkdir()
    return log_path


@pytest.mark.parametrize(
    "build_log_path",
    [
        pytest.param(_log_under_a_file, id="parent-is-a-file"),
        pytest.param(_log_at_a_directory, id="path-is-a-directory"),
    ],
)
def test_probe_event_log_path_when_not_writable_does_raise_gymrat_error_naming_path_from_os_error(
    tmp_path: Path, build_log_path: Callable[[Path], Path]
):
    log_path = build_log_path(tmp_path)

    with pytest.raises(GymratError, match=re.escape(str(log_path))) as exc_info:
        probe_event_log_path(log_path)

    assert isinstance(exc_info.value.__cause__, OSError)


def test_probe_event_log_path_when_parent_missing_does_create_it(tmp_path: Path):
    log_path = tmp_path / "nested" / "events.jsonl"

    probe_event_log_path(log_path)

    assert log_path.parent.is_dir()
