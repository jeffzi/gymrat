"""Tests for the generated event docs: schemas, AsyncAPI, reference, writer, drift.

``render_json_schemas()`` builds two draft 2020-12 JSON Schema documents, one
for every ``SessionLogRecord`` member and one for every ``SessionEvent``
member, each discriminated on the ``type`` field. ``render_asyncapi(schemas)``
builds an AsyncAPI 3.0.0 document from them: two channels, their messages,
four receive operations, a shared envelope trait, and component messages that
reference the sibling JSON Schema files. ``render_reference(schemas)`` returns
the Markdown reference with a generated-file banner, per-log sections, field
tables, nested-object subsections, and a closing Readers section.

``render_all()`` maps repo-relative paths to the text of the four generated
artifacts, ``write_all(root)`` writes them, and ``python -m gymrat.event_docs``
invokes ``write_all`` against the repo root; ``main()`` renders a
``GymratError`` like the CLI. The drift test regenerates every artifact in
memory and asserts each matches its committed file byte for byte; a mismatch
tells the reader to run ``task schemas``.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel

from gymrat.errors import TOOL_FAILURE_EXIT_CODE, GymratError
from gymrat.event_docs import (
    READERS,
    main,
    render_all,
    render_asyncapi,
    render_json_schemas,
    render_reference,
    write_all,
)
from gymrat.session.paths import repository_lookup_error
from gymrat.session.records import IterationRecord, SessionLogRecord, parse_record, record_to_wire
from gymrat.supervisor.events import (
    LaunchEvent,
    SessionEvent,
    event_from_wire,
)
from tests._cli import no_color_env
from tests._git import refuse_git_lookups
from tests._imports import loaded_under, modules_imported_by
from tests.session.records._fixtures import stop_record
from tests.session.records._wire import (
    COMMAND_RECORD,
    COMMAND_RECORD_SUCCESS,
    SESSION_RECORD,
    nested_with,
    omitting,
    patching,
)
from tests.supervisor._fixtures import make_launch


def _md_section(md: str, start_marker: str | None, stop_pattern: str | None) -> str:
    """Slice one section out of a Markdown document.

    Args:
        md: The Markdown text to slice.
        start_marker: Text the slice starts at; ``None`` starts at the top.
        stop_pattern: Regular expression whose first match after the start ends
            the slice; ``None`` runs to the end.

    Returns:
        The text from the start marker up to, not including, the stop match.

    Raises:
        ValueError: When ``start_marker`` is absent, instead of returning a wrong slice.
    """
    start = md.index(start_marker) if start_marker is not None else 0
    stop = re.compile(stop_pattern).search(md, start + 1) if stop_pattern is not None else None
    return md[start:] if stop is None else md[start : stop.start()]


_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class _Channel:
    schema_index: int
    members: tuple[type[BaseModel], ...]


#: The session-log channel: ``SessionLogRecord`` members, first schema of ``render_json_schemas()``.
_SESSION_LOG = _Channel(0, get_args(SessionLogRecord.__value__))
#: The supervisor-log channel: ``SessionEvent`` members, second schema of ``render_json_schemas()``.
_SUPERVISOR_LOG = _Channel(1, get_args(SessionEvent))
_CHANNELS = (_SESSION_LOG, _SUPERVISOR_LOG)


def _wire_type(model: type[BaseModel]) -> str:
    return get_args(model.model_fields["type"].annotation)[0]


# ---------------------------------------------------------------------------
# write_all
# ---------------------------------------------------------------------------


def test_write_all_when_called_does_write_each_artifact_nonempty_at_its_path(tmp_path: Path):
    paths = write_all(str(tmp_path))

    assert sorted(paths) == sorted(tmp_path / rel for rel in render_all())
    assert [path for path in paths if path.stat().st_size == 0] == []


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------


def test_main_module_when_run_does_print_each_written_path(
    create_scratch_repo: Callable[[], str],
):
    root = Path(create_scratch_repo())

    result = subprocess.run(
        [sys.executable, "-m", "gymrat.event_docs"],
        cwd=root,
        env=no_color_env(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"stderr: {result.stderr}"
    written = [Path(line).resolve() for line in result.stdout.splitlines()]
    assert sorted(written) == sorted((root / rel).resolve() for rel in render_all())


# ---------------------------------------------------------------------------
# drift gate
# ---------------------------------------------------------------------------


def _committed_schema_files() -> set[str]:
    schemas_dir = _REPO_ROOT / "schemas"
    return {
        path.relative_to(_REPO_ROOT).as_posix() for path in schemas_dir.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("rel_path", sorted(set(render_all()) | _committed_schema_files()))
def test_render_all_when_compared_to_committed_artifacts_does_match_byte_for_byte(rel_path: str):
    committed = _REPO_ROOT / rel_path

    expected_content = render_all().get(rel_path)

    assert expected_content is not None, (
        f"{rel_path} is not produced by render_all(). Delete it, then run `task schemas`."
    )
    assert committed.is_file(), (
        f"{rel_path} does not exist on disk. Run `task schemas` to generate it."
    )
    assert committed.read_text(encoding="utf-8") == expected_content, (
        f"{rel_path} is stale — committed file differs from render_all() output. "
        "Run `task schemas` to regenerate."
    )


# ---------------------------------------------------------------------------
# supervisor events — the schema accepts and rejects what event_from_wire does
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"at": 1}, id="missing-type"),
        pytest.param({"type": "compaction", "at": 1}, id="compaction"),
        pytest.param({"type": "compaction", "at": 1, "schema": 1}, id="schema-key-off-launch"),
        pytest.param(
            json.loads(make_launch(at=1, head_sha="abc123", max_minutes=60).model_dump_json()),
            id="launch-with-schema",
        ),
    ],
)
def test_render_json_schemas_when_supervisor_payload_validated_does_agree_with_event_from_wire(
    payload: dict[str, Any],
):
    supervisor_log = render_json_schemas()[_SUPERVISOR_LOG.schema_index]
    validator = Draft202012Validator(supervisor_log)

    schema_accepts = validator.is_valid(payload)

    assert schema_accepts == (event_from_wire(payload) is not None)


# ---------------------------------------------------------------------------
# session records — the session-log schema accepts and rejects what parse_record does
# ---------------------------------------------------------------------------


def _parses(record: object) -> bool:
    try:
        parse_record(record)
    except GymratError:
        return False
    return True


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(
            nested_with(SESSION_RECORD, "config", hooks={"after": "\x1c\x1f"}),
            id="hook-information-separators",
        ),
        pytest.param(
            patching(record_to_wire(stop_record()), {"message": "\x1d"}),
            id="stop-message-information-separator",
        ),
        pytest.param(
            patching(COMMAND_RECORD_SUCCESS, {"reason": "budget-exceeded"}),
            id="command-success-with-reason",
        ),
        pytest.param(omitting(COMMAND_RECORD, "reason"), id="command-failure-without-reason"),
        pytest.param(COMMAND_RECORD, id="command-failure-with-reason"),
        pytest.param(COMMAND_RECORD_SUCCESS, id="command-success"),
    ],
)
def test_render_json_schemas_when_session_record_validated_does_agree_with_parse_record(
    record: dict[str, object],
):
    session_log = render_json_schemas()[_SESSION_LOG.schema_index]
    validator = Draft202012Validator(session_log)

    schema_accepts = validator.is_valid(record)

    assert schema_accepts == _parses(record)


# ---------------------------------------------------------------------------
# property defaults — every published default passes its own property schema
# ---------------------------------------------------------------------------


def _rejected_defaults(node: Any, defs: dict[str, Any], path: str) -> list[str]:
    if isinstance(node, list):
        return [
            hit
            for index, item in enumerate(node)
            for hit in _rejected_defaults(item, defs, f"{path}/{index}")
        ]
    if not isinstance(node, dict):
        return []
    hits = [
        f"{path}/properties/{name}"
        for name, prop in node.get("properties", {}).items()
        if "default" in prop
        and not Draft202012Validator({**prop, "$defs": defs}).is_valid(prop["default"])
    ]
    return hits + [
        hit
        for key, value in node.items()
        for hit in _rejected_defaults(value, defs, f"{path}/{key}")
    ]


def test_render_json_schemas_when_property_has_default_does_accept_it_under_its_own_schema():
    schemas = render_json_schemas()

    rejected = [
        hit
        for schema in schemas
        for hit in _rejected_defaults(schema, schema["$defs"], schema["title"])
    ]

    assert rejected == []


# ---------------------------------------------------------------------------
# render_asyncapi — helpers
# ---------------------------------------------------------------------------


def _render_with_schemas() -> tuple[tuple[dict[str, Any], dict[str, Any]], dict[str, Any]]:
    schemas = render_json_schemas()
    return schemas, render_asyncapi(schemas)


def _render_asyncapi_doc() -> dict[str, Any]:
    return _render_with_schemas()[1]


# ---------------------------------------------------------------------------
# channels — session-log and supervisor-log
# ---------------------------------------------------------------------------


def test_render_asyncapi_when_called_does_list_each_channel_in_union_order():
    doc = _render_asyncapi_doc()

    channels = [list(spec["messages"].items()) for spec in doc["channels"].values()]
    assert channels == [
        [(wt, {"$ref": f"#/components/messages/{wt}"}) for wt in map(_wire_type, channel.members)]
        for channel in _CHANNELS
    ]


def test_render_asyncapi_when_called_does_list_component_messages_in_union_order():
    expected = [_wire_type(model) for channel in _CHANNELS for model in channel.members]

    doc = _render_asyncapi_doc()

    assert list(doc["components"]["messages"]) == expected


def test_render_asyncapi_when_model_has_no_description_does_use_class_name_as_summary():
    schemas = render_json_schemas()
    del schemas[_SESSION_LOG.schema_index]["$defs"]["KeepRecord"]["description"]

    doc: dict[str, Any] = render_asyncapi(schemas)

    assert doc["components"]["messages"]["keep"]["summary"] == "KeepRecord"


# ---------------------------------------------------------------------------
# components.messages — one per record/event type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channel", "model"),
    [
        pytest.param(_SESSION_LOG, IterationRecord, id="session-log"),
        pytest.param(_SUPERVISOR_LOG, LaunchEvent, id="supervisor-log"),
    ],
)
def test_render_asyncapi_when_called_does_describe_each_message_payload(
    channel: _Channel,
    model: type[BaseModel],
):
    schemas, doc = _render_with_schemas()

    msg = doc["components"]["messages"][_wire_type(model)]
    description = schemas[channel.schema_index]["$defs"][model.__name__]["description"]
    schema_file, fragment = msg["payload"]["schema"]["$ref"].removeprefix("./").split("#")
    assert msg["title"] == model.__name__
    assert msg["summary"] == description.split("\n")[0]
    assert fragment == f"/$defs/{model.__name__}"
    assert model.__name__ in json.loads(render_all()[f"schemas/{schema_file}"])["$defs"]


# ---------------------------------------------------------------------------
# operations — one receive operation per reader, pointing at its channel's messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op_name", "extra_keys"),
    [
        pytest.param("supervisor-guard", {"description"}, id="note"),
        pytest.param("dashboard", set(), id="no-note"),
    ],
)
def test_render_asyncapi_when_reader_has_a_note_does_describe_its_operation_with_it(
    op_name: str, extra_keys: set[str]
):
    reader = READERS[op_name]

    doc = _render_asyncapi_doc()

    op = doc["operations"][op_name]
    assert op.keys() - {"action", "channel", "messages"} == extra_keys
    assert op.get("description") == reader.note


def test_render_asyncapi_when_called_does_point_each_reader_operation_at_its_channel_messages():
    doc = _render_asyncapi_doc()

    operations = {name: doc["operations"][name] for name in READERS}
    assert {name: (op["channel"]["$ref"], op["messages"]) for name, op in operations.items()} == {
        name: (
            f"#/channels/{reader.channel}",
            [{"$ref": f"#/channels/{reader.channel}/messages/{t}"} for t in reader.types],
        )
        for name, reader in READERS.items()
    }


# ---------------------------------------------------------------------------
# render_reference — helpers
# ---------------------------------------------------------------------------


def _render_reference_doc() -> str:
    schemas = render_json_schemas()
    return render_reference(schemas)


def _type_section(md: str, wire_type: str) -> str:
    # Stop at the next heading of any level so nested ``####`` tables stay out.
    return _md_section(md, f"\n### `{wire_type}`\n", "\n#")


# ---------------------------------------------------------------------------
# per-record/event ### sections — one per union member, in declared order
# ---------------------------------------------------------------------------


def test_render_reference_when_called_does_order_sections_per_union_declaration():
    md = _render_reference_doc()

    positions = [md.find(f"\n### `{_wire_type(model)}`\n") for model in _SESSION_LOG.members]
    assert -1 not in positions
    assert positions == sorted(positions)


# ---------------------------------------------------------------------------
# field tables — iteration as the representative type; columns: type,
# required/optional
# ---------------------------------------------------------------------------


def _field_rows(section: str) -> dict[str, tuple[str, str]]:
    """Map each field row's name to its type and required/optional columns."""
    cells = (line.split(" | ") for line in section.split("\n") if line.startswith("| `"))
    return {
        name.removeprefix("| `").removesuffix("`"): (type_cell, status)
        for name, type_cell, status, *_ in cells
    }


def test_render_reference_when_field_rendered_does_fill_the_status_column():
    statuses = {"seq": "required", "confirm": "optional"}

    md = _render_reference_doc()

    rows = _field_rows(_type_section(md, "iteration"))
    assert {field: rows[field][1] for field in statuses} == statuses


_VERDICT = "IterationMetricVerdict"
"""The nested object an iteration's ``metrics`` map holds as values."""

_REASON = "CommandReason"
"""The title a command's ``reason`` property publishes its described values under."""


@pytest.mark.parametrize(
    ("wire_type", "field", "type_cell"),
    [
        pytest.param("iteration", "confirm", "[Confirm](#confirm)", id="object-link"),
        pytest.param(
            "iteration",
            "metrics",
            f"object (values: [{_VERDICT}](#{_VERDICT.lower()}))",
            id="map-of-objects",
        ),
        pytest.param(
            "iteration",
            "outcome",
            '`"improved"` \\| `"regressed"` \\| `"no-signal"`',
            id="literal-union",
        ),
        pytest.param(
            "command", "reason", f"[{_REASON}](#{_REASON.lower()})", id="described-values-link"
        ),
    ],
)
def test_render_reference_when_field_rendered_does_fill_the_type_column(
    wire_type: str, field: str, type_cell: str
):
    md = _render_reference_doc()

    rows = _field_rows(_type_section(md, wire_type))
    assert rows[field][0] == type_cell


# ---------------------------------------------------------------------------
# described values — one lookup row per value
# ---------------------------------------------------------------------------


def test_render_reference_when_field_values_are_described_does_give_each_value_its_own_row():
    schemas = render_json_schemas()
    command = schemas[_SESSION_LOG.schema_index]["$defs"]["CommandRecord"]
    command["properties"]["reason"]["oneOf"] = [
        {"const": "banana", "description": "The first meaning."},
        {"const": "cherry", "description": "The second meaning."},
    ]

    md = render_reference(schemas)

    section = _md_section(md, f"\n#### `{_REASON}`\n", "\n#")
    assert [line for line in section.split("\n") if line.startswith("| `")] == [
        '| `"banana"` | The first meaning. |',
        '| `"cherry"` | The second meaning. |',
    ]


# ---------------------------------------------------------------------------
# nested object subsections
# ---------------------------------------------------------------------------


def test_render_reference_when_called_does_have_nested_object_subsections():
    nested_objects = ["SessionHooks", "IterationMetricVerdict"]

    md = _render_reference_doc()

    headings = set(md.split("\n"))
    missing = [name for name in nested_objects if f"#### `{name}`" not in headings]
    assert missing == []


# ---------------------------------------------------------------------------
# closed objects — sections state that unlisted keys are rejected
# ---------------------------------------------------------------------------


def _dirty_info_lines(md: str) -> Counter[str]:
    # Stop at the next heading of any level so a nested section's lines stay out.
    section = _md_section(md, "\n#### `DirtyInfo`\n", "\n#")
    return Counter(line for line in section.split("\n") if line.strip())


def test_render_reference_when_schema_closed_does_add_one_prose_line_to_its_section():
    schemas = render_json_schemas()
    dirty_info = schemas[_SUPERVISOR_LOG.schema_index]["$defs"]["DirtyInfo"]
    dirty_info.pop("additionalProperties", None)
    open_lines = _dirty_info_lines(render_reference(schemas))
    dirty_info["additionalProperties"] = False

    closed_md = render_reference(schemas)

    closed_lines = _dirty_info_lines(closed_md)
    assert open_lines - closed_lines == Counter()
    (note,) = (closed_lines - open_lines).elements()
    assert not note.startswith("|")


# ---------------------------------------------------------------------------
# readers section
# ---------------------------------------------------------------------------


def test_render_reference_when_called_does_describe_a_reader_operation():
    spec = READERS["dashboard"]

    md = _render_reference_doc()

    bullet = " ".join(_md_section(md, "\n- **dashboard**", r"\n- |\n#").split())
    assert spec.channel in bullet
    assert [t for t in spec.types if f"`{t}`" not in bullet] == []


# ---------------------------------------------------------------------------
# Entry point isolation
# ---------------------------------------------------------------------------


def test_import_event_docs_when_loaded_does_not_import_the_cli_package_or_yaml():
    loaded = modules_imported_by("gymrat.event_docs")

    assert loaded_under(loaded, "gymrat.cli", "yaml") == []


# ---------------------------------------------------------------------------
# main — repository lookup fails
# ---------------------------------------------------------------------------

#: What git writes for a directory outside every repository.
_NOT_A_REPOSITORY = "fatal: not a git repository (or any of the parent directories): .git\n"
#: What a git that declines to answer writes, as opposed to "not a git repository".
_DUBIOUS_OWNERSHIP = "fatal: detected dubious ownership in repository"


@pytest.mark.parametrize(
    "git_stderr",
    [
        pytest.param(_NOT_A_REPOSITORY, id="outside-repo-with-hint"),
        pytest.param(_DUBIOUS_OWNERSHIP, id="git-declines-without-hint"),
    ],
)
def test_main_when_repository_lookup_fails_does_report_error_to_stderr(
    git_stderr: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.chdir(tmp_path)
    cause = refuse_git_lookups(monkeypatch, git_stderr)
    error = repository_lookup_error(str(Path.cwd()), cause)
    lines = (str(error), error.hint)
    expected_stderr = "".join(f"{line}\n" for line in lines if line is not None)

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == TOOL_FAILURE_EXIT_CODE
    assert capsys.readouterr() == ("", expected_stderr)
