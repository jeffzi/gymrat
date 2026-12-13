"""Tests for the JSON report document builders.

These cover the compare document (``compare_document``), the measure document
(``measure_document``), and the probe document (``probe_document``),
including their per-metric and per-candidate serialization and worktree
sections. They also cover the iterate document's confirm object and hook
entries, the start document's archived field (``start_document``), the discard document's ``seq``
and ``measured`` fields (``discard_document``), the budget
``render_document`` appends, and how it renders text holding a lone surrogate.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from gymrat.loop.discard import DiscardResult
from gymrat.report.json_doc import (
    BudgetSummary,
    compare_document,
    discard_document,
    iterate_document,
    measure_document,
    probe_document,
    render_document,
    start_document,
)
from gymrat.report.types import (
    CandidateMetric,
)
from gymrat.sampling import Env
from gymrat.session.records import (
    Confirm,
    PairedSamples,
)
from gymrat.worktree_sweep import CleanupResult, WorktreeRemovalFailure
from tests.report._comparisons import (
    create_candidate,
    create_comparison_result,
    permutation_candidate,
    shared_baseline_metric,
    two_kind_result,
)
from tests.report._measurements import two_kind_measurement
from tests.report._probes import golden_probe, probe_result
from tests.report._verdicts import band_metric, permutation_verdict
from tests.session.records._fixtures import (
    ARCHIVED_SESSION_ID,
    ARCHIVED_SESSION_PATH,
    discard_record,
    hook_record,
    iteration_record,
    start_result,
)

if TYPE_CHECKING:
    from syrupy.assertion import SnapshotAssertion

    from gymrat.loop.start import StartResult


# ---------------------------------------------------------------------------
# compare_document — metric verdict methods
# ---------------------------------------------------------------------------


def test_compare_document_when_band_verdict_does_report_the_band_as_noise_without_a_p_value():
    result = create_comparison_result(
        metrics={"decode/time": band_metric(verdict="no-signal", delta=-1, noise_pct=4.0)},
    )

    candidate = json.loads(render_document(compare_document(result)))["metrics"]["decode/time"][
        "candidates"
    ][0]

    assert (candidate["method"], candidate["noise_pct"], candidate["p"]) == ("band", 4.0, None)


def test_compare_document_when_verdict_carries_a_reason_and_a_detectable_change_does_serialize_both():
    verdict = replace(permutation_verdict(delta=0.4, reason="resolution"), detectable_pct=2.1)
    metric = shared_baseline_metric(
        [CandidateMetric(median=100.4, spread=1.0, verdict=verdict)], name="decode/time"
    )
    result = create_comparison_result(metrics={"decode/time": metric})

    candidate = json.loads(render_document(compare_document(result)))["metrics"]["decode/time"][
        "candidates"
    ][0]

    assert (candidate["reason"], candidate["detectable_pct"]) == ("resolution", 2.1)


# ---------------------------------------------------------------------------
# compare_document — missing metric data
# ---------------------------------------------------------------------------


#: A candidate that measured and paired against the baseline, with an "improved" verdict.
_PAIRED = permutation_candidate(verdict="improved", delta=-10.0, median=90.0)

#: A candidate row with no measurement behind it.
_UNMEASURED_ROW: dict[str, object] = {
    "label": "beta",
    "median": None,
    "spread_pct": None,
    "verdict": None,
    "method": None,
    "delta_pct": None,
    "noise_pct": None,
    "detectable_pct": None,
    "p": None,
    "reason": None,
}


def test_compare_document_when_candidate_unmeasured_does_null_every_field_but_its_label():
    metric = shared_baseline_metric((_PAIRED, CandidateMetric()), name="decode/time")
    result = create_comparison_result(
        candidates=[create_candidate(label="alpha"), create_candidate(label="beta")],
        metrics={"decode/time": metric},
    )

    beta = json.loads(render_document(compare_document(result)))["metrics"]["decode/time"][
        "candidates"
    ][1]

    assert beta == _UNMEASURED_ROW


# ---------------------------------------------------------------------------
# compare_document — variants
# ---------------------------------------------------------------------------


def test_compare_document_when_variant_names_its_env_and_versions_does_serialize_the_whole_variant():
    result = create_comparison_result(
        candidates=[
            create_candidate(
                label="tuned",
                env=Env(name="release", vars={"NODE_ENV": "production"}),
                versions=["node 26.12.1", "bun 1.3.0"],
            ),
        ],
    )

    doc = json.loads(render_document(compare_document(result)))

    assert doc["candidates"] == [
        {
            "label": "tuned",
            "env": {"name": "release", "vars": {"NODE_ENV": "production"}},
            "versions": ["node 26.12.1", "bun 1.3.0"],
        },
    ]


# ---------------------------------------------------------------------------
# compare_document — worktrees section
# ---------------------------------------------------------------------------


def test_compare_document_when_cleanup_has_failures_does_report_them_in_worktrees():
    result = create_comparison_result(
        cleanup=CleanupResult(
            removed=1,
            failures=(
                WorktreeRemovalFailure(dir="/tmp/gymrat-abc", error="contains modified files"),
            ),
            prune_error="fatal: prune failed",
        )
    )

    doc = json.loads(render_document(compare_document(result)))

    assert doc["worktrees"] == {
        "removed": 1,
        "left_behind": [{"path": "/tmp/gymrat-abc", "reason": "contains modified files"}],
        "prune_error": "fatal: prune failed",
    }


# ---------------------------------------------------------------------------
# probe_document — schema shape
# ---------------------------------------------------------------------------


def test_probe_document_when_names_given_does_report_a_scoped_probe():
    result = probe_result(names=("total_ms", "decode"))

    doc = json.loads(render_document(probe_document(result)))

    assert doc["scoped"] is True


# ---------------------------------------------------------------------------
# iterate_document — optional fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("confirm", "expected"),
    [
        pytest.param(None, None, id="no-rerun"),
        pytest.param(
            Confirm(
                ran=True,
                filtered=("total_ms", "alloc_bytes"),
                samples=PairedSamples(
                    experiment=({"total_ms": 16700},), baseline=({"total_ms": 15200},)
                ),
            ),
            {"ran": True, "filtered": ["total_ms", "alloc_bytes"], "absent": None},
            id="confirmed-on-rerun",
        ),
    ],
)
def test_iterate_document_when_rerun_varies_does_serialize_the_confirm_object(
    confirm: Confirm | None, expected: dict[str, object] | None
):
    record = iteration_record(confirm=confirm)

    doc = json.loads(render_document(iterate_document(record, hooks=())))

    assert doc["confirm"] == expected


def test_iterate_document_when_hook_timed_out_does_serialize_its_stage_exit_code_and_timeout():
    hook = hook_record(stage="after", exit_code=1, timed_out=True)

    doc = json.loads(render_document(iterate_document(iteration_record(), hooks=(hook,))))

    assert doc["hooks"] == [{"stage": "after", "exit_code": 1, "timed_out": True}]


# ---------------------------------------------------------------------------
# whole documents — golden
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "document",
    [
        pytest.param(compare_document(two_kind_result()), id="compare"),
        pytest.param(measure_document(two_kind_measurement()), id="measure"),
        pytest.param(probe_document(golden_probe()), id="probe"),
    ],
)
def test_render_json_documents_when_rendered_does_match_their_snapshots(
    document: dict[str, object], snapshot: SnapshotAssertion
):
    rendered = render_document(document)

    assert rendered.split("\n") == snapshot


# ---------------------------------------------------------------------------
# discard_document — measured or not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        pytest.param(
            DiscardResult(record=discard_record(3), report="", at=7),
            {"seq": 3, "measured": True},
            id="measured",
        ),
        pytest.param(
            DiscardResult(record=None, report="", at=7),
            {"seq": None, "measured": False},
            id="unmeasured",
        ),
    ],
)
def test_discard_document_when_record_present_or_not_does_report_whether_the_discard_was_measured(
    result: DiscardResult, expected: dict[str, object]
):
    doc = json.loads(render_document(discard_document(result)))

    assert {"seq": doc["seq"], "measured": doc["measured"]} == expected


# ---------------------------------------------------------------------------
# start_document — fresh or archived
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        pytest.param(start_result(), {"archived": None}, id="fresh"),
        pytest.param(
            start_result(archived=ARCHIVED_SESSION_ID, archived_path=ARCHIVED_SESSION_PATH),
            {"archived": {"session_id": ARCHIVED_SESSION_ID, "path": ARCHIVED_SESSION_PATH}},
            id="archived",
        ),
    ],
)
def test_start_document_when_session_archived_or_not_does_serialize_the_archived_session(
    result: StartResult, expected: dict[str, object]
):
    doc = json.loads(render_document(start_document(result, runbook=None)))

    assert {key: doc[key] for key in expected} == expected


# ---------------------------------------------------------------------------
# render_document — budget
# ---------------------------------------------------------------------------


def test_render_document_when_budget_given_does_append_the_budget_block():
    budget = BudgetSummary(cap_minutes=30, remaining_seconds=900)

    doc = json.loads(render_document({"seq": 3}, budget))

    assert doc["budget"] == {"cap_minutes": 30, "remaining_seconds": 900}


# ---------------------------------------------------------------------------
# render_document — lone surrogates
# ---------------------------------------------------------------------------


def test_render_document_when_text_holds_a_lone_surrogate_does_escape_it_and_keep_the_layout():
    rendered = render_document(
        {"seq": 3, "bench": "./bench\udc80", "env": {"B\udc80": (float("nan"), 1.5)}}
    )

    assert rendered.rstrip("\n").split("\n") == [
        "{",
        '  "schema_version": 1,',
        '  "seq": 3,',
        '  "bench": "./bench\\udc80",',
        '  "env": {',
        '    "B\\udc80": [',
        "      null,",
        "      1.5",
        "    ]",
        "  }",
        "}",
    ]
