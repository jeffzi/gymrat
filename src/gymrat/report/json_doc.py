"""JSON report document builders for the compare, measure, probe, and loop commands.

Each builder returns a plain nested structure keyed in snake_case.
:func:`render_document` serializes it with a two-space indent and appends the
budget; :func:`gymrat.doctor.render_doctor_json` also calls it, so a change to its
indent or null handling changes the doctor output too. No builder takes presentation
options, so the output never carries ANSI, whatever the ambient environment forces.

The contract is a JSON ``null`` for any non-finite float (matching JavaScript's
``JSON.stringify``), which ``pydantic_core.to_json`` provides through
``inf_nan_mode="null"``. Non-ASCII text is written raw, not escaped, except a
lone surrogate: UTF-8 cannot encode it, so it is written as its JSON escape.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from pydantic_core import PydanticSerializationError, to_json

from gymrat.metric_name import parse as parse_metric_name
from gymrat.model import verdict_stats
from gymrat.report.tally import count_verdicts
from gymrat.utils import escape_lone_surrogates, null_non_finite

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gymrat.loop.discard import DiscardResult
    from gymrat.loop.finalize import FinalizeResult
    from gymrat.loop.keep import KeepResult
    from gymrat.loop.probe import ProbeMetric, ProbeResult
    from gymrat.loop.start import StartResult
    from gymrat.loop.status import StatusData
    from gymrat.loop.sync import SyncResult
    from gymrat.model import GeomeanResult, MetricVerdict
    from gymrat.report.types import (
        CandidateComparison,
        CandidateMetric,
        ComparisonResult,
        MeasuredVariant,
        MeasurementResult,
        MetricComparison,
        MetricMeasurement,
    )
    from gymrat.session.records import HookRecord, IterationRecord, StopRecord
    from gymrat.session.schema import WithheldReason
    from gymrat.verdict import KindAggregate
    from gymrat.worktree_sweep import CleanupResult

_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class BudgetSummary:
    """Pre-computed budget snapshot for JSON output.

    Computed at report time so the renderer stays clock-free.

    Attributes:
        cap_minutes: The session's configured time cap, in minutes.
        remaining_seconds: Whole seconds left in the budget at report time.
    """

    cap_minutes: float
    remaining_seconds: int


# ---------------------------------------------------------------------------
# Comparison, measurement and probe documents
# ---------------------------------------------------------------------------


def compare_document(result: ComparisonResult) -> dict[str, object]:
    """Every variant, metric and per-candidate aggregate of a comparison.

    Args:
        result: The comparison to render.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    return {
        "baseline": _serialize_variant(result.baseline),
        "candidates": [_serialize_variant(candidate.variant) for candidate in result.candidates],
        "samples": result.samples,
        "adapter": result.adapter,
        "metrics": {
            name: _serialize_metric(name, metric, result.candidates)
            for name, metric in result.metrics.items()
        },
        "per_candidate": _serialize_per_candidate(result),
        "worktrees": _serialize_worktrees(result.cleanup),
    }


def measure_document(result: MeasurementResult) -> dict[str, object]:
    """Every metric a single target measured.

    Args:
        result: The single-target measurement to render.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    return {
        "label": result.label,
        "samples": result.samples,
        "adapter": result.adapter,
        "metrics": {
            name: _serialize_measure_metric(name, metric) for name, metric in result.metrics.items()
        },
        "worktrees": _serialize_worktrees(result.cleanup),
    }


def probe_document(result: ProbeResult) -> dict[str, object]:
    """Every metric a probe measured, beside the baseline it is read against.

    The document carries no verdicts or aggregates: a probe is one unpaired run
    against a recorded baseline, so it states each metric's measurement, the
    baseline's median, and the gap between them.

    Args:
        result: The probe to render.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    return {
        "label": result.label,
        "samples": result.samples,
        "adapter": result.adapter,
        "scoped": bool(result.names),
        "names": list(result.names),
        "metrics": {metric.name: _serialize_probe_metric(metric) for metric in result.metrics},
    }


def _serialize_variant(variant: MeasuredVariant) -> dict[str, object]:
    """One variant; a null ``env`` marks one that ran under none."""
    env = variant.env
    return {
        "label": variant.label,
        "env": None if env is None else {"name": env.name, "vars": dict(env.vars)},
        "versions": list(variant.versions),
    }


def _serialize_probe_metric(metric: ProbeMetric) -> dict[str, object]:
    """One probed metric: what it measured, what the baseline holds, and the gap."""
    return {
        "median": metric.median,
        "spread_pct": metric.spread,
        "reference_median": metric.reference_median,
        "delta_pct": metric.delta_pct,
    }


def _serialize_metric(
    name: str,
    metric: MetricComparison,
    candidates: tuple[CandidateComparison, ...],
) -> dict[str, object]:
    """One metric's meta, baseline, and positional per-candidate rows."""
    rows = [
        _candidate_row(candidate.variant.label, measured)
        for candidate, measured in zip(candidates, metric.candidates, strict=True)
    ]
    return {
        "unit": metric.meta.unit,
        "direction": metric.meta.direction,
        "gating": metric.meta.gating,
        "kind": metric.meta.kind,
        "group": parse_metric_name(name).group,
        "baseline": {"median": metric.baseline_median, "spread_pct": metric.baseline_spread},
        "candidates": rows,
    }


def _candidate_row(label: str, candidate: CandidateMetric) -> dict[str, object]:
    """One candidate's measured value and verdict for a metric."""
    return {
        "label": label,
        "median": candidate.median,
        "spread_pct": candidate.spread,
        **_verdict_fields(candidate.verdict),
    }


def _verdict_fields(verdict: MetricVerdict | None) -> dict[str, object]:
    """The verdict-derived fields, padded per method.

    A candidate with no verdict keeps its measurements on the row.

    Args:
        verdict: The candidate's verdict, or ``None`` when it has none.

    Returns:
        The verdict fields as a flat dict suitable for merging into a row. Every
        field is null when ``verdict`` is ``None``. Otherwise ``noise_pct`` is
        null for an exact verdict, ``detectable_pct`` is null for an exact
        verdict and when no figure applies, ``p`` is set only for a permutation
        verdict, and ``reason``, why a no-signal verdict was withheld, is null for
        an exact verdict and when none was withheld.
    """
    name: str | None = None
    method: str | None = None
    delta: float | None = None
    p: float | None = None
    noise_pct: float | None = None
    detectable_pct: float | None = None
    reason: WithheldReason | None = None
    if verdict is not None:
        name = verdict.verdict
        method = verdict.method
        delta = verdict.delta
        p, noise_pct, reason, detectable_pct = verdict_stats(verdict)
    return {
        "verdict": name,
        "method": method,
        "delta_pct": delta,
        "noise_pct": noise_pct,
        "detectable_pct": detectable_pct,
        "p": p,
        "reason": reason,
    }


def _serialize_per_candidate(result: ComparisonResult) -> list[dict[str, object]]:
    """Per-candidate kind aggregates and verdict tallies, in candidate order."""
    return [
        {
            "label": candidate.variant.label,
            "kinds": [_serialize_kind(kind) for kind in candidate.kinds],
            "verdict_counts": asdict(count_verdicts(result.metrics, index)),
        }
        for index, candidate in enumerate(result.candidates)
    ]


def _serialize_kind(kind: KindAggregate) -> dict[str, object]:
    """One kind's section geomean, group geomeans, and gated geomean."""
    gated = kind.gated_geomean
    return {
        "kind": kind.kind,
        "has_gating": gated is not None,
        "geomean": _serialize_geomean(kind.geomean),
        "groups": [
            {"group": group.group, "geomean": _serialize_geomean(group.geomean)}
            for group in kind.groups
        ],
        "gated_geomean": _serialize_geomean(gated) if gated is not None else None,
    }


def _serialize_geomean(geomean: GeomeanResult) -> dict[str, object]:
    return {
        "value_pct": geomean.value,
        "n": geomean.n,
        "band_pct": geomean.band,
        "excluded": [asdict(exclusion) for exclusion in geomean.excluded],
    }


def _serialize_measure_metric(name: str, metric: MetricMeasurement) -> dict[str, object]:
    """One metric's measurement beside the metadata behind it."""
    return {
        "median": metric.median,
        "spread_pct": metric.spread,
        "unit": metric.meta.unit,
        "direction": metric.meta.direction,
        "gating": metric.meta.gating,
        "exact": metric.meta.exact,
        "kind": metric.meta.kind,
        "group": parse_metric_name(name).group,
    }


def _serialize_worktrees(cleanup: CleanupResult) -> dict[str, object]:
    """The cleanup outcome: count removed, failures, and any prune error."""
    return {
        "removed": cleanup.removed,
        "left_behind": [
            {"path": failure.dir, "reason": failure.error} for failure in cleanup.failures
        ],
        "prune_error": cleanup.prune_error,
    }


# ---------------------------------------------------------------------------
# Loop command documents
# ---------------------------------------------------------------------------


def iterate_document(record: IterationRecord, hooks: Sequence[HookRecord]) -> dict[str, object]:
    """Seq, outcome, primary summary, per-metric verdicts, confirm results, and hook runs.

    Args:
        record: The measured iteration to render.
        hooks: The hook stages that ran around it, in run order; empty when none did.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    primary, confirm = record.primary, record.confirm
    return {
        "seq": record.seq,
        "outcome": record.outcome,
        # Written by hand: a dump puts ``delta_pct`` before ``kind``.
        "primary": {"kind": primary.kind, "delta_pct": primary.delta_pct, "name": primary.name},
        "metrics": {name: verdict.model_dump() for name, verdict in record.metrics.items()},
        "confirm": None if confirm is None else confirm.model_dump(exclude={"samples"}),
        "hooks": [
            {"stage": hook.stage, "exit_code": hook.exit_code, "timed_out": hook.timed_out}
            for hook in hooks
        ],
    }


def stop_document(record: StopRecord) -> dict[str, object]:
    """When the session was stopped, and why."""
    return {"at": record.at, "message": record.message}


def iterate_stop_document(reason: str) -> dict[str, object]:
    """Emitted instead of the normal iteration document when a stop condition fires."""
    return {"stopped": True, "reason": reason}


def keep_document(result: KeepResult) -> dict[str, object]:
    """Status, reason, nested checks outcome, commit SHA, and message.

    Args:
        result: The keep outcome to render.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    record = result.record
    return {
        "status": record.status,
        "reason": record.reason,
        "checks": record.checks.model_dump(),
        "commit": record.commit,
        "message": record.message,
    }


def discard_document(result: DiscardResult) -> dict[str, object]:
    """The discard's ``seq``, timestamp, and ``measured`` flag.

    Args:
        result: The discard outcome.

    Returns:
        The document, for :func:`render_document` to serialize; its ``seq`` is
        ``None`` when no iteration was measured.
    """
    record = result.record
    measured = record is not None
    seq = record.seq if record is not None else None
    return {"seq": seq, "at": result.at, "measured": measured}


def status_document(data: StatusData) -> dict[str, object]:
    """Session identity, branch, nested baseline ref/SHA, and record counts."""
    return {
        "session_id": data.session_id,
        "branch": data.branch,
        "baseline": {"ref": data.baseline_ref, "sha": data.baseline_sha},
        "iteration_count": data.iteration_count,
        "keep_count": data.keep_count,
        "discard_count": data.discard_count,
        "unsettled": data.unsettled,
        "finalized": data.finalized,
        "stopped": data.stopped,
    }


def start_document(result: StartResult, runbook: str | None) -> dict[str, object]:
    """Session identity, baseline, worktrees, resume state, and optional archive.

    Args:
        result: The start-session outcome to render.
        runbook: Resolved runbook path, or ``None`` when not configured.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    session = result.session
    archived: dict[str, object] | None = None
    if result.archived is not None:
        archived = {"session_id": result.archived, "path": result.archived_path}
    return {
        "session_id": session.session_id,
        "branch": session.branch,
        "baseline": {"ref": session.baseline.ref, "sha": session.baseline.sha},
        "worktrees": {
            "experiment": session.worktrees.experiment,
            "baseline": session.worktrees.baseline,
        },
        "resumed": result.resumed,
        "iteration_count": result.state.iteration_count,
        "keep_count": result.state.keep_count,
        "runbook": runbook,
        "archived": archived,
    }


def finalize_document(result: FinalizeResult) -> dict[str, object]:
    """Branch, squash commit, message, and timestamp of the finalize.

    Args:
        result: The finalize outcome to render.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    record = result.record
    return {
        "branch": record.branch,
        "commit": record.commit,
        "message": record.message,
        "at": record.at,
    }


def sync_document(result: SyncResult) -> dict[str, object]:
    """List of files synced to the experiment worktree.

    Args:
        result: The sync outcome to render.

    Returns:
        The document, for :func:`render_document` to serialize.
    """
    return {"files": list(result.files)}


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def render_document(document: dict[str, object], budget: BudgetSummary | None = None) -> str:
    """Serialize a JSON document with a two-space indent, stamped with the schema version.

    A non-finite float serializes as ``null`` and a lone surrogate as its JSON escape
    (see module docstring).

    Args:
        document: The JSON document to serialize; left unchanged.
        budget: The run's budget summary, or ``None`` when not tracked.

    Returns:
        The pretty-printed JSON string: ``schema_version`` first, then the
        document's keys in order, then ``budget`` when one is given.
    """
    stamped: dict[str, object] = {"schema_version": _SCHEMA_VERSION, **document}
    if budget is not None:
        stamped["budget"] = asdict(budget)
    try:
        return to_json(stamped, indent=2, inf_nan_mode="null").decode()
    except PydanticSerializationError:
        # pydantic refuses a lone surrogate; json.dumps passes it through raw.
        rendered = json.dumps(
            null_non_finite(stamped), indent=2, ensure_ascii=False, allow_nan=False
        )
        return escape_lone_surrogates(rendered)
