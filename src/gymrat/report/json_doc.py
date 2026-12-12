"""JSON report document builders for the compare, measure, probe, and loop commands.

Each builder assembles a plain nested structure keyed in snake_case and
serializes it with a two-space indent through :func:`render_document`, which
:func:`gymrat.doctor.render_doctor_json` also calls, so a change to its indent
or null handling changes the doctor output too. No builder takes presentation
options, so the output never carries ANSI, whatever the ambient environment forces.

The contract is a JSON ``null`` for any non-finite float (matching JavaScript's
``JSON.stringify``), which ``pydantic_core.to_json`` provides through
``inf_nan_mode="null"``. Non-ASCII text is written raw, not escaped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from pydantic_core import to_json

from gymrat.metric_name import parse as parse_metric_name
from gymrat.model import BandVerdict, verdict_stats
from gymrat.report.tally import count_verdicts

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gymrat.loop.discard import DiscardResult
    from gymrat.loop.finalize import FinalizeResult
    from gymrat.loop.iterate import IterateResult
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
        MeasurementResult,
        MetricComparison,
        MetricMeasurement,
    )
    from gymrat.session.records import IterationRecord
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


def render_json(result: ComparisonResult, *, budget: BudgetSummary | None = None) -> str:
    """Serialize a comparison result as JSON.

    Args:
        result: The comparison to render.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    document: dict[str, object] = {
        "baseline": _serialize_side(
            result.baseline_label, result.baseline_env, result.baseline_runtimes
        ),
        "candidates": [
            _serialize_side(candidate.label, candidate.env, candidate.runtimes)
            for candidate in result.candidates
        ],
        "samples": result.samples,
        "adapter": result.adapter,
        "metrics": {
            name: _serialize_metric(name, metric, result.candidates)
            for name, metric in result.metrics.items()
        },
        "per_candidate": _serialize_per_candidate(result),
        "worktrees": _serialize_worktrees(result.cleanup),
    }
    return render_document(document, budget)


def render_measure_json(result: MeasurementResult, *, budget: BudgetSummary | None = None) -> str:
    """Serialize a single-target measurement result as JSON.

    Args:
        result: The single-target measurement to render.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    document: dict[str, object] = {
        "label": result.label,
        "samples": result.samples,
        "adapter": result.adapter,
        "metrics": {
            name: _serialize_measure_metric(name, metric) for name, metric in result.metrics.items()
        },
        "worktrees": _serialize_worktrees(result.cleanup),
    }
    return render_document(document, budget)


def render_probe_json(result: ProbeResult, *, budget: BudgetSummary | None = None) -> str:
    """Serialize a probe result as JSON.

    The document carries no verdicts or aggregates: a probe is one unpaired run
    against a recorded baseline, so it states each metric's measurement, the
    baseline's median, and the gap between them.

    Args:
        result: The probe to render.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    document: dict[str, object] = {
        "label": result.label,
        "samples": result.samples,
        "adapter": result.adapter,
        "scoped": bool(result.names),
        "names": list(result.names),
        "metrics": {metric.name: _serialize_probe_metric(metric) for metric in result.metrics},
    }
    return render_document(document, budget)


def _serialize_side(
    label: str, env: Mapping[str, str] | None, runtimes: tuple[str, ...]
) -> dict[str, object]:
    """One compared side; a null ``env`` marks a side that is not a variant."""
    return {
        "label": label,
        "env": None if env is None else dict(env),
        "runtimes": list(runtimes),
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
        _candidate_row(candidate.label, side)
        for candidate, side in zip(candidates, metric.candidates, strict=True)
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
        verdict, ``band_pct`` repeats ``noise_pct`` for a band verdict and is null
        for the other methods, and ``reason``, why a no-signal verdict was
        withheld, is null for an exact verdict and when none was withheld.
    """
    name: str | None = None
    method: str | None = None
    delta: float | None = None
    p: float | None = None
    noise_pct: float | None = None
    detectable_pct: float | None = None
    band_pct: float | None = None
    reason: WithheldReason | None = None
    if verdict is not None:
        name = verdict.verdict
        method = verdict.method
        delta = verdict.delta
        p, noise_pct, reason, detectable_pct = verdict_stats(verdict)
        if isinstance(verdict, BandVerdict):
            band_pct = noise_pct
    return {
        "verdict": name,
        "method": method,
        "delta_pct": delta,
        "noise_pct": noise_pct,
        "detectable_pct": detectable_pct,
        "p": p,
        "band_pct": band_pct,
        "reason": reason,
    }


def _serialize_per_candidate(result: ComparisonResult) -> list[dict[str, object]]:
    """Per-candidate kind aggregates and verdict tallies, in candidate order."""
    return [
        {
            "label": candidate.label,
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


def render_iterate_json(result: IterateResult, *, budget: BudgetSummary | None = None) -> str:
    """Seq, outcome, primary summary, per-metric verdicts, and confirm results."""
    return render_document(_serialize_iteration(result.record), budget)


def render_stop_json(*, at: int, message: str, budget: BudgetSummary | None = None) -> str:
    """Render a stop result as ``{"at": …, "message": …}`` with an optional budget."""
    return render_document({"at": at, "message": message}, budget)


def render_iterate_stop_json(reason: str, *, budget: BudgetSummary | None = None) -> str:
    """Emitted instead of the normal iteration document when a stop condition fires."""
    return render_document({"stopped": True, "reason": reason}, budget)


def render_keep_json(result: KeepResult, *, budget: BudgetSummary | None = None) -> str:
    """Status, reason, nested checks outcome, commit SHA, and message.

    Args:
        result: The keep outcome to render.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    record = result.record
    document: dict[str, object] = {
        "status": record.status,
        "reason": record.reason,
        "checks": record.checks.model_dump(),
        "commit": record.commit,
        "message": record.message,
    }
    return render_document(document, budget)


def render_discard_json(result: DiscardResult, *, budget: BudgetSummary | None = None) -> str:
    """Render the discard's ``seq``, timestamp, and ``measured`` flag.

    Args:
        result: The discard outcome.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The JSON string of the discard document; its ``seq`` is ``null`` when
        no iteration was measured.
    """
    record = result.record
    measured = record is not None
    seq = record.seq if record is not None else None
    return render_document({"seq": seq, "at": result.at, "measured": measured}, budget)


def render_status_json(data: StatusData, *, budget: BudgetSummary | None = None) -> str:
    """Session identity, branch, nested baseline ref/SHA, and record counts."""
    document: dict[str, object] = {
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
    return render_document(document, budget)


def render_start_json(
    result: StartResult,
    *,
    runbook: str | None = None,
    budget: BudgetSummary | None = None,
) -> str:
    """Session identity, baseline, worktrees, resume state, and optional archive.

    Args:
        result: The start-session outcome to render.
        runbook: Resolved runbook path, or ``None`` when not configured.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    session = result.session
    archived: dict[str, object] | None = None
    if result.archived is not None:
        archived = {"session_id": result.archived, "path": result.archived_path}
    document: dict[str, object] = {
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
    return render_document(document, budget)


def render_finalize_json(
    result: FinalizeResult,
    *,
    budget: BudgetSummary | None = None,
) -> str:
    """Branch, squash commit, message, and timestamp of the finalize.

    Args:
        result: The finalize outcome to render.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    record = result.record
    document: dict[str, object] = {
        "branch": record.branch,
        "commit": record.commit,
        "message": record.message,
        "at": record.at,
    }
    return render_document(document, budget)


def render_sync_json(
    result: SyncResult,
    *,
    budget: BudgetSummary | None = None,
) -> str:
    """List of files synced to the experiment worktree.

    Args:
        result: The sync outcome to render.
        budget: Pre-computed budget snapshot to include, or ``None`` to omit.

    Returns:
        The document as a two-space-indented JSON string.
    """
    document: dict[str, object] = {"files": list(result.files)}
    return render_document(document, budget)


def _serialize_iteration(record: IterationRecord) -> dict[str, object]:
    primary: dict[str, object] = {
        "kind": record.primary.kind,
        "delta_pct": record.primary.delta_pct,
        "name": record.primary.name,
    }

    confirm: dict[str, object] | None = None
    if record.confirm is not None:
        confirm = {
            "ran": record.confirm.ran,
            "filtered": list(record.confirm.filtered),
            "absent": list(record.confirm.absent) if record.confirm.absent is not None else None,
        }

    metrics: dict[str, object] = {}
    for name, verdict in record.metrics.items():
        metrics[name] = {
            "delta_pct": verdict.delta_pct,
            "verdict": verdict.verdict,
            "method": verdict.method,
            "p": verdict.p,
            "noise_pct": verdict.noise_pct,
            "detectable_pct": verdict.detectable_pct,
            "reason": verdict.reason,
            "gating": verdict.gating,
            "confirmed": verdict.confirmed,
        }

    return {
        "seq": record.seq,
        "outcome": record.outcome,
        "primary": primary,
        "metrics": metrics,
        "confirm": confirm,
    }


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def render_document(document: dict[str, object], budget: BudgetSummary | None = None) -> str:
    """Serialize a JSON document with a two-space indent, stamped with the schema version.

    Every non-finite float serializes as ``null`` (see module docstring).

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
    return to_json(stamped, indent=2, inf_nan_mode="null").decode()
