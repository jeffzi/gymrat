"""Schema version and enum vocabulary for the session JSONL log.

This module is the single home of the log's on-disk vocabulary: the format
version and every closed string set a record field may hold. ``records.py``
imports these so that bumping the version or widening an enum touches one file.

The values mirror the wire form exactly -- ``"no-signal"``, ``"permutation"``,
``"nothing-to-commit"`` -- because they are what the JSONL log carries and what
a reader validates against. Do not add ``"signed-rank"`` to :data:`Method`: no
released log ever carried it, so no reader needs to accept it — keeping it out
preserves a vocabulary free of dead values.
"""

from typing import Literal

SchemaVersion = Literal[1]
"""The session JSONL format versions a reader accepts, as a type."""

SCHEMA_VERSION: SchemaVersion = 1
"""Version of the session JSONL format these schemas describe."""

MetricOutcome = Literal["improved", "regressed", "no-signal", "unstable"]
"""How a single metric moved, once its samples were judged."""

WithheldReason = Literal[
    "non-finite-delta",
    "resolution",
    "noise",
    "direction-mismatch",
    "unconfirmed",
]
"""Why an approximate metric whose medians differ was reported ``"no-signal"``.

- ``non-finite-delta`` — the delta has no finite percentage
- ``resolution`` — the delta does not clear the metric's measurement-step floor
- ``noise`` — the noise band rejects the delta, too few pairs differ, or the
  permutation p-value is not significant
- ``direction-mismatch`` — the paired differences move the other way from the medians
- ``unconfirmed`` — a confirmation rerun disowned the regression
"""

PermutationMethod = Literal["permutation"]
"""The sign-flip permutation test, the default method."""

BandMethod = Literal["band"]
"""The noise-band fallback method."""

ExactMethod = Literal["exact"]
"""The exact-comparison fallback method."""

Method = Literal[PermutationMethod, BandMethod, ExactMethod]
"""The statistical test that produced a metric's verdict.

The in-memory verdict models reuse each member: the sign-flip permutation test is the default,
with the band and exact fallbacks.
"""

PrimaryKind = Literal["geomean", "metric"]
"""Whether an iteration's primary aggregates every gating metric or names one."""

Outcome = Literal["improved", "regressed", "no-signal"]
"""An iteration's overall outcome -- the tri-state an agent acts on.

Unlike a per-metric :data:`MetricOutcome`, an iteration is never reported ``"unstable"``.
"""

KeepStatus = Literal["committed", "blocked"]
"""Whether a kept iteration was committed or refused."""

KeepReason = Literal[
    "checks-failed",
    "gating-regression",
    "nothing-measured",
    "nothing-to-commit",
    "not-improved",
]
"""Why a keep was blocked."""

HookStage = Literal["before", "after"]
"""Which side of an iteration a hook ran on."""

CommandOrigin = Literal["cli", "tool"]
"""What invoked a command: a person at a terminal, or the supervisor's tool host.

- ``cli``  — run directly, by a person or a script
- ``tool`` — run by the supervised agent through the in-process tool host
"""

CommandReason = Literal[
    "stop-condition",
    "budget-exceeded",
    "unsettled",
    "gating-block",
    "already-stopped",
    "no-session",
    "finalized",
    "nothing-measured",
    "gating-regression",
    "nothing-to-commit",
    "checks-failed",
    "not-improved",
    "nothing-to-discard",
    "stale-session",
    "nothing-kept",
    "dirty-worktree",
    "unkept-commits",
    "bad-branch",
    "branch-exists",
    "fail-on",
    "nothing-compared",
    "no-filter",
    "no-baseline",
    "supervised-use-tool",
    "unbalanced-samples",
    "error",
]
"""Why a command exited non-zero.

The commands that record each value follow the dash:

- ``stop-condition``    — iterate (a configured stop condition is met) / supervise (one was
  already met at launch)
- ``budget-exceeded``   — iterate (the time left on the budget cannot fit another iteration)
- ``unsettled``         — iterate / stop / finalize (an iteration is neither kept nor discarded)
- ``gating-block``      — stop (a keep blocked by a gating regression still stands)
- ``already-stopped``   — stop (the session is already stopped)
- ``no-session``        — any command requiring a session
- ``finalized``         — any command requiring an open session (the session is finalized)
- ``nothing-measured``  — keep (no iteration was measured since the last keep or discard)
- ``gating-regression`` — keep (a gating metric regressed)
- ``nothing-to-commit`` — keep (the experiment worktree has no change to commit)
- ``checks-failed``     — keep / supervise (the configured checks failed)
- ``not-improved``      — keep (the iteration was not improved)
- ``nothing-to-discard`` — discard (nothing changed since the last keep or discard)
- ``stale-session``     — discard (another session replaced the one the prompt named)
- ``nothing-kept``      — finalize (no kept iterations)
- ``dirty-worktree``    — sync / finalize (uncommitted changes in the experiment worktree)
- ``unkept-commits``    — finalize (the experiment worktree has commits never kept)
- ``bad-branch``        — finalize (the branch name starts with a dash)
- ``branch-exists``     — finalize (the branch already exists)
- ``fail-on``           — compare (a fail-on condition tripped)
- ``nothing-compared``  — compare (a candidate had no gating metric for fail-on to judge)
- ``no-filter``         — probe (names given with no filter template configured)
- ``no-baseline``       — probe (the session has no baseline record)
- ``supervised-use-tool`` — iterate / probe (typed as a command during a live supervised run)
- ``unbalanced-samples`` — compare / start / iterate / supervise (the sample count cannot
  balance the run order of the variants)
- ``error``             — any command (a failure with no reason of its own)
"""
