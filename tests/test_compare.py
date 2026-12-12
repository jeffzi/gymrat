"""Tests for the ``compare`` orchestrator.

Unit tests fake the bench processes to pin how ``compare`` assembles a
:class:`ComparisonResult`: the metric union across targets, the star topology
that judges every candidate against the shared baseline, and the
candidate-paired restriction on the displayed baseline median. Others pin that the
sample-balance refusal counts the baseline among the targets, and which variants,
sides that carry environment variables, are refused before anything runs.
End-to-end tests drive real scratch repos and shell bench scripts through the full
pipeline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gymrat.compare import CompareOptions, compare
from gymrat.errors import GymratError
from gymrat.model import DEFAULT_UNSTABLE_NOISE_PCT
from gymrat.sample_balance import require_balanced_samples
from gymrat.sampling import TargetSpec
from gymrat.verdict import compute_verdicts
from tests._git import (
    emit_bench,
    install_git_hook,
    list_worktree_dirs,
    write_committed_bench,
)
from tests._git import run_git as _git
from tests._pipeline import install_pipeline, run_options
from tests._platform import needs_posix_shell
from tests.adapters._inputs import build_repset_stdout, repset_result

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from gymrat.sampling import RunOptions

type _Sides = Mapping[str, Mapping[str, str] | None]
"""Each side's variables keyed by its label, the baseline first; ``None`` is not a variant."""


def _ignore(_message: str) -> None:
    pass


def _options(*, samples: int, candidate_targets: tuple[str, ...] = ("cand",)) -> CompareOptions:
    return CompareOptions(
        run=run_options(samples=samples),
        baseline=TargetSpec(label=None, target="base"),
        candidates=[TargetSpec(label=None, target=name) for name in candidate_targets],
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )


async def test_compare_when_candidates_judged_does_use_shared_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    baseline = [{"x": 10.0}, {"x": 11.0}, {"x": 10.5}, {"x": 10.2}, {"x": 10.8}, {"x": 10.1}]
    cand_a = [{"x": 20.0}, {"x": 21.0}, {"x": 20.5}, {"x": 20.2}, {"x": 20.8}, {"x": 20.1}]
    cand_b = [{"x": 5.0}, {"x": 5.1}, {"x": 4.9}, {"x": 5.2}, {"x": 4.8}, {"x": 5.05}]
    install_pipeline(monkeypatch, tmp_path, {"base": baseline, "a": cand_a, "b": cand_b})

    result = await compare(_options(samples=6, candidate_targets=("a", "b")))

    # Against the shared baseline a moves about +97% and b about -51%; judging
    # b against a instead would put b near -75%.
    meta = {"x": result.metrics["x"].meta}
    expected = [
        compute_verdicts(
            baseline, samples, meta, unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT, warn=_ignore
        )["x"].delta
        for samples in (cand_a, cand_b)
    ]
    deltas = [
        None if candidate.verdict is None else candidate.verdict.delta
        for candidate in result.metrics["x"].candidates
    ]
    assert deltas == expected
    assert [candidate.kinds[0].geomean.value for candidate in result.candidates] == (
        pytest.approx(expected)
    )


async def test_compare_when_metric_on_one_side_only_does_include_it_with_that_sides_median(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    baseline = [{"items": 1.0}, {"items": 2.0}]
    candidate = [{"y": 3.0}, {"y": 4.0}]
    install_pipeline(monkeypatch, tmp_path, {"base": baseline, "cand": candidate})

    result = await compare(_options(samples=2))

    assert result.metrics["items"].baseline_median == 1.5
    assert result.metrics["y"].candidates[0].median == 3.5


async def test_compare_when_round_unpaired_on_either_side_does_median_each_side_over_paired_rounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    baseline = [{"x": 1.0}, {"x": 2.0}, {"x": 100.0}, {"y": 1.0}]
    candidate = [{"x": 10.0}, {"x": 20.0}, {"y": 1.0}, {"x": 500.0}]
    install_pipeline(monkeypatch, tmp_path, {"base": baseline, "cand": candidate})

    result = await compare(_options(samples=4))

    # Round 2 has no candidate ``x`` and round 3 no baseline ``x``, so both are
    # dropped from each side's displayed median.
    assert result.metrics["x"].baseline_median == 1.5
    assert result.metrics["x"].candidates[0].median == 15.0


def _balance_refusal(samples: int, targets: int) -> str:
    try:
        require_balanced_samples(samples, targets)
    except GymratError as error:
        return str(error)
    message = f"{samples} samples balance {targets} targets"
    raise AssertionError(message)


async def test_compare_when_samples_cannot_balance_the_baseline_and_candidates_does_refuse():
    expected = _balance_refusal(4, 3)
    options = CompareOptions(
        run=run_options(samples=4),
        baseline=TargetSpec(label=None, target="base"),
        candidates=[TargetSpec(label=None, target="a"), TargetSpec(label=None, target="b")],
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )

    with pytest.raises(GymratError) as caught:
        await compare(options)

    assert str(caught.value) == expected


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def _side_options(run: RunOptions, sides: _Sides, *, target: str | None = None) -> CompareOptions:
    """Compare ``sides``, each at ``target`` or, without one, at the directory named by its label."""
    baseline, *candidates = [
        TargetSpec(label=label, target=target or label, env=env) for label, env in sides.items()
    ]
    return CompareOptions(
        run=run,
        baseline=baseline,
        candidates=candidates,
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )


async def test_compare_when_sides_carry_variables_does_report_each_sides_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    sides: _Sides = {"base": {"MODE": "fast"}, "bare": {}, "plain": None}
    install_pipeline(monkeypatch, tmp_path, dict.fromkeys(sides, [{"x": 1.0}] * 6))

    result = await compare(_side_options(run_options(samples=6, prepare=None), sides))

    assert result.baseline_env == {"MODE": "fast"}
    assert [candidate.env for candidate in result.candidates] == [{}, None]


async def test_compare_when_runs_report_runtimes_does_report_each_sides_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    versions = {"base": "26.12.1", "cand": "26.15.0"}
    rounds = {
        name: [build_repset_stdout([repset_result("case", version=version)])] * 2
        for name, version in versions.items()
    }
    install_pipeline(monkeypatch, tmp_path, rounds)
    run = run_options(samples=2, adapter="repset")

    result = await compare(_side_options(run, dict.fromkeys(versions)))

    assert result.baseline_runtimes == ("node 26.12.1",)
    assert [candidate.runtimes for candidate in result.candidates] == [("node 26.15.0",)]


@pytest.mark.parametrize(
    ("sides", "refused"),
    [
        pytest.param({"base": {"MODE": "fast"}, "cand": None}, "base", id="baseline"),
        pytest.param({"base": None, "cand": {}}, "cand", id="candidate-without-variables"),
    ],
)
async def test_compare_when_variant_would_prepare_in_place_does_refuse_before_any_command_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sides: _Sides, refused: str
):
    calls = install_pipeline(monkeypatch, tmp_path, dict.fromkeys(sides, [{"x": 1.0}] * 2))

    with pytest.raises(GymratError) as caught:
        await compare(_side_options(run_options(samples=2, prepare="prep"), sides))

    assert refused in str(caught.value)
    assert caught.value.hint is not None
    assert calls == []


@pytest.mark.parametrize(
    ("sides", "equal"),
    [
        pytest.param({"node-old": {}, "node-new": {}}, ("node-old", "node-new"), id="no-variables"),
        pytest.param(
            {"base": {"MODE": "a"}, "node-old": {"MODE": "b"}, "node-new": {"MODE": "b"}},
            ("node-old", "node-new"),
            id="two-candidates",
        ),
        pytest.param(
            {
                "node-old": {"GYMRAT_NESTING_DEPTH": "4"},
                "node-new": {"GYMRAT_NESTING_DEPTH": "5"},
            },
            ("node-old", "node-new"),
            id="only-the-nesting-depth-differs",
        ),
    ],
)
async def test_compare_when_two_variants_run_with_equal_environments_does_refuse_naming_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sides: _Sides, equal: tuple[str, str]
):
    calls = install_pipeline(monkeypatch, tmp_path, dict.fromkeys(sides, [{"x": 1.0}] * 6))

    with pytest.raises(GymratError) as caught:
        await compare(_side_options(run_options(samples=6, prepare=None), sides))

    assert all(label in str(caught.value) for label in equal)
    assert calls == []


async def test_compare_when_the_shell_already_exports_what_sets_variants_apart_does_name_only_those_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("EXPORTED_MODE", "banana")
    sides: _Sides = {
        "node-old": {
            "EXPORTED_MODE": "banana",
            "SHARED_FLAG": "cherry",
            "GYMRAT_NESTING_DEPTH": "4",
        },
        "node-new": {"SHARED_FLAG": "cherry"},
    }
    install_pipeline(monkeypatch, tmp_path, dict.fromkeys(sides, [{"x": 1.0}] * 2))

    with pytest.raises(GymratError) as caught:
        await compare(_side_options(run_options(samples=2, prepare=None), sides))

    text = f"{caught.value}\n{caught.value.hint}"
    assert "EXPORTED_MODE" in text
    assert "SHARED_FLAG" not in text
    assert "GYMRAT_NESTING_DEPTH" not in text
    assert "banana" not in text


# ---------------------------------------------------------------------------
# End-to-end tests (real subprocesses, POSIX only)
# ---------------------------------------------------------------------------


def _commit_bench(repo: str, value: int) -> None:
    write_committed_bench(repo, emit_bench(value), message=f"bench emits {value}")


def _e2e_options(baseline: str, candidate: str) -> CompareOptions:
    return CompareOptions(
        run=run_options(samples=4, bench="sh bench.sh", prepare=None, timeout_seconds=30.0),
        baseline=TargetSpec(label=None, target=baseline),
        candidates=[TargetSpec(label=None, target=candidate)],
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )


@needs_posix_shell
async def test_compare_when_two_refs_given_does_compare_them_in_disposable_worktrees(
    repo: str,
):
    _commit_bench(repo, 1)
    _git(["switch", "-c", "candidate"], repo)
    _commit_bench(repo, 2)
    _git(["switch", "main"], repo)

    result = await compare(_e2e_options("main", "candidate"))

    assert result.metrics["x"].baseline_median == 1.0
    assert result.metrics["x"].candidates[0].median == 2.0
    assert result.cleanup.removed == 2
    assert list_worktree_dirs(repo, include_main=False) == []


@needs_posix_shell
async def test_compare_when_variants_share_a_ref_does_prepare_each_in_its_own_worktree(repo: str):
    write_committed_bench(repo, 'echo "METRIC x=$(cat prepared)"\n')
    run = run_options(
        samples=2, bench="sh bench.sh", prepare='echo "$LEVEL" > prepared', timeout_seconds=30.0
    )
    sides: _Sides = {"low": {"LEVEL": "1"}, "high": {"LEVEL": "2"}}

    result = await compare(_side_options(run, sides, target="main"))

    assert result.metrics["x"].baseline_median == 1.0
    assert result.metrics["x"].candidates[0].median == 2.0


@needs_posix_shell
async def test_compare_when_equal_variants_share_a_ref_does_refuse_before_creating_a_worktree(
    repo: str, tmp_path: Path
):
    _commit_bench(repo, 1)
    checked_out = tmp_path / "checked-out"
    install_git_hook(repo, "post-checkout", f"touch '{checked_out}'\n")
    run = run_options(samples=2, bench="sh bench.sh", prepare=None, timeout_seconds=30.0)

    with pytest.raises(GymratError):
        await compare(_side_options(run, {"low": {}, "high": {}}, target="main"))

    assert not checked_out.exists()
