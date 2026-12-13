"""Tests for the ``compare`` orchestrator.

Unit tests fake the bench processes to pin how ``compare`` assembles a
:class:`ComparisonResult`: the metric union across targets, the star topology
that judges every candidate against the shared baseline, and the
candidate-paired restriction on the displayed baseline median. Others pin that the
sample-balance refusal counts the baseline among the variants, and which variants that
run under an env are refused before anything runs: those of several envs, never those
that share one.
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
from gymrat.sampling import Env, VariantSpec
from gymrat.verdict import compute_verdicts
from tests._git import (
    emit_bench,
    install_git_hook,
    list_worktree_dirs,
    write_committed_bench,
)
from tests._git import run_git as _git
from tests._pipeline import install_pipeline, run_options, script_run_options
from tests._platform import needs_posix_shell
from tests.adapters._inputs import build_repset_stdout, repset_result

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from gymrat.sampling import RunOptions

type _VarsByVariant = Mapping[str, Mapping[str, str] | None]
"""Each variant's variables keyed by its label, the baseline first; ``None`` runs under no env."""


def _ignore(_message: str) -> None:
    pass


def _options(*, samples: int, candidate_targets: tuple[str, ...] = ("cand",)) -> CompareOptions:
    return CompareOptions(
        run=run_options(samples=samples),
        baseline=VariantSpec(label=None, target="base"),
        candidates=[VariantSpec(label=None, target=name) for name in candidate_targets],
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )


def _variant_options(
    run: RunOptions,
    variants: _VarsByVariant,
    *,
    target: str | None = None,
    env_name: str | None = None,
) -> CompareOptions:
    """Build the options of a comparison of ``variants``, the baseline first.

    Args:
        run: The run settings every variant shares.
        variants: Each variant's variables by its label; ``None`` gives it no env.
        target: The target of every variant, or ``None`` to bench each at the
            directory its label names.
        env_name: The name of every env, or ``None`` to name each after its
            variant's label.

    Returns:
        The options to pass to ``compare``.
    """
    baseline, *candidates = [
        VariantSpec(
            label=label,
            target=target or label,
            env=None if variables is None else Env(name=env_name or label, vars=variables),
        )
        for label, variables in variants.items()
    ]
    return CompareOptions(
        run=run,
        baseline=baseline,
        candidates=candidates,
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )


def _flat_rounds(variants: _VarsByVariant, samples: int) -> dict[str, list[dict[str, float]]]:
    return dict.fromkeys(variants, [{"x": 1.0}] * samples)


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
    # dropped from each variant's displayed median.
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
        baseline=VariantSpec(label=None, target="base"),
        candidates=[VariantSpec(label=None, target="a"), VariantSpec(label=None, target="b")],
        unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    )

    with pytest.raises(GymratError) as caught:
        await compare(options)

    assert str(caught.value) == expected


async def test_compare_when_runs_report_versions_does_report_each_variants_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    versions = {"base": "26.12.1", "cand": "26.15.0"}
    rounds = {
        name: [build_repset_stdout([repset_result("case", version=version)])] * 2
        for name, version in versions.items()
    }
    install_pipeline(monkeypatch, tmp_path, rounds)
    run = run_options(samples=2, adapter="repset")

    result = await compare(_variant_options(run, dict.fromkeys(versions)))

    assert [variant.versions for variant in result.variants] == [
        ("node 26.12.1",),
        ("node 26.15.0",),
    ]


# ---------------------------------------------------------------------------
# Envs
# ---------------------------------------------------------------------------


async def test_compare_when_variants_run_under_envs_does_report_each_variants_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    variants: _VarsByVariant = {"base": {"MODE": "fast"}, "bare": {}, "plain": None}
    install_pipeline(monkeypatch, tmp_path, _flat_rounds(variants, 6))

    result = await compare(_variant_options(run_options(samples=6, prepare=None), variants))

    assert [variant.env for variant in result.variants] == [
        Env(name="base", vars={"MODE": "fast"}),
        Env(name="bare", vars={}),
        None,
    ]


@pytest.mark.parametrize(
    ("variants", "refused"),
    [
        pytest.param(
            {"base": {"MODE": "fast"}, "cand": {"MODE": "slow"}}, "base", id="several-envs"
        ),
        pytest.param({"base": None, "cand": {}}, "cand", id="candidate-without-variables"),
    ],
)
async def test_compare_when_variant_under_an_env_would_prepare_in_place_does_refuse_before_any_command_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variants: _VarsByVariant, refused: str
):
    calls = install_pipeline(monkeypatch, tmp_path, _flat_rounds(variants, 2))

    with pytest.raises(GymratError) as caught:
        await compare(_variant_options(run_options(samples=2, prepare="prep"), variants))

    assert refused in str(caught.value)
    assert calls == []


async def test_compare_when_two_envs_give_equal_environments_does_refuse_naming_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    variants: _VarsByVariant = {
        "base": {"MODE": "a"},
        "node-old": {"MODE": "b"},
        "node-new": {"MODE": "b"},
    }
    install_pipeline(monkeypatch, tmp_path, _flat_rounds(variants, 6))

    with pytest.raises(GymratError) as caught:
        await compare(_variant_options(run_options(samples=6, prepare=None), variants))

    assert "node-old" in str(caught.value)
    assert "node-new" in str(caught.value)


async def test_compare_when_one_target_is_compared_with_itself_under_one_env_does_accept_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    install_pipeline(monkeypatch, tmp_path, {"base": [{"x": 1.0}] * 4})
    variants: _VarsByVariant = {"first": {"MODE": "fast"}, "again": {"MODE": "fast"}}
    run = run_options(samples=2, prepare=None)

    result = await compare(_variant_options(run, variants, target="base", env_name="shared"))

    assert [variant.env for variant in result.variants] == [
        Env(name="shared", vars={"MODE": "fast"})
    ] * 2


async def test_compare_when_targets_share_one_env_does_prepare_each_in_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    variants: _VarsByVariant = {"base": {"MODE": "fast"}, "cand": {"MODE": "fast"}}
    calls = install_pipeline(monkeypatch, tmp_path, _flat_rounds(variants, 2))
    run = run_options(samples=2, prepare="prep")

    await compare(_variant_options(run, variants, env_name="shared"))

    prepared = [options.cwd for command, options in calls if command == "prep"]
    assert sorted(prepared) == [str(tmp_path / "base"), str(tmp_path / "cand")]


async def test_compare_when_the_shell_already_exports_what_sets_envs_apart_does_name_only_those_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("EXPORTED_MODE", "banana")
    variants: _VarsByVariant = {
        "node-old": {
            "EXPORTED_MODE": "banana",
            "SHARED_FLAG": "cherry",
            "GYMRAT_NESTING_DEPTH": "4",
        },
        "node-new": {"SHARED_FLAG": "cherry"},
    }
    install_pipeline(monkeypatch, tmp_path, _flat_rounds(variants, 2))

    with pytest.raises(GymratError) as caught:
        await compare(_variant_options(run_options(samples=2, prepare=None), variants))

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
        run=script_run_options(samples=4),
        baseline=VariantSpec(label=None, target=baseline),
        candidates=[VariantSpec(label=None, target=candidate)],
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
async def test_compare_when_envs_share_a_ref_does_prepare_each_in_its_own_worktree(repo: str):
    write_committed_bench(repo, 'echo "METRIC x=$(cat prepared)"\n')
    run = script_run_options(samples=2, prepare='echo "$LEVEL" > prepared')
    variants: _VarsByVariant = {"low": {"LEVEL": "1"}, "high": {"LEVEL": "2"}}

    result = await compare(_variant_options(run, variants, target="main"))

    assert result.metrics["x"].baseline_median == 1.0
    assert result.metrics["x"].candidates[0].median == 2.0


@needs_posix_shell
async def test_compare_when_equal_envs_share_a_ref_does_refuse_before_creating_a_worktree(
    repo: str, tmp_path: Path
):
    _commit_bench(repo, 1)
    checked_out = tmp_path / "checked-out"
    install_git_hook(repo, "post-checkout", f"touch '{checked_out}'\n")
    run = script_run_options(samples=2)

    with pytest.raises(GymratError):
        await compare(_variant_options(run, {"low": {}, "high": {}}, target="main"))

    assert not checked_out.exists()
