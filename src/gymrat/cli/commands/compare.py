"""The ``gymrat compare`` command: one baseline against one or more candidates.

The sides are either the targets named on the command line, or, with ``--variant``,
the config's variants run on one target.

The action holds the repository lock for the length of the run, stops the
progress reporter before any report or error text, renders the result to stdout
once the lock is released, and gates the exit code on the ``--fail-on``
conditions. The comparison engine is imported inside the action so assembling the
CLI never pulls the heavy statistics stack.

Only gating metrics participate in the fail-on gate — informational verdicts never
trip an exit-code gate. Conditions are OR-ed: any one that trips fails the run.
A candidate with no verdict on any gating metric gives the gate nothing to judge,
so the run is refused as a tool failure, whatever the other candidates did.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Annotated, assert_never

import typer

from gymrat.cli.budget_report import emit_report, warn_duration_over_budget
from gymrat.cli.console import apply_command_flags
from gymrat.cli.exit import run_cli
from gymrat.cli.options import (
    AdapterOption,
    BenchOption,
    ColorOption,
    ConfigOption,
    DebugOption,
    FormatOption,
    OutputFormat,
    PrepareOption,
    SamplesOption,
    TimeoutOption,
    parse_fail_on,
    parse_positional,
)
from gymrat.cli.run_setup import SharedFlags, begin_run
from gymrat.command_run import CommandTrace, with_repo_lock
from gymrat.config import config_trace_args, resolve_config
from gymrat.errors import GATE_EXIT_CODE, GymratError
from gymrat.report.json_doc import render_json
from gymrat.report.tally import count_verdicts, each_candidate_verdict
from gymrat.report.text_report import gated_geomean_trips, render_report
from gymrat.report.types import (
    ComparisonResult,
    FailOnCondition,
    GeomeanFailOn,
    RegressedFailOn,
    ReportOptions,
)
from gymrat.sampling import RunOptions, TargetSpec
from gymrat.utils import LINE_TERMINATORS, is_blank, toml_basic_string, warn_to_stderr

_TOML_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")

_BaselineArgument = Annotated[
    str | None,
    typer.Argument(
        metavar="BASELINE",
        help=(
            r"\[label=]<ref|dir> to measure against; with --variant, the <ref|dir> every "
            "variant runs on, which defaults to the current directory"
        ),
    ),
]
_CandidatesArgument = Annotated[
    list[str] | None,
    typer.Argument(
        metavar="CANDIDATES",
        help=r"\[label=]<ref|dir>, each judged against the baseline; none with --variant",
    ),
]
_VariantOption = Annotated[
    list[str] | None,
    typer.Option(
        "--variant",
        metavar="<name>",
        help="compare config variants on one target (repeatable: the first is the baseline)",
    ),
]
_VerboseOption = Annotated[
    bool,
    typer.Option("--verbose", "-v", help="name the statistical method behind each verdict"),
]
_FailOnOption = Annotated[
    list[FailOnCondition] | None,
    typer.Option(
        "--fail-on",
        parser=parse_fail_on,
        metavar="<condition>",
        help='exit 1 when a condition trips (repeatable: "regressed", "geomean:<pct>")',
    ),
]


@dataclass(frozen=True, slots=True)
class CompareFlags(SharedFlags):
    """The compare command's flags: the shared set plus the ones only a comparison can answer.

    Attributes:
        verbose: Whether the report names the statistical method behind each verdict.
        fail_on: The conditions that fail the run, OR-ed.
        variants: The names of the config variants to compare, the baseline first;
            empty when the sides are targets.
    """

    verbose: bool = False
    fail_on: tuple[FailOnCondition, ...] = ()
    variants: tuple[str, ...] = ()


def _target_sides(baseline: str | None, candidates: list[str]) -> list[TargetSpec]:
    """Parse the targets to compare, the baseline first, refusing a missing side."""
    if baseline is None:
        message = "missing; name a baseline and at least one candidate, or pass --variant."
        raise typer.BadParameter(message, param_hint=["BASELINE"])
    if not candidates:
        message = "missing; name at least one candidate to judge against the baseline."
        raise typer.BadParameter(message, param_hint=["CANDIDATES"])
    return [
        parse_positional(baseline, "BASELINE"),
        *(parse_positional(candidate, "CANDIDATES") for candidate in candidates),
    ]


def _variant_sides(
    target: str | None, extra_targets: list[str], variants: tuple[str, ...]
) -> list[TargetSpec]:
    """Pair each variant with the one target they share; the variables wait for the config."""
    if extra_targets:
        message = f"'{extra_targets[0]}' is a second target; --variant compares on one target."
        raise typer.BadParameter(message, param_hint=["CANDIDATES"])
    for name in variants:
        if is_blank(name) or LINE_TERMINATORS.search(name):
            message = f"{json.dumps(name)} cannot name a variant; pass a name that fills one line."
            raise typer.BadParameter(message, param_hint=["--variant"])
    if len(variants) == 1:
        message = f"'{variants[0]}' has nothing to be compared with; pass --variant at least twice."
        raise typer.BadParameter(message, param_hint=["--variant"])
    shared = "." if target is None else target
    if parse_positional(shared, "BASELINE").label is not None:
        message = f"'{shared}' has a label; with --variant, each side is labeled with its variant."
        raise typer.BadParameter(message, param_hint=["BASELINE"])
    return [TargetSpec(label=name, target=shared) for name in variants]


def _variant_env(name: str, defined: dict[str, dict[str, str]]) -> dict[str, str]:
    """Look up the variables of variant ``name``, refusing one the config does not define."""
    try:
        return defined[name]
    except KeyError:
        if defined:
            hint = f"defined variants are: {', '.join(defined)}"
        else:
            # An unquoted dot, as in node-26.15, would nest a table instead of naming one.
            key = name if _TOML_BARE_KEY_RE.fullmatch(name) else toml_basic_string(name)
            hint = f"the config defines no variant; add a `[variants.{key}]` table to it"
        message = f'Unknown variant: "{name}".'
        raise GymratError(message, hint=hint) from None


def should_fail_gate(conditions: tuple[FailOnCondition, ...], result: ComparisonResult) -> bool:
    """Decide whether the ``--fail-on`` gate fails this run, so the process exits non-zero.

    Args:
        conditions: The fail-on conditions to evaluate (OR-ed).
        result: The comparison result to check the conditions against.

    Returns:
        ``True`` when any condition trips.
    """
    gating = {name: metric for name, metric in result.metrics.items() if metric.meta.gating}

    for condition in conditions:
        match condition:
            case RegressedFailOn():
                if any(
                    count_verdicts(gating, index).regressed > 0
                    for index in range(len(result.candidates))
                ):
                    return True
            case GeomeanFailOn(pct=pct):
                if any(
                    gated_geomean_trips(kind.gated_geomean, pct)
                    for candidate in result.candidates
                    for kind in candidate.kinds
                ):
                    return True
            case _ as unreachable:
                assert_never(unreachable)

    return False


def _has_gating_verdict(result: ComparisonResult, index: int) -> bool:
    """Whether candidate ``index`` earned a verdict, ``unstable`` included, on a gating metric."""
    return any(
        judged.metric.meta.gating for judged in each_candidate_verdict(result.metrics, index)
    )


def candidates_without_verdict(
    conditions: tuple[FailOnCondition, ...], result: ComparisonResult
) -> tuple[str, ...]:
    """Name the candidates the ``--fail-on`` gate has nothing to judge.

    Args:
        conditions: The fail-on conditions in effect.
        result: The comparison result to inspect.

    Returns:
        The label of every candidate with no verdict on any gating metric, in
        command-line order; empty when there are no conditions.
    """
    if not conditions:
        return ()
    return tuple(
        candidate.side.label
        for index, candidate in enumerate(result.candidates)
        if not _has_gating_verdict(result, index)
    )


def warn_empty_geomean_gates(
    conditions: tuple[FailOnCondition, ...],
    result: ComparisonResult,
) -> None:
    """Warn once per candidate whose geomean gate had nothing stable to judge.

    Runs only when a geomean condition is present; such a candidate never trips
    the gate, so the warning is how the user learns the gate was inert for it. A
    candidate with no gating verdict at all is skipped: the run is refused for it.

    Args:
        conditions: The fail-on conditions in effect.
        result: The comparison result to inspect for inert gates.
    """
    if not any(isinstance(condition, GeomeanFailOn) for condition in conditions):
        return

    for index, candidate in enumerate(result.candidates):
        if not _has_gating_verdict(result, index):
            continue
        gated = [kind.gated_geomean for kind in candidate.kinds if kind.gated_geomean is not None]
        if all(geomean.n == 0 for geomean in gated):
            warn_to_stderr(
                f'warning: geomean gate for "{candidate.side.label}" '
                "had no stable gating metrics to measure"
            )


def _nothing_compared_error(labels: tuple[str, ...]) -> GymratError:
    """Build the refusal naming each candidate in ``labels``."""
    named = ", ".join(f'"{label}"' for label in labels)
    return GymratError(
        f"--fail-on had no gating metric to judge for {named}",
        hint="The baseline and the candidate must both report a gating metric for it to count.",
    )


def _trace_args(flags: CompareFlags, sides: list[TargetSpec]) -> dict[str, object]:
    """The command record's ``args``: what was compared, never a variant's variables."""
    baseline, *candidates = sides
    compared: dict[str, object] = (
        {"target": baseline.target, "variants": list(flags.variants)}
        if flags.variants
        else {
            "baseline": baseline.display_label,
            "candidates": [spec.display_label for spec in candidates],
        }
    )
    return config_trace_args(
        flags,
        **compared,
        fail_on=",".join(str(condition) for condition in flags.fail_on) or None,
    )


async def _compare_body(flags: CompareFlags, sides: list[TargetSpec]) -> ComparisonResult:
    progress = begin_run(
        flags,
        len(sides),
        target_labels=[spec.display_label for spec in sides],
    )
    try:
        config_resolved = resolve_config(flags)
        if flags.variants:
            sides = [
                replace(spec, env=_variant_env(name, config_resolved.variants))
                for spec, name in zip(sides, flags.variants, strict=True)
            ]
        baseline, *candidates = sides
        from gymrat import (  # noqa: PLC0415 -- lazy import keeps CLI startup off the heavy comparison stack
            compare as engine,
        )

        options = engine.CompareOptions(
            run=RunOptions.from_config(
                config_resolved, on_progress=progress.report, warn=progress.warn
            ),
            baseline=baseline,
            candidates=candidates,
            unstable_noise_pct=config_resolved.unstable_noise_pct,
        )
        return await engine.compare(options)
    finally:
        progress.stop()


def compare(  # noqa: PLR0913 -- one parameter per CLI flag, mirroring the shared option surface
    baseline: _BaselineArgument = None,
    candidates: _CandidatesArgument = None,
    *,
    variant: _VariantOption = None,
    bench: BenchOption = None,
    prepare: PrepareOption = None,
    adapter: AdapterOption = None,
    samples: SamplesOption = None,
    timeout: TimeoutOption = None,
    config: ConfigOption = None,
    output_format: FormatOption = OutputFormat.text,
    fail_on: _FailOnOption = None,
    verbose: _VerboseOption = False,
    color: ColorOption = None,
    debug: DebugOption = False,
) -> None:
    """Run each candidate against the baseline and exit non-zero when --fail-on fires."""
    apply_command_flags(debug=debug, color=color)
    flags = CompareFlags(
        bench=bench,
        prepare=prepare,
        adapter=adapter,
        samples=samples,
        timeout=timeout,
        config=config,
        format=output_format,
        verbose=verbose,
        fail_on=tuple(fail_on) if fail_on is not None else (),
        variants=tuple(variant or ()),
    )
    sides = (
        _variant_sides(baseline, candidates or [], flags.variants)
        if flags.variants
        else _target_sides(baseline, candidates or [])
    )

    async def run() -> None:
        warn_duration_over_budget(halve=False)

        async def body(trace: CommandTrace) -> tuple[ComparisonResult, tuple[str, ...], bool]:
            comparison = await _compare_body(flags, sides)
            warn_empty_geomean_gates(flags.fail_on, comparison)
            without_verdict = candidates_without_verdict(flags.fail_on, comparison)
            gate_tripped = not without_verdict and should_fail_gate(flags.fail_on, comparison)
            if without_verdict:
                trace.refused = True
                trace.reason = "nothing-compared"
            elif gate_tripped:
                trace.gate = True
                trace.reason = "fail-on"
            return comparison, without_verdict, gate_tripped

        result, without_verdict, gate_tripped = await with_repo_lock(
            "compare", body, args=_trace_args(flags, sides)
        )
        emit_report(
            result,
            flags,
            # A refused run has no gate outcome, so its report names no gate trip.
            ReportOptions(verbose=flags.verbose, fail_on=() if without_verdict else flags.fail_on),
            text=render_report,
            json=render_json,
        )
        if without_verdict:
            raise _nothing_compared_error(without_verdict)
        if gate_tripped:
            raise typer.Exit(GATE_EXIT_CODE)

    run_cli(run)
