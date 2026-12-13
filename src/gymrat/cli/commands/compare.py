"""The ``gymrat compare`` command: one baseline against one or more candidates.

The variants are either the targets named on the command line, all under one of the
config's envs when ``--env`` names one, or several of those envs, each run on one target.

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
from gymrat.config import can_name_env, config_trace_args, resolve_config
from gymrat.errors import GATE_EXIT_CODE, GymratError
from gymrat.report.json_doc import compare_document
from gymrat.report.tally import count_verdicts, each_candidate_verdict
from gymrat.report.text_report import gated_geomean_trips, render_report
from gymrat.report.types import (
    ComparisonResult,
    FailOnCondition,
    GeomeanFailOn,
    RegressedFailOn,
    ReportOptions,
)
from gymrat.sampling import Env, RunOptions, VariantSpec
from gymrat.utils import toml_basic_string, warn_to_stderr

_TOML_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")

_BaselineArgument = Annotated[
    str | None,
    typer.Argument(
        metavar="BASELINE",
        help=(
            r"\[label=]<ref|dir> to measure against; with several --env, the <ref|dir> every "
            "env runs on, which defaults to the current directory"
        ),
    ),
]
_CandidatesArgument = Annotated[
    list[str] | None,
    typer.Argument(
        metavar="CANDIDATES",
        help=r"\[label=]<ref|dir>, each judged against the baseline; none with several --env",
    ),
]
_EnvOption = Annotated[
    list[str] | None,
    typer.Option(
        "--env",
        metavar="<name>",
        help=(
            "run every target under one of the config's envs, or repeat it to compare "
            "envs on one target (the first is the baseline)"
        ),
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
        envs: The names of the config's envs: one that every target runs under, or
            several to compare on one target, the baseline first; empty to run
            the targets under none.
    """

    verbose: bool = False
    fail_on: tuple[FailOnCondition, ...] = ()
    envs: tuple[str, ...] = ()


def _target_variants(baseline: str | None, candidates: list[str]) -> list[VariantSpec]:
    """Parse the targets to compare, the baseline first, refusing a missing one."""
    if baseline is None:
        message = (
            "missing; name a baseline and at least one candidate, or pass --env at least twice."
        )
        raise typer.BadParameter(message, param_hint=["BASELINE"])
    if not candidates:
        message = "missing; name at least one candidate to judge against the baseline."
        raise typer.BadParameter(message, param_hint=["CANDIDATES"])
    return [
        parse_positional(baseline, "BASELINE"),
        *(parse_positional(candidate, "CANDIDATES") for candidate in candidates),
    ]


def _refuse_bad_env_names(envs: tuple[str, ...]) -> None:
    """Refuse an ``--env`` value that cannot name an env, or a name given twice."""
    for index, name in enumerate(envs):
        if not can_name_env(name):
            message = (
                f"{json.dumps(name)} cannot name an env; "
                "--env takes the name of an [env.<name>] table in the config."
            )
            raise typer.BadParameter(message, param_hint=["--env"])
        if name in envs[:index]:
            message = f"'{name}' is given twice; name each env once."
            raise typer.BadParameter(message, param_hint=["--env"])


def _env_variants(target: str | None, envs: tuple[str, ...]) -> list[VariantSpec]:
    """Label the one target several envs run on with each env's name."""
    shared = "." if target is None else target
    if parse_positional(shared, "BASELINE").label is not None:
        message = (
            f"'{shared}' has a label; with several --env, each variant is labeled with its env."
        )
        raise typer.BadParameter(message, param_hint=["BASELINE"])
    return [VariantSpec(label=name, target=shared) for name in envs]


def _parse_variants(
    baseline: str | None, candidates: list[str], envs: tuple[str, ...]
) -> list[VariantSpec]:
    """Parse the variants to compare, the baseline first; their envs wait for the config."""
    _refuse_bad_env_names(envs)
    if len(envs) > 1:
        if candidates:
            named = ", ".join(f"'{name}'" for name in envs)
            message = (
                f"several targets run under one env, not {named}; run the comparison once per env."
            )
            raise typer.BadParameter(message, param_hint=["--env"])
        return _env_variants(baseline, envs)
    if envs and not candidates:
        message = (
            f"'{envs[0]}' has nothing to be compared with; "
            "name at least two targets, or pass --env at least twice."
        )
        raise typer.BadParameter(message, param_hint=["--env"])
    return _target_variants(baseline, candidates)


def _defined_env(name: str, defined: dict[str, dict[str, str]]) -> Env:
    """Look up the env called ``name``, refusing one the config does not define."""
    try:
        return Env(name=name, vars=defined[name])
    except KeyError:
        if defined:
            hint = f"defined envs are: {', '.join(defined)}"
        else:
            # An unquoted dot, as in node-26.15, would nest a table instead of naming one.
            key = name if _TOML_BARE_KEY_RE.fullmatch(name) else toml_basic_string(name)
            hint = f"the config defines no env; add an `[env.{key}]` table to it"
        message = f'Unknown env: "{name}".'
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
        candidate.variant.label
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
                f'warning: geomean gate for "{candidate.variant.label}" '
                "had no stable gating metrics to measure"
            )


def _nothing_compared_error(labels: tuple[str, ...]) -> GymratError:
    """Build the refusal naming each candidate in ``labels``."""
    named = ", ".join(f'"{label}"' for label in labels)
    return GymratError(
        f"--fail-on had no gating metric to judge for {named}",
        hint="The baseline and the candidate must both report a gating metric for it to count.",
    )


def _trace_args(flags: CompareFlags, variants: list[VariantSpec]) -> dict[str, object]:
    """The command record's ``args``: what was compared, never an env's variables."""
    baseline, *candidates = variants
    compared: dict[str, object] = (
        {"target": baseline.target}
        if len(flags.envs) > 1
        else {
            "baseline": baseline.display_label,
            "candidates": [spec.display_label for spec in candidates],
        }
    )
    return config_trace_args(
        flags,
        **compared,
        envs=list(flags.envs) or None,
        fail_on=",".join(str(condition) for condition in flags.fail_on) or None,
    )


async def _compare_body(
    flags: CompareFlags, variants: list[VariantSpec]
) -> tuple[ComparisonResult, tuple[str, ...]]:
    """Compare the variants, and name the candidates a ``--fail-on`` gate cannot judge."""
    progress = begin_run(flags, len(variants))
    try:
        config_resolved = resolve_config(flags)
        if flags.envs:
            envs = [_defined_env(name, config_resolved.env) for name in flags.envs]
            if len(envs) == 1:
                envs *= len(variants)
            variants = [replace(spec, env=env) for spec, env in zip(variants, envs, strict=True)]
        baseline, *candidates = variants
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
        result = await engine.compare(options)
        without_verdict = candidates_without_verdict(flags.fail_on, result)
        # A candidate the gate cannot judge makes the run a refused one.
        if not without_verdict:
            progress.finish()
        return result, without_verdict
    finally:
        progress.stop()


def compare(  # noqa: PLR0913 -- one parameter per CLI flag, mirroring the shared option surface
    baseline: _BaselineArgument = None,
    candidates: _CandidatesArgument = None,
    *,
    env: _EnvOption = None,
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
        envs=tuple(env or ()),
    )
    variants = _parse_variants(baseline, candidates or [], flags.envs)

    async def run() -> None:
        warn_duration_over_budget(halve=False)

        async def body(trace: CommandTrace) -> tuple[ComparisonResult, tuple[str, ...], bool]:
            comparison, without_verdict = await _compare_body(flags, variants)
            warn_empty_geomean_gates(flags.fail_on, comparison)
            gate_tripped = not without_verdict and should_fail_gate(flags.fail_on, comparison)
            if without_verdict:
                trace.refused = True
                trace.reason = "nothing-compared"
            elif gate_tripped:
                trace.gate = True
                trace.reason = "fail-on"
            return comparison, without_verdict, gate_tripped

        result, without_verdict, gate_tripped = await with_repo_lock(
            "compare", body, args=_trace_args(flags, variants)
        )
        emit_report(
            result,
            flags,
            # A refused run has no gate outcome, so its report names no gate trip.
            ReportOptions(verbose=flags.verbose, fail_on=() if without_verdict else flags.fail_on),
            text=render_report,
            document=compare_document,
        )
        if without_verdict:
            raise _nothing_compared_error(without_verdict)
        if gate_tripped:
            raise typer.Exit(GATE_EXIT_CODE)

    run_cli(run)
