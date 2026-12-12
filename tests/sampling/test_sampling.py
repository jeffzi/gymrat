"""Behavioral tests for the sampling core and its progress events.

They cover how ``collect_samples`` orders and credits runs across targets,
which environment it hands each target's commands, how it reports a failed or
overrun command, which resolution step it keeps per metric, which runtimes it
keeps per target, and how ``run_options_from_config`` applies an override.
"""

import asyncio
import itertools
import json
import os
from collections.abc import Callable

import pytest

from gymrat.adapters.metric_lines import metric_lines_adapter
from gymrat.adapters.registry import get_adapter
from gymrat.errors import CommandError, GymratError
from gymrat.exec import OUTPUT_CAP, ExecOptions, ExecResult, ExecTimeoutError
from gymrat.progress_events import (
    PassFinished,
    PassStarted,
    PrepareFinished,
    PrepareStarted,
    ProgressEvent,
)
from gymrat.sampling import (
    RunOptions,
    SamplingOptions,
    TargetContext,
    collect_samples,
)
from gymrat.targets import InPlaceTarget, RefTarget
from tests._config import resolved_config
from tests._exec_fixtures import (
    CAPPED_STDERR_BYTES,
    CAPPED_STDOUT_BYTES,
    SAMPLING_EXEC,
    capped_result,
    expected_result,
    install_exec,
)
from tests.adapters._inputs import STEPPED_ADAPTER, build_repset_stdout, repset_result


def two_in_place_targets() -> list[TargetContext]:
    """Two in-place targets labelled old/new, rooted at distinct directories."""
    return [
        TargetContext(
            target=InPlaceTarget(dir="/a"),
            dir="/a",
            label="old",
            position="old",
        ),
        TargetContext(
            target=InPlaceTarget(dir="/b"),
            dir="/b",
            label="new",
            position="new",
        ),
    ]


def one_in_place_target() -> list[TargetContext]:
    """Single in-place target at /a, labelled old, in the old position."""
    return [
        TargetContext(target=InPlaceTarget(dir="/a"), dir="/a", label="old", position="old"),
    ]


def lettered_in_place_targets(count: int) -> list[TargetContext]:
    """``count`` in-place targets labelled a, b, c, ..., each rooted at ``/<label>``."""
    return [
        TargetContext(target=InPlaceTarget(dir=f"/{name}"), dir=f"/{name}", label=name)
        for name in "abcdefgh"[:count]
    ]


def numbered_sample(call: int) -> ExecResult:
    """Answer a bench run with ``METRIC x=<call>``, so each sample names the run it came from."""
    return expected_result(f"METRIC x={call}")


# ---------------------------------------------------------------------------
# collect_samples
# ---------------------------------------------------------------------------


async def test_collect_samples_when_prepare_given_does_run_it_once_per_target_before_benching_under_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    recorder = install_exec(monkeypatch, SAMPLING_EXEC, expected_result("METRIC x=1"))
    options = SamplingOptions(bench="run", prepare="prep", samples=2, timeout_seconds=2.5)

    await collect_samples(metric_lines_adapter, two_in_place_targets(), options, asyncio.Event())

    assert [(command, exec_options.cwd) for command, exec_options in recorder.calls] == [
        ("prep", "/a"),
        ("prep", "/b"),
        ("run", "/a"),
        ("run", "/b"),
        ("run", "/b"),
        ("run", "/a"),
    ]
    assert {exec_options.timeout_ms for _, exec_options in recorder.calls} == {2500}


def _command_env(options: ExecOptions) -> dict[str, str]:
    """The environment a command runs with: the one handed to it, else the inherited one."""
    return dict(os.environ if options.env is None else options.env)


async def test_collect_samples_when_one_target_carries_variables_does_lay_them_over_the_inherited_ones_for_its_commands_only(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("KEPT", "inherited")
    monkeypatch.setenv("REPLACED", "inherited")
    calls = install_exec(monkeypatch, SAMPLING_EXEC, expected_result("METRIC x=1")).calls
    targets = [
        TargetContext(target=InPlaceTarget(dir="/a"), dir="/a", label="plain"),
        TargetContext(
            target=InPlaceTarget(dir="/b"),
            dir="/b",
            label="variant",
            env={"REPLACED": "own", "ADDED": "own"},
        ),
    ]
    options = SamplingOptions(bench="run", prepare="prep", samples=2, timeout_seconds=1.0)

    await collect_samples(metric_lines_adapter, targets, options, asyncio.Event())

    names = ("KEPT", "REPLACED", "ADDED")
    seen = {
        (command, exec_options.cwd, tuple(_command_env(exec_options).get(name) for name in names))
        for command, exec_options in calls
    }
    assert seen == {
        ("prep", "/a", ("inherited", "inherited", None)),
        ("run", "/a", ("inherited", "inherited", None)),
        ("prep", "/b", ("inherited", "own", "own")),
        ("run", "/b", ("inherited", "own", "own")),
    }


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        pytest.param("win32", ["own"], id="windows-replaces-it"),
        pytest.param("linux", ["inherited", "own"], id="posix-keeps-both"),
    ],
)
async def test_collect_samples_when_variable_differs_from_an_inherited_one_by_case_does_follow_the_platform(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected: list[str]
):
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setenv("SETUP_MODE", "inherited")
    calls = install_exec(monkeypatch, SAMPLING_EXEC, expected_result("METRIC x=1")).calls
    target = TargetContext(
        target=InPlaceTarget(dir="/a"), dir="/a", label="variant", env={"Setup_Mode": "own"}
    )

    await collect_samples(metric_lines_adapter, [target], _RUN_ONLY, asyncio.Event())

    ((_, exec_options),) = calls
    values = [
        value for name, value in _command_env(exec_options).items() if name.upper() == "SETUP_MODE"
    ]
    assert sorted(values) == expected


_TWO_TARGETS_FOUR_SAMPLES = SamplingOptions(
    bench="run", prepare=None, samples=4, timeout_seconds=1.0
)


async def test_collect_samples_when_two_targets_does_alternate_which_target_runs_first(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = install_exec(monkeypatch, SAMPLING_EXEC, numbered_sample).calls

    await collect_samples(
        metric_lines_adapter, two_in_place_targets(), _TWO_TARGETS_FOUR_SAMPLES, asyncio.Event()
    )

    assert [exec_options.cwd for _, exec_options in calls] == [
        "/a",
        "/b",
        "/b",
        "/a",
        "/a",
        "/b",
        "/b",
        "/a",
    ]


async def test_collect_samples_when_order_alternates_does_credit_each_run_to_its_own_target(
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(monkeypatch, SAMPLING_EXEC, numbered_sample)

    result = await collect_samples(
        metric_lines_adapter, two_in_place_targets(), _TWO_TARGETS_FOUR_SAMPLES, asyncio.Event()
    )

    assert [[sample["x"] for sample in ts.samples] for ts in result] == [
        [1.0, 4.0, 5.0, 8.0],
        [2.0, 3.0, 6.0, 7.0],
    ]


#: Target counts of three or more with the shortest sample count that balances each.
_BALANCING_CYCLES = [
    pytest.param(4, 4, id="four-targets"),
    pytest.param(5, 10, id="five-targets"),
]


async def _collect_run_orders(
    monkeypatch: pytest.MonkeyPatch, target_count: int, samples: int
) -> tuple[list[list[str]], list[str]]:
    """Sample ``target_count`` lettered targets, returning each round's run order and the dirs."""
    calls = install_exec(monkeypatch, SAMPLING_EXEC, numbered_sample).calls
    targets = lettered_in_place_targets(target_count)
    options = SamplingOptions(bench="run", prepare=None, samples=samples, timeout_seconds=1.0)

    await collect_samples(metric_lines_adapter, targets, options, asyncio.Event())

    ran = [exec_options.cwd for _, exec_options in calls]
    rounds = [ran[start : start + target_count] for start in range(0, len(ran), target_count)]
    return rounds, [ctx.dir for ctx in targets]


async def test_collect_samples_when_three_or_more_targets_does_give_each_target_every_position_equally_often(
    monkeypatch: pytest.MonkeyPatch,
):
    rounds, dirs = await _collect_run_orders(monkeypatch, 4, 4)

    assert all(sorted(run_order) == dirs for run_order in rounds)
    slots = list(itertools.product(range(4), dirs))
    assert {
        (position, target): sum(run_order[position] == target for run_order in rounds)
        for position, target in slots
    } == dict.fromkeys(slots, 1)


@pytest.mark.parametrize(("target_count", "cycle"), _BALANCING_CYCLES)
async def test_collect_samples_when_three_or_more_targets_does_run_each_target_after_every_other_equally_often(
    monkeypatch: pytest.MonkeyPatch, target_count: int, cycle: int
):
    rounds, dirs = await _collect_run_orders(monkeypatch, target_count, cycle)

    followings = [pair for run_order in rounds for pair in itertools.pairwise(run_order)]
    ordered_pairs = list(itertools.permutations(dirs, 2))
    assert {pair: followings.count(pair) for pair in ordered_pairs} == dict.fromkeys(
        ordered_pairs, cycle // target_count
    )


async def test_collect_samples_when_count_cannot_balance_the_targets_does_refuse_before_any_command_runs(
    monkeypatch: pytest.MonkeyPatch,
):
    recorder = install_exec(monkeypatch, SAMPLING_EXEC, expected_result("METRIC x=1"))
    options = SamplingOptions(bench="run", prepare="prep", samples=3, timeout_seconds=1.0)

    with pytest.raises(GymratError):
        await collect_samples(
            metric_lines_adapter, lettered_in_place_targets(2), options, asyncio.Event()
        )

    assert recorder.calls == []


async def test_collect_samples_when_progress_given_does_emit_every_event_stamped_from_the_clock(
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(monkeypatch, SAMPLING_EXEC, expected_result("METRIC x=1"))
    events: list[ProgressEvent] = []
    clock_ms = 0.0

    def tick() -> float:
        nonlocal clock_ms
        clock_ms += 100
        return clock_ms

    options = SamplingOptions(
        bench="run",
        prepare="prep",
        samples=2,
        timeout_seconds=1.0,
        on_progress=events.append,
        clock=tick,
    )

    await collect_samples(metric_lines_adapter, two_in_place_targets(), options, asyncio.Event())

    assert events == [
        PrepareStarted("old", 100.0),
        PrepareFinished("old", 200.0),
        PrepareStarted("new", 300.0),
        PrepareFinished("new", 400.0),
        PassStarted(1, 2, 2, "old", 500.0),
        PassFinished(1, 2, 2, "old", 600.0),
        PassStarted(1, 2, 2, "new", 700.0),
        PassFinished(1, 2, 2, "new", 800.0),
        PassStarted(2, 2, 2, "new", 900.0),
        PassFinished(2, 2, 2, "new", 1000.0),
        PassStarted(2, 2, 2, "old", 1100.0),
        PassFinished(2, 2, 2, "old", 1200.0),
    ]


_IN_PLACE_NEW = TargetContext(
    target=InPlaceTarget(dir="/work"), dir="/work", label="main", position="new"
)
_REF_OLD = TargetContext(
    target=RefTarget(ref="feature", resolved_sha="deadbeef"),
    dir="/wt",
    label="base",
    position="old",
)
_EXIT_THREE = ExecResult(stdout="", stderr="boom", exit_code=3, stdout_bytes=4, stderr_bytes=4)
# A timeout whose stdout also overran the cap: the timeout is the diagnosis.
_TIMED_OUT_OVER_CAP = ExecTimeoutError(
    stdout="partial",
    stderr="",
    timeout_ms=1500,
    stdout_bytes=OUTPUT_CAP + 1,
    stderr_bytes=0,
    stdout_truncated=True,
)
_BENCH_ONLY = SamplingOptions(bench="run-bench", prepare=None, samples=1, timeout_seconds=1.5)
_WITH_PREPARE = SamplingOptions(bench="run", prepare="setup", samples=1, timeout_seconds=1.5)
_IN_PLACE_X = TargetContext(target=InPlaceTarget(dir="/work"), dir="/work", label="x")
_RUN_ONLY = SamplingOptions(bench="run", prepare=None, samples=1, timeout_seconds=1.0)


#: What a failed run of bench ``run`` in ``/work`` inserts into the error's opening lines.
_FAILED_HEAD = ("x", "1", "/work", "run", "1")


def _holds_in_order(text: str, parts: tuple[str, ...]) -> bool:
    position = 0
    for part in parts:
        found = text.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return True


@pytest.mark.parametrize(
    ("result", "target", "options", "inserted", "line_count", "has_hint"),
    [
        pytest.param(
            _TIMED_OUT_OVER_CAP,
            _IN_PLACE_NEW,
            _BENCH_ONLY,
            (
                "new",
                "main",
                "1",
                "/work",
                "run-bench",
                "1500",
                f"{OUTPUT_CAP + 1}",
                "partial",
            ),
            6,
            False,
            id="bench-times-out-over-the-cap-keeps-the-timeout",
        ),
        pytest.param(
            _EXIT_THREE,
            _REF_OLD,
            _WITH_PREPARE,
            ("old", "base", "feature", "/wt", "setup", "3", "boom"),
            6,
            True,
            id="prepare-fails-on-a-ref",
        ),
        pytest.param(
            expected_result("std", "err", exit_code=1),
            _IN_PLACE_X,
            _RUN_ONLY,
            (*_FAILED_HEAD, "err", "std"),
            8,
            False,
            id="both-labelled-stderr-first",
        ),
        pytest.param(
            expected_result(exit_code=1),
            _IN_PLACE_X,
            _RUN_ONLY,
            _FAILED_HEAD,
            4,
            False,
            id="neither-present",
        ),
        pytest.param(
            capped_result(exit_code=1),
            _IN_PLACE_X,
            _RUN_ONLY,
            (
                *_FAILED_HEAD,
                f"{CAPPED_STDERR_BYTES}",
                "capped stderr",
                f"{CAPPED_STDOUT_BYTES}",
                "capped stdout",
            ),
            8,
            False,
            id="failed-bench-over-the-cap-keeps-the-failure",
        ),
    ],
)
async def test_collect_samples_when_command_fails_does_raise_error_naming_what_failed_where(
    *,
    result: ExecResult | ExecTimeoutError,
    target: TargetContext,
    options: SamplingOptions,
    inserted: tuple[str, ...],
    line_count: int,
    has_hint: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(monkeypatch, SAMPLING_EXEC, result)

    with pytest.raises(CommandError) as caught:
        await collect_samples(metric_lines_adapter, [target], options, asyncio.Event())

    message = str(caught.value)
    hint = caught.value.hint
    assert _holds_in_order(message, inserted)
    assert len(message.splitlines()) == line_count
    assert (hint is not None) is has_hint


async def test_collect_samples_when_bench_stdout_overran_the_cap_does_raise_naming_the_bytes_written(
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(monkeypatch, SAMPLING_EXEC, capped_result())

    with pytest.raises(CommandError) as caught:
        await collect_samples(metric_lines_adapter, [_IN_PLACE_NEW], _BENCH_ONLY, asyncio.Event())

    message = str(caught.value)
    assert _holds_in_order(
        message, ("new", "main", "1", "/work", "run-bench", f"{CAPPED_STDOUT_BYTES}")
    )
    assert len(message.splitlines()) == 4


async def test_collect_samples_when_only_stderr_overran_the_cap_does_parse_the_sample(
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(
        monkeypatch,
        SAMPLING_EXEC,
        ExecResult("METRIC x=1", "capped", 0, 10, OUTPUT_CAP + 1, stderr_truncated=True),
    )

    samples = await collect_samples(
        metric_lines_adapter, one_in_place_target(), _RUN_ONLY, asyncio.Event()
    )

    assert [ts.samples for ts in samples] == [[{"x": 1.0}]]


def _stepped_runs(steps_by_call: dict[int, dict[str, float]]) -> Callable[[int], ExecResult]:
    """Answer run ``call`` with metric ``x`` and the steps ``steps_by_call`` holds for it."""

    def answer(call: int) -> ExecResult:
        entry = {"metrics": {"x": call}, "steps": steps_by_call.get(call, {})}
        return expected_result(json.dumps({"items": [entry]}))

    return answer


# Two targets over two samples run /a, /b, /b, /a: target old gets calls 1 and 4,
# target new gets calls 2 and 3.
@pytest.mark.parametrize(
    ("steps_by_call", "expected"),
    [
        pytest.param(
            {1: {"x": 0.5}, 2: {"x": 0.25}, 3: {"x": 0.75}, 4: {"x": 0.125}},
            [{"x": 0.5}, {"x": 0.75}],
            id="steps-differ-across-runs",
        ),
        pytest.param({}, [{}, {}], id="no-run-states-a-step"),
    ],
)
async def test_collect_samples_when_runs_state_steps_does_keep_each_targets_largest_step_per_metric(
    monkeypatch: pytest.MonkeyPatch,
    steps_by_call: dict[int, dict[str, float]],
    expected: list[dict[str, float]],
):
    install_exec(monkeypatch, SAMPLING_EXEC, _stepped_runs(steps_by_call))
    options = SamplingOptions(bench="run", prepare=None, samples=2, timeout_seconds=1.0)

    result = await collect_samples(
        STEPPED_ADAPTER, two_in_place_targets(), options, asyncio.Event()
    )

    assert [ts.steps for ts in result] == expected


def _run_under_two_runtimes(call: int) -> ExecResult:
    """Name runtimes whose first-seen order is neither sorted nor last-seen order."""
    first = "deno" if call == 1 else "bun"
    return expected_result(
        build_repset_stdout([repset_result("case", first), repset_result("case", "node")])
    )


async def test_collect_samples_when_runs_report_runtimes_does_keep_each_once_in_first_seen_order(
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(monkeypatch, SAMPLING_EXEC, _run_under_two_runtimes)
    options = SamplingOptions(bench="run", prepare=None, samples=2, timeout_seconds=1.0)

    (collected,) = await collect_samples(
        get_adapter("repset"), one_in_place_target(), options, asyncio.Event()
    )

    assert collected.runtimes == ("deno 1.0.0", "node 1.0.0", "bun 1.0.0")


def _prepare_overruns_the_cap(call: int) -> ExecResult:
    return capped_result() if call == 1 else numbered_sample(call)


async def test_collect_samples_when_prepare_stdout_overran_the_cap_does_still_sample(
    monkeypatch: pytest.MonkeyPatch,
):
    install_exec(monkeypatch, SAMPLING_EXEC, _prepare_overruns_the_cap)
    options = SamplingOptions(bench="run", prepare="prep", samples=1, timeout_seconds=1.0)

    samples = await collect_samples(
        metric_lines_adapter, one_in_place_target(), options, asyncio.Event()
    )

    assert [ts.samples for ts in samples] == [[{"x": 2.0}]]


# ---------------------------------------------------------------------------
# RunOptions.from_config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bench", "samples", "read", "expected"),
    [
        pytest.param("run --filter a", None, "bench", "run --filter a", id="bench"),
        pytest.param(None, 3, "samples", 3, id="samples"),
    ],
)
def test_run_options_from_config_when_override_given_does_replace_the_configured_value(
    bench: str | None, samples: int | None, read: str, expected: str | int
):
    config = resolved_config(bench="run", samples=7)

    run = RunOptions.from_config(config, samples=samples, bench=bench)

    assert getattr(run.sampling, read) == expected
