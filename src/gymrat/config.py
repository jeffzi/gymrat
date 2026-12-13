"""The gymrat config surface: its types, its env readers, and the precedence pipeline.

The frozen dataclasses a ``gymrat.toml`` settles into carry their own validation
annotations, so ``TypeAdapter(ConfigFile)`` validates a parsed file directly.
Constructing one in code runs no validation.

Each ``GYMRAT_*`` reader appends a rejected value's problem to the pipeline's
list rather than raising, so the pipeline decides whether a problem throws (the
CLI path) or is collected. An unset variable yields ``None`` so the next source
in the precedence chain -- config file, then built-in default -- can supply the
value.

The pipeline merges flags, env vars, config file, and defaults. One settlement
pipeline serves every caller. :func:`inspect_config` runs it and never raises:
every flag, env var, file, schema, and cross-field problem is gathered into one
list so a caller (a doctor/status command) can report them all at once, and a
settled config is returned only when that list is empty.
:func:`resolve_config` and :func:`resolve_benchless_config` run the same
pipeline and raise the first collected problem.

The checks the pipeline applies beyond the file schema live here too: the blank
flag check, :func:`loop_key_problems` for cross-field rules, and the runbook
path check. :func:`validate_config_dict` runs the schema and the cross-field
rules over an in-memory config.

The file side of the pipeline lives here as well. :func:`load_config_file_collecting`
reads and validates ``gymrat.toml``, collecting every problem.
:func:`validate_config_file` runs the frozen dataclasses through a
pydantic ``TypeAdapter`` and words each failure as a gymrat problem string;
:func:`invalid_value_message` is the one wording that translator and the
cross-field checks share.
"""

import dataclasses
import json
import os
import stat
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, ClassVar, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    Field,
    Strict,
    TypeAdapter,
    ValidationError,
)
from pydantic_core import ErrorDetails

from gymrat.errors import GymratError
from gymrat.model import DEFAULT_UNSTABLE_NOISE_PCT, NOISE_FLOOR_PCT, Direction
from gymrat.session.paths import NotAGitRepositoryError, repo_root
from gymrat.utils import (
    LINE_TERMINATORS,
    NON_BLANK_PATTERN,
    VALUE_ERROR_PREFIX,
    coerce_integer,
    describe_key,
    drop_prefix_errors,
    expected_got,
    first_set,
    is_blank,
    os_error_reason,
    parse_bounded_positive_int,
    phrase_for_error,
)

# ---------------------------------------------------------------------------
# Environment variables
# ---------------------------------------------------------------------------

MAX_TIMEOUT_SECONDS = 2_147_483
"""Largest ``timeout_seconds`` a 32-bit millisecond timer can represent."""

MAX_SAFE_INTEGER = 2**53 - 1
"""Largest ``samples`` count, matching JavaScript's ``Number.MAX_SAFE_INTEGER``.

Every source that can supply ``samples`` -- the ``--samples`` flag,
``GYMRAT_SAMPLES``, and the config file -- shares this ceiling, so the same input
is accepted or rejected no matter which one it arrives through.
"""


CONFIG_ENV = "GYMRAT_CONFIG"
"""The environment variable that names an explicit config file, like ``--config``."""


def absolute_config_env() -> dict[str, str]:
    """Return the inherited :data:`CONFIG_ENV` entry made absolute against the cwd.

    A child gymrat process may start in another working directory than this one,
    so a relative path it inherits would name a different file. Passing the
    absolute path keeps the child on the config this process loads.

    Returns:
        A one-entry mapping holding the absolute path, or an empty one when the
        variable is unset or blank: a blank value is left for the child to
        inherit as is, so it reports the same problem this process does.
    """
    raw = os.environ.get(CONFIG_ENV)
    if raw is None or is_blank(raw):
        return {}
    return {CONFIG_ENV: _absolute_lexical(raw)}


def _absolute_lexical(path: str) -> str:
    # Lexical, not resolved, so the path keeps the symlinks the user named.
    return os.path.normpath(Path(path).absolute())


def _env_problem(env_var: str, phrase: str, raw: str) -> str:
    return f"Invalid value for {env_var}: {expected_got(phrase, raw)}"


def _env_string(env_var: str, problems: list[str]) -> str | None:
    # A whitespace-only value is rejected alongside the empty string: these vars
    # name work to do -- a command to run, or a config path to load -- and a blank
    # value would run as a no-op shell or resolve to a meaningless path.
    raw = os.environ.get(env_var)
    if raw is None:
        return None
    if is_blank(raw):
        problems.append(_env_problem(env_var, "a non-empty string", raw))
        return None
    return raw


def _env_positive_int(env_var: str, maximum: int, problems: list[str]) -> int | None:
    raw = os.environ.get(env_var)
    if raw is None:
        return None
    value = parse_bounded_positive_int(raw, maximum)
    if value is None:
        problems.append(_env_problem(env_var, "a positive integer", raw))
    return value


# ---------------------------------------------------------------------------
# Config types
# ---------------------------------------------------------------------------

Effort = Literal["low", "medium", "high", "xhigh", "max"]
"""The effort dial the CLI and config file both accept for a supervised session."""

# Unknown keys must fail validation so the pipeline reports an "Unknown config key"
# problem; every nested dataclass sets this, not only ``ConfigFile``.
_FORBID_EXTRA = ConfigDict(extra="forbid")


def _reject_line_break_keys(value: object) -> object:
    """Reject any mapping whose key embeds a line terminator.

    A non-mapping falls through to the field's own ``dict``-type error. The
    offending key is JSON-escaped so naming it cannot itself split the reported
    problem across lines.

    Args:
        value: The raw value being validated.

    Returns:
        The value unchanged when it is not a mapping or all keys are clean.

    Raises:
        ValueError: When a mapping key contains a line terminator.
    """
    if not isinstance(value, dict):
        return value
    for key in value:
        if isinstance(key, str) and LINE_TERMINATORS.search(key):
            msg = f"key {json.dumps(key)} must not embed a line break"
            raise ValueError(msg)
    return value


_NoLineBreakKeys = BeforeValidator(_reject_line_break_keys)
_Str = Annotated[str, Strict()]
_NonEmptyStr = Annotated[str, Strict(), Field(pattern=NON_BLANK_PATTERN)]
_Bool = Annotated[bool, Strict()]
_FiniteFloat = Annotated[float, Strict(), Field(allow_inf_nan=False)]
# TOML writes ``5.0`` for a whole number as readily as ``5``; fold it before the strict check.
_PositiveInt = Annotated[int, BeforeValidator(coerce_integer), Strict(), Field(ge=1)]
_PositiveFloat = Annotated[_FiniteFloat, Field(gt=0)]


@dataclass(frozen=True, slots=True)
class MetricEntry:
    """Per-metric overrides declared under the ``metrics`` section.

    A field left as ``None`` keeps the setting the metric would have without this
    entry.

    Attributes:
        direction: Whether a lower or a higher value is better; ``None`` keeps
            lower.
        gating: Whether a regression on this metric fails the run; ``None`` defers
            to the metric's kind entry.
        exact: Whether the verdict comes from the plain median change instead of
            the approximate, noise-aware comparison.
        resolution: The smallest step the metric is measured in, in the metric's
            own unit; a finite number above 0.
    """

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    direction: Direction | None = None
    gating: _Bool | None = None
    exact: _Bool | None = None
    resolution: _PositiveFloat | None = None


@dataclass(frozen=True, slots=True)
class KindEntry:
    """Per-kind overrides declared under the ``kinds`` section.

    Each field applies to every metric of the kind that does not set its own.

    Attributes:
        gating: Whether a regression on a metric of this kind fails the run.
        resolution: The smallest step metrics of this kind are measured in, in
            their own unit; a finite number above 0.
    """

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    gating: _Bool | None = None
    resolution: _PositiveFloat | None = None


def _reject_unusable_variables(variables: dict[str, str]) -> dict[str, str]:
    """Reject any environment variable a command could not be given or could not read.

    Starting a process fails on a name with ``=`` and on a NUL character
    anywhere, so both are refused here, before any run. POSIX accepts an empty
    name that no command can read, so nothing later would report it.

    Args:
        variables: The variables of one env, by name.

    Returns:
        The variables unchanged when every one is usable.

    Raises:
        ValueError: When a name is empty or holds ``=`` or a NUL character, or
            a value holds a NUL character.
    """
    for name, value in variables.items():
        if not name or "=" in name or "\0" in name:
            msg = (
                f"variable name {json.dumps(name)} must not be empty "
                'or contain "=" or a NUL character'
            )
            raise ValueError(msg)
        if "\0" in value:
            msg = f"the value of variable {json.dumps(name)} must not contain a NUL character"
            raise ValueError(msg)
    return variables


@dataclass(frozen=True, slots=True)
class EnvEntry:
    """A named set of environment variables declared under the ``env`` section.

    Attributes:
        vars: The variables' values by name; empty when the env sets none.
    """

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    vars: Annotated[dict[str, _Str], AfterValidator(_reject_unusable_variables)] = field(
        default_factory=dict
    )


def can_name_env(name: str) -> bool:
    """Tell whether ``--env`` could select an env called ``name``.

    ``--env`` refuses a value with ``=`` as an assignment, so it could never select
    such a name. A blank name or one holding a line break cannot be given either.

    Args:
        name: The candidate env name.

    Returns:
        ``True`` when the name is not blank and holds neither ``=`` nor a line terminator.
    """
    return not (is_blank(name) or "=" in name or LINE_TERMINATORS.search(name))


def _reject_unusable_env_names(envs: dict[str, EnvEntry]) -> dict[str, EnvEntry]:
    for name in envs:
        if not can_name_env(name):
            msg = f'env name {json.dumps(name)} must not be blank or contain "="'
            raise ValueError(msg)
    return envs


@dataclass(frozen=True, slots=True)
class StopConfig:
    """Loop stopping criteria declared under the ``stop`` section."""

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    target_value: _FiniteFloat | None = None
    max_iterations: _PositiveInt | None = None


@dataclass(frozen=True, slots=True)
class HooksConfig:
    """Loop lifecycle commands declared under the ``hooks`` section."""

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    before: _NonEmptyStr | None = None
    after: _NonEmptyStr | None = None


@dataclass(frozen=True, slots=True)
class SuperviseConfig:
    """Agent supervision settings declared under the ``supervise`` section."""

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    model: _NonEmptyStr | None = None
    effort: Effort | None = None


@dataclass(frozen=True, slots=True)
class ConfigFile:
    """Parsed ``gymrat.toml`` contents; every key is optional."""

    __pydantic_config__: ClassVar[ConfigDict] = _FORBID_EXTRA

    bench: _NonEmptyStr | None = None
    prepare: _NonEmptyStr | None = None
    adapter: _NonEmptyStr | None = None
    samples: Annotated[_PositiveInt, Field(le=MAX_SAFE_INTEGER)] | None = None
    timeout_seconds: Annotated[_PositiveInt, Field(le=MAX_TIMEOUT_SECONDS)] | None = None
    unstable_noise_pct: Annotated[_FiniteFloat, Field(ge=NOISE_FLOOR_PCT)] | None = None
    metrics: Annotated[dict[str, MetricEntry], _NoLineBreakKeys] | None = None
    kinds: Annotated[dict[str, KindEntry], _NoLineBreakKeys] | None = None
    env: (
        Annotated[dict[str, EnvEntry], AfterValidator(_reject_unusable_env_names), _NoLineBreakKeys]
        | None
    ) = None
    checks: _NonEmptyStr | None = None
    runbook: _NonEmptyStr | None = None
    filter: _Str | None = None
    primary: _NonEmptyStr | None = None
    stop: StopConfig | None = None
    hooks: HooksConfig | None = None
    supervise: SuperviseConfig | None = None


@dataclass(frozen=True, slots=True)
class ConfigFileResult:
    """Outcome of a collecting load.

    Attributes:
        config_file: The parsed config, an empty ``ConfigFile`` when an optional
            file is missing, or ``None`` when the file cannot be read, parsed or
            validated, or a required one is missing.
        exists: Whether the config file existed.
        problems: Every validation problem found; empty when the load succeeded.
    """

    config_file: ConfigFile | None
    exists: bool
    problems: list[str]


@dataclass(frozen=True, slots=True)
class CliFlags:
    """Command-line overrides, named after the flags rather than the config keys."""

    bench: str | None = None
    prepare: str | None = None
    adapter: str | None = None
    samples: int | None = None
    timeout: int | None = None
    config: str | None = None


def config_trace_args(flags: CliFlags, **extra: object) -> dict[str, object]:
    """Trace ``args`` entries for the config-resolving flags every command shares.

    Every command that resolves a config carries the same overrides into its
    command record's ``args``; this reads them off ``flags`` once, dropping
    ``None`` values so an override the caller left at its default never appears
    in the record.

    Args:
        flags: The CLI flags to read config overrides from. Only the fields
            ``CliFlags`` itself declares are read, so a subclass's own fields
            stay out.
        **extra: The command's own entries, placed after the config overrides
            and dropped when ``None`` like them.

    Returns:
        A dict of non-``None`` flag names to their values.
    """
    overrides = {flag.name: getattr(flags, flag.name) for flag in dataclasses.fields(CliFlags)}
    return {key: value for key, value in (overrides | extra).items() if value is not None}


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchlessConfig:
    """A settled configuration for a command that runs no benchmark.

    Every value a non-benchmarking command (``status``, ``keep``) reads is present
    with defaults already applied; ``bench`` is absent because such commands never
    run one. Keyword-only so the required fields can precede the optional ones.

    Attributes:
        adapter: Name of the output adapter that parses benchmark output.
        samples: Number of sample rounds per side.
        timeout_seconds: Maximum seconds per bench invocation.
        unstable_noise_pct: Noise band width, in percent, above which a verdict
            is forced unstable.
        primary: The metric, or the ``geomean`` aggregate, an iteration is
            judged on.
        prepare: Preparation command run before benchmarking, or ``None``.
        metrics: Per-metric overrides keyed by metric name, or ``None``.
        kinds: Per-kind overrides keyed by kind, or ``None``.
        env: Each env's variables, values by variable name, keyed by env name;
            empty when the config file declares none.
        checks: Command a keep must pass, or ``None`` when no checks are
            configured.
        runbook: Path to the runbook file, or ``None``.
        filter: Bench command template carrying the ``{names}`` placeholder that
            narrows a run to named metrics, or ``None``.
        stop: Loop stopping criteria, or ``None``.
        hooks: Loop lifecycle commands, or ``None``.
        supervise: Agent supervision settings, or ``None``.
    """

    adapter: str
    samples: int
    timeout_seconds: int
    unstable_noise_pct: float
    primary: str
    prepare: str | None = None
    metrics: dict[str, MetricEntry] | None = None
    kinds: dict[str, KindEntry] | None = None
    env: dict[str, dict[str, str]] = field(default_factory=dict)
    checks: str | None = None
    runbook: str | None = None
    filter: str | None = None
    stop: StopConfig | None = None
    hooks: HooksConfig | None = None
    supervise: SuperviseConfig | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedConfig(BenchlessConfig):
    """A settled run configuration: every value a run needs, including ``bench``."""

    bench: str


CONFIG_FILENAME = "gymrat.toml"
"""The config file basename the CLI writes, loads, and probes for."""

GEOMEAN_PRIMARY = "geomean"
"""The primary that aggregates every gating metric rather than naming one."""

FILTER_PLACEHOLDER = "{names}"
"""The token a ``filter`` command must carry, where the loop substitutes benchmark names."""

CONFIG_DEFAULTS = BenchlessConfig(
    adapter="metric-lines",
    samples=12,
    timeout_seconds=1800,
    unstable_noise_pct=DEFAULT_UNSTABLE_NOISE_PCT,
    primary=GEOMEAN_PRIMARY,
)
"""Built-in fallbacks for the fields no flag, env var, or config file sets.

They are the configuration a command settles on when nothing else names one.
"""

# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


_CONFIG_ADAPTER = TypeAdapter(ConfigFile)


def invalid_value_message(field_name: str, expected_phrase: str, value: object) -> str:
    """Word an invalid-value problem.

    The single shape both the schema translator and the cross-field settlement
    checks report.

    Args:
        field_name: Dotted name of the offending config field.
        expected_phrase: Human-readable description of the expected shape.
        value: The actual value that failed validation.

    Returns:
        A human-readable problem string naming the field, its expected shape,
        and the actual value.
    """
    return f"Invalid config value for {field_name}: {expected_got(expected_phrase, value)}"


def _message_for_error(error: ErrorDetails) -> str:
    """Translate one pydantic error into a gymrat-worded problem string.

    A custom validator (the line-break key guard, the env checks) already
    knows why it refused the value, so its own message is reported: a shape
    phrase would describe a fault the value does not have.

    Args:
        error: The pydantic error detail to translate.

    Returns:
        The problem string describing the validation failure.
    """
    key = describe_key(error["loc"])
    if error["type"] == "unexpected_keyword_argument":
        return f"Unknown config key: {key}"
    if error["type"] == "value_error":
        detail = error["msg"].removeprefix(VALUE_ERROR_PREFIX)
        return f"Invalid config value for {key}: {detail}"
    return invalid_value_message(key, phrase_for_error(error), error["input"])


def validate_config_file(data: dict[str, object]) -> tuple[ConfigFile | None, list[str]]:
    """Validate parsed config data into a :class:`ConfigFile`.

    Never raises, so callers can collect and display all errors at once.

    Args:
        data: Raw config data, shaped like a parsed ``gymrat.toml``.

    Returns:
        A ``(config_file, problems)`` pair: the validated :class:`ConfigFile`
        (``None`` on failure) and any validation problems.
    """
    try:
        config_file = _CONFIG_ADAPTER.validate_python(data)
    except ValidationError as exc:
        return None, [_message_for_error(error) for error in drop_prefix_errors(exc.errors())]
    return config_file, []


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


def _reason(exc: OSError | ValueError) -> str:
    # A ValueError here is undecodable config bytes or a NUL byte in the path: no OS wording.
    return os_error_reason(exc) if isinstance(exc, OSError) else str(exc)


def load_config_file_collecting(path: str | Path, *, required: bool) -> ConfigFileResult:
    """Load and validate a config file, collecting every problem.

    A read failure is reported as a problem rather than raised, and so is a
    document the parser cannot finish: one with invalid syntax, with an integer
    literal longer than the interpreter converts, or nested past its recursion
    limit. Decoding as ``utf-8-sig`` drops the byte-order mark Windows editors
    prepend, which TOML parsing would otherwise reject.

    Args:
        path: Path to the ``gymrat.toml`` file.
        required: When ``True``, an absent file is itself a reported problem.

    Returns:
        A :class:`ConfigFileResult` carrying the parsed config (when valid),
        whether the file existed, and every validation problem found.
    """
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        if required:
            return ConfigFileResult(
                config_file=None,
                exists=False,
                problems=[f"Config file not found at {config_path}"],
            )
        return ConfigFileResult(config_file=ConfigFile(), exists=False, problems=[])
    except (OSError, ValueError) as exc:
        problem = f"Cannot read config file at {config_path}: {_reason(exc)}"
        return ConfigFileResult(config_file=None, exists=True, problems=[problem])

    try:
        data = tomllib.loads(text)
    except (ValueError, RecursionError) as exc:
        problem = f"Failed to parse config file at {config_path}: {exc}"
        return ConfigFileResult(config_file=None, exists=True, problems=[problem])
    config_file, problems = validate_config_file(data)
    return ConfigFileResult(config_file=config_file, exists=True, problems=problems)


# ---------------------------------------------------------------------------
# Settlement pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConfigInspection:
    """Outcome of a collecting inspection.

    Attributes:
        config_path: Path of the config file that applies, or ``None`` when
            none applies.
        problems: Every problem found while settling the configuration.
        config: The settled configuration; populated only when ``problems`` is
            empty.
        bench: The bench command; populated only when ``problems`` is empty and
            one is set. It lives here rather than on ``config`` because it has
            no default and a benchless settlement may legitimately lack one.
    """

    config_path: str | None
    problems: list[str]
    config: BenchlessConfig | None = None
    bench: str | None = None


def find_implicit_base() -> str:
    """Return the anchor directory for the implicit ``gymrat.toml`` lookup.

    Inside a git repository the config lives at the repo root, so moving the cwd
    into a subdirectory must not lose it. Only git placing the cwd outside every
    repository falls back to the process cwd: a git that declines to answer says
    nothing about where the cwd sits, and anchoring there would silently read
    the wrong config.

    Returns:
        The git repository root, or the current working directory when git
        places it outside every repository.

    Raises:
        GymratError: When git declines to answer for the current working
            directory (dubious ownership, an unreadable ``.git``, a git that
            cannot run), carrying git's diagnostics.
    """
    try:
        return repo_root()
    except NotAGitRepositoryError:
        return str(Path.cwd())


def merge_config(flags: CliFlags, config_file: ConfigFile) -> BenchlessConfig:
    """Merge flags, config file, and defaults into every setting but ``bench``.

    ``bench`` is settled separately: benchmarking commands spread it into the
    result, and the rest never ask for it.

    Args:
        flags: CLI flags, taking precedence over the config file where set.
        config_file: Parsed config file, filling in fields the flags leave unset.

    Returns:
        The merged :class:`BenchlessConfig` with every field resolved from its
        highest-precedence source.
    """
    return BenchlessConfig(
        adapter=flags.adapter or config_file.adapter or CONFIG_DEFAULTS.adapter,
        samples=first_set(flags.samples, config_file.samples, default=CONFIG_DEFAULTS.samples),
        timeout_seconds=first_set(
            flags.timeout, config_file.timeout_seconds, default=CONFIG_DEFAULTS.timeout_seconds
        ),
        unstable_noise_pct=first_set(
            config_file.unstable_noise_pct, default=CONFIG_DEFAULTS.unstable_noise_pct
        ),
        primary=config_file.primary or CONFIG_DEFAULTS.primary,
        prepare=first_set(flags.prepare, default=config_file.prepare),
        metrics=config_file.metrics,
        kinds=config_file.kinds,
        env={name: entry.vars for name, entry in (config_file.env or {}).items()},
        checks=config_file.checks,
        runbook=config_file.runbook,
        filter=config_file.filter,
        stop=config_file.stop,
        hooks=config_file.hooks,
        supervise=config_file.supervise,
    )


def loop_key_problems(config: BenchlessConfig) -> list[str]:
    """Return the cross-field violations the schema alone cannot express.

    ``filter`` must carry its placeholder, and ``stop.target_value`` only makes
    sense when ``primary`` names a metric — the geomean is a ratio, not a value.

    Args:
        config: The merged config to check for cross-field violations.

    Returns:
        The list of cross-field problem strings found, empty when none.
    """
    problems: list[str] = []
    if config.filter is not None and FILTER_PLACEHOLDER not in config.filter:
        problems.append(
            invalid_value_message(
                "filter",
                f"a string containing the {FILTER_PLACEHOLDER} placeholder",
                config.filter,
            )
        )
    if (
        config.stop is not None
        and config.stop.target_value is not None
        and config.primary == GEOMEAN_PRIMARY
    ):
        problems.append(
            "Invalid config value for stop.target_value: it needs primary to name a metric, "
            f"not {json.dumps(GEOMEAN_PRIMARY)}"
        )
    return problems


def validate_config_dict(config: dict[str, object]) -> None:
    """Validate an in-memory config dict the same way a loaded ``gymrat.toml`` is.

    Runs the strict schema (``extra="forbid"``) and the cross-field loop-key
    checks over ``config``. Lets a writer (the init scaffold) reject a config
    before touching disk without a temp-file round-trip.

    Args:
        config: In-memory config data, shaped like a parsed ``gymrat.toml``.

    Raises:
        GymratError: On the first schema or cross-field validation problem.
    """
    config_file, problems = validate_config_file(config)
    if config_file is not None:
        problems = loop_key_problems(merge_config(CliFlags(), config_file))
    if problems:
        raise GymratError(problems[0])


def _collect_flag_problems(flags: CliFlags) -> list[str]:
    """Return one problem per blank (empty or whitespace-only) string flag.

    Flags bypass the file schema, so ``--bench ""`` or ``--bench "   "`` is the
    one way a blank string reaches a settled field. Each message names the flag,
    not the config key, because the flag is what the user typed.

    Args:
        flags: The command-line overrides to check.

    Returns:
        The problem strings, in flag order; empty when no flag is blank.
    """
    return [
        invalid_value_message(f"--{field_name}", "a non-empty string", value)
        for field_name in ("bench", "prepare", "adapter", "config")
        if (value := getattr(flags, field_name)) is not None and is_blank(value)
    ]


def _collect_env_flags(flags: CliFlags) -> tuple[CliFlags, list[str]]:
    """Read every ``GYMRAT_*`` field flag whose flag is unset, collecting problems.

    An env var is consulted only when its flag is ``None`` (a flag always wins
    without the env var's validation firing). ``GYMRAT_CONFIG`` is handled in
    :func:`_resolve_config_source` because it selects the file, not a field.

    Args:
        flags: The CLI flags to check for unset fields before reading env vars.

    Returns:
        An ``(effective, problems)`` pair: the flags with every unset field
        filled from its env var, and any validation problems encountered.
    """
    problems: list[str] = []
    # Keyword arguments evaluate left to right, which fixes the problem order; a
    # conditional expression reads the env var only when its flag is unset.
    effective = replace(
        flags,
        bench=flags.bench if flags.bench is not None else _env_string("GYMRAT_BENCH", problems),
        prepare=(
            flags.prepare if flags.prepare is not None else _env_string("GYMRAT_PREPARE", problems)
        ),
        adapter=(
            flags.adapter if flags.adapter is not None else _env_string("GYMRAT_ADAPTER", problems)
        ),
        samples=(
            flags.samples
            if flags.samples is not None
            else _env_positive_int("GYMRAT_SAMPLES", MAX_SAFE_INTEGER, problems)
        ),
        timeout=(
            flags.timeout
            if flags.timeout is not None
            else _env_positive_int("GYMRAT_TIMEOUT", MAX_TIMEOUT_SECONDS, problems)
        ),
    )
    return effective, problems


def _resolve_config_source(
    flags: CliFlags, base_dir: str | Path | None
) -> tuple[str | None, ConfigFile | None, list[str]]:
    """Resolve which config file to load, load it, and report any problems.

    A broken config source (blank ``--config``, blank ``GYMRAT_CONFIG``) skips
    file loading, so the merge still yields defaults without probing the
    filesystem.

    Args:
        flags: Command-line overrides, consulted for an explicit ``--config``.
        base_dir: Anchor for the implicit ``gymrat.toml`` lookup; falls back to
            :func:`find_implicit_base` when ``None``.

    Returns:
        A ``(config_path, config_file, problems)`` triple: the resolved path,
        absolute for an explicit one (``None`` when no file applies), the
        parsed config (``None`` on fatal read/parse failure, an empty
        ``ConfigFile`` when the config source is blank), and any problems found.

    Raises:
        GymratError: When the implicit lookup runs and git declines to answer
            for the current working directory.
    """
    explicit_config = flags.config
    if explicit_config is None:
        env_problems: list[str] = []
        explicit_config = _env_string(CONFIG_ENV, env_problems)
        if env_problems:
            return None, ConfigFile(), env_problems
    elif is_blank(explicit_config):
        # A whitespace-only --config is as blank as an empty one, and
        # `_collect_flag_problems` has already reported it; probing it on disk would
        # add a second problem for a path the user never named.
        return None, ConfigFile(), []

    if explicit_config is not None:
        # Absolute, so a child process started in another working directory loads
        # the same file.
        resolved_path = _absolute_lexical(explicit_config)
    else:
        anchor = base_dir if base_dir is not None else find_implicit_base()
        resolved_path = str(Path(anchor) / CONFIG_FILENAME)
    required = explicit_config is not None
    file_result = load_config_file_collecting(resolved_path, required=required)

    config_path = resolved_path if (required or file_result.exists) else None
    return config_path, file_result.config_file, file_result.problems


def _resolve_runbook(
    config: BenchlessConfig, config_path: str | None, problems: list[str]
) -> BenchlessConfig:
    """Settle ``config.runbook`` against the config's directory, or record why it cannot be.

    A runbook is checked only when a config path exists, since it is authored
    relative to the directory the config lives in.

    Args:
        config: The settled config whose ``runbook`` field to resolve.
        config_path: Path to the loaded config file, or ``None`` when none applies.
        problems: The running problem list; appended to in place when the
            runbook cannot be resolved.

    Returns:
        The config with ``runbook`` joined onto the config file's directory and
        normalized (absolute only when ``config_path`` is), or unchanged when no
        resolution is needed or a problem was recorded.
    """
    if config.runbook is None or config_path is None:
        return config
    config_dir = Path(config_path).parent
    resolved = os.path.normpath(config_dir / config.runbook)
    try:
        info = Path(resolved).stat()
    except FileNotFoundError:
        info = None
    except (OSError, ValueError) as exc:
        problems.append(f"Cannot read runbook path {json.dumps(config.runbook)}: {_reason(exc)}")
        return config
    if info is None or not stat.S_ISREG(info.st_mode):
        problems.append(
            invalid_value_message("runbook", "a path to an existing file", config.runbook)
        )
        return config
    return replace(config, runbook=resolved)


def inspect_config(flags: CliFlags, base_dir: str | Path | None = None) -> ConfigInspection:
    """Settle a benchless configuration, collecting each config problem rather than raising it.

    Args:
        flags: Command-line overrides.
        base_dir: Anchor for the implicit ``gymrat.toml`` lookup; falls back to the
            git repository root or the cwd when ``None``.

    Returns:
        A :class:`ConfigInspection` whose ``config`` and ``bench`` are populated
        only when no problems were found.

    Raises:
        GymratError: When ``base_dir`` is ``None``, no config file is named, and
            git declines to answer for the current working directory.
    """
    problems = _collect_flag_problems(flags)

    effective, env_problems = _collect_env_flags(flags)
    problems.extend(env_problems)

    config_path, config_file, source_problems = _resolve_config_source(flags, base_dir)
    problems.extend(source_problems)

    if config_file is None:
        return ConfigInspection(config_path=config_path, problems=problems)

    config = merge_config(effective, config_file)
    problems.extend(loop_key_problems(config))
    config = _resolve_runbook(config, config_path, problems)

    if problems:
        return ConfigInspection(config_path=config_path, problems=problems)

    bench = effective.bench if effective.bench is not None else config_file.bench
    return ConfigInspection(
        config_path=config_path,
        problems=[],
        config=config,
        bench=bench,
    )


def _settle_or_raise(
    flags: CliFlags, base_dir: str | Path | None
) -> tuple[BenchlessConfig, str | None]:
    inspection = inspect_config(flags, base_dir)
    if inspection.config is None:
        raise GymratError(inspection.problems[0])
    return inspection.config, inspection.bench


def resolve_benchless_config(
    flags: CliFlags, base_dir: str | Path | None = None
) -> BenchlessConfig:
    """Settle everything :func:`resolve_config` does except ``bench``.

    Use for a command that runs no benchmark: it settles the same values without
    demanding a bench command none of them would run.

    Args:
        flags: CLI flags, taking precedence over env vars and the config file.
        base_dir: Directory to anchor the implicit config-file lookup to, or
            ``None`` to use :func:`find_implicit_base`.

    Returns:
        The fully settled :class:`BenchlessConfig`.

    Raises:
        GymratError: With the first problem :func:`inspect_config` collects, when
            a flag, env var, config file, cross-field check, or runbook fails to
            validate, or when the implicit lookup finds git declining to answer
            for the current working directory.
    """
    config, _ = _settle_or_raise(flags, base_dir)
    return config


def resolve_config(flags: CliFlags, base_dir: str | Path | None = None) -> ResolvedConfig:
    """Settle a run configuration from flags, env vars, config file, and defaults.

    ``bench`` has no default and must come from a flag or the config file.

    Args:
        flags: CLI flags, taking precedence over env vars and the config file.
        base_dir: Directory to anchor the implicit config-file lookup to, or
            ``None`` to use :func:`find_implicit_base`.

    Returns:
        The fully settled :class:`ResolvedConfig` including ``bench``.

    Raises:
        GymratError: With the first problem :func:`inspect_config` collects,
            when ``bench`` is missing from both flags and the config file, or
            when the implicit lookup finds git declining to answer for the
            current working directory.
    """
    config, bench = _settle_or_raise(flags, base_dir)
    if bench is None:
        message = "bench is required. Provide it via --bench flag or in config file."
        raise GymratError(message)
    parent_fields = {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
    return ResolvedConfig(bench=bench, **parent_fields)
