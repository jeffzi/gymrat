"""Metric-metadata resolution for collected samples.

For each metric name the samples carry, the name's suffix gives the unit and
resolution, and the kind and short name when it carries one (otherwise ``other``
and the metric name itself); direction defaults to lower, gating to on and exact
to off. A step the bench output stated for the metric overrides the suffix's
resolution, a per-kind config entry may set gating and resolution, and a
per-metric entry overrides direction, gating, exact and resolution.

Resolving metadata from samples also warns about a time metric with no
resolution whose readings look like a quantized timer's.
"""

import itertools
from collections.abc import Sequence
from typing import Final

from gymrat.adapters.contract import MEMORY_SUFFIX, TIME_SUFFIX
from gymrat.config import GEOMEAN_PRIMARY, KindEntry, MetricEntry, ResolvedConfig
from gymrat.model import GEOMEAN_DIRECTION, Direction, MetricUnit, ResolvedMetricMeta
from gymrat.report.format import format_value
from gymrat.sampling import VariantSamples, raise_steps
from gymrat.utils import WarnSink, first_set, median, own_values, warn_to_stderr

DEFAULT_METRIC_KIND: Final[str] = "other"
"""The kind a metric falls under when its name ends in neither ``#time`` nor ``#memory``."""

_DEFAULT_DIRECTION: Final[Direction] = "lower"
"""Which way is better for a metric whose ``metrics`` entry sets no direction."""

_DEFAULT_GATING = True
"""Whether a metric gates when neither a ``metrics`` entry nor a ``kinds`` entry names it."""


_SUFFIX_DEFAULTS: Final[tuple[tuple[str, MetricUnit, str, float | None], ...]] = (
    (TIME_SUFFIX, "ns", "time", None),
    (MEMORY_SUFFIX, "bytes", "memory", 1.0),
)
"""Metric name suffixes and the unit, kind and resolution each one implies.

A memory metric counts whole bytes, so its resolution is one byte. A time metric has
no resolution by name alone, because a timer's step depends on the machine; an
adapter can still state one it reads from the output, through
:attr:`~gymrat.adapters.contract.ParsedOutput.steps`.
"""


def _suffix_defaults(name: str) -> tuple[MetricUnit | None, str, str, float | None]:
    """The unit, kind, short name and resolution a metric's name alone gives it."""
    for suffix, unit, kind, resolution in _SUFFIX_DEFAULTS:
        if name.endswith(suffix):
            return unit, kind, name.removesuffix(suffix), resolution
    return None, DEFAULT_METRIC_KIND, name, None


def resolve_metric_meta(
    name: str,
    entry: MetricEntry | None,
    config_kinds: dict[str, KindEntry] | None,
    *,
    stated_step: float | None = None,
) -> ResolvedMetricMeta:
    """Resolve one metric's metadata from its config entry, its kind and its name.

    What the name's suffix says is the base, with direction lower. The ``metrics``
    entry overrides direction, gating, exact and resolution wherever it sets them.
    Gating and resolution the entry leaves unset come from the ``kinds`` entry of
    the metric's kind; past that, gating is on and resolution is the stated step,
    else the suffix's. A ``kinds`` entry for another kind is ignored.

    Every reader of a metric's direction resolves it here, so a verdict and a
    display of the same metric cannot disagree about which way is better.

    Args:
        name: The metric's full name, as the adapter reports it.
        entry: The metric's ``metrics`` entry from config, or ``None`` when
            config does not name it.
        config_kinds: Per-kind overrides from config, keyed by kind name, or
            ``None``.
        stated_step: The step the bench output stated for the metric, or
            ``None`` when it stated none.

    Returns:
        The metric's resolved metadata.
    """
    unit, kind, short_name, suffix_resolution = _suffix_defaults(name)
    metric_entry = entry if entry is not None else MetricEntry()
    direction = first_set(metric_entry.direction, default=_DEFAULT_DIRECTION)
    kind_entry = (config_kinds or {}).get(kind, KindEntry())

    gating = first_set(metric_entry.gating, kind_entry.gating, default=_DEFAULT_GATING)
    resolution = first_set(
        metric_entry.resolution, kind_entry.resolution, stated_step, default=suffix_resolution
    )

    exact = first_set(metric_entry.exact, default=False)

    return ResolvedMetricMeta(
        direction=direction,
        gating=gating,
        exact=exact,
        unit=unit,
        resolution=resolution,
        kind=kind,
        short_name=short_name,
    )


def primary_direction(config: ResolvedConfig) -> Direction:
    """Whether a lower or a higher value of the configured primary is the better outcome.

    Args:
        config: The resolved config, naming the primary, its metric entries and
            kinds.

    Returns:
        :data:`~gymrat.model.GEOMEAN_DIRECTION` for the geomean primary,
        otherwise the direction the named metric resolves to.
    """
    if config.primary == GEOMEAN_PRIMARY:
        return GEOMEAN_DIRECTION
    entry = config.metrics.get(config.primary) if config.metrics is not None else None
    return resolve_metric_meta(config.primary, entry, config.kinds).direction


def resolve_metric_meta_from_samples(
    variants: Sequence[VariantSamples],
    config_metrics: dict[str, MetricEntry] | None,
    config_kinds: dict[str, KindEntry] | None,
    *,
    warn: WarnSink = warn_to_stderr,
) -> dict[str, ResolvedMetricMeta]:
    """Collect every metric name across the variants' samples and resolve its metadata.

    The union of names is taken in first-appearance order across the flattened
    samples, so the resolved metadata — and every report drawn from it — reads in
    the order the run first reported each metric. Each metric resolves as
    :func:`resolve_metric_meta` describes, its stated step the largest any
    variant stated for it.

    A statistical ``ns`` metric with no resolution gets one warning when its
    readings look quantized. Readings pool across variants, and readings within
    a millionth of the median count as one distinct value. The rule depends on
    how many distinct values there are:

    - Four or more, with a nonzero median: the readings are fitted to a timer
      step, found by a tolerant greatest common divisor of the gaps between
      distinct values, that every gap lies within a millionth of the median of
      a whole multiple of. The warning names it when it is above 0.5% of the
      median's magnitude. A finer step, or none that fits every gap, fits no
      timer: no warning.
    - Fewer than four, or a zero median: some variant must read one value at
      least twice, and either every reading is that value (the warning names
      no step) or the smallest gap is above 0.5% of the median's magnitude
      (the warning names that gap as an upper bound on the step).

    The warning never changes the resolved metadata.

    Args:
        variants: Each variant's per-round metric records and the largest step
            its runs stated for each metric.
        config_metrics: Per-metric overrides from config, keyed by metric name,
            or ``None``.
        config_kinds: Per-kind overrides from config, keyed by kind name, or
            ``None``.
        warn: Where the warning about quantized readings goes.

    Returns:
        The resolved metadata for each metric, keyed by metric name.
    """
    sample_sets = [variant.samples for variant in variants]
    names = dict.fromkeys(name for samples in sample_sets for sample in samples for name in sample)

    stated_steps: dict[str, float] = {}
    for variant in variants:
        raise_steps(stated_steps, variant.steps)

    resolved = {
        name: resolve_metric_meta(
            name,
            config_metrics.get(name) if config_metrics is not None else None,
            config_kinds,
            stated_step=stated_steps.get(name),
        )
        for name in names
    }
    for name, meta in resolved.items():
        if meta.unit != "ns" or meta.exact or meta.resolution is not None:
            continue
        message = _quantized_readings_warning(
            name, [own_values(samples, name) for samples in sample_sets]
        )
        if message is not None:
            warn(message)
    return resolved


_SAME_VALUE_FRACTION = 1e-6
"""Readings closer than this fraction of the median count as one value."""

_QUANTIZED_GAP_FRACTION = 0.005
"""A timer step above this fraction of the median makes readings look quantized."""

_MIN_FIT_READINGS = 4
"""Distinct readings needed to fit a timer step rather than bound it by the smallest gap."""

_RESOLUTION_ADVICE = (
    "Set `resolution` to the timer's tick divided by the calls each reading averages, "
    "or time more iterations per reading"
)


def _tolerant_gcd(
    first: float, first_error: float, second: float, second_error: float
) -> tuple[float, float]:
    # Each value carries a bound on its error. A remainder of larger - q * smaller
    # inherits larger's error plus q times smaller's, so the bound a remainder is
    # compared against grows with the quotient. Remainders at least halve every
    # two rounds and every error is at least the tolerance the callers start from,
    # so the loop is logarithmic in larger / tolerance however far apart the two
    # sit. Both values must be positive: a remainder above its error bound is.
    (larger, larger_error), (smaller, smaller_error) = sorted(
        ((first, first_error), (second, second_error)), reverse=True
    )
    while True:
        quotient, remainder = divmod(larger, smaller)
        remainder_error = larger_error + quotient * smaller_error
        if remainder <= remainder_error or smaller - remainder <= remainder_error + smaller_error:
            return smaller, smaller_error
        larger, larger_error, smaller, smaller_error = (
            smaller,
            smaller_error,
            remainder,
            remainder_error,
        )


def _fitted_step(gaps: list[float], min_step: float, tolerance: float) -> float | None:
    # The tolerant gcd only seeds the whole-number multiples of each gap: its
    # result carries accumulated error, so the step itself is the midpoint of the
    # range every gap allows, which keeps every gap within the tolerance of its
    # multiple. A gap that rounds to zero multiples leaves no step to fit.
    seed, seed_error = gaps[0], tolerance
    for gap in gaps[1:]:
        seed, seed_error = _tolerant_gcd(seed, seed_error, gap, tolerance)
    multiples = [round(gap / seed) for gap in gaps]
    if 0 in multiples:
        return None
    fitted = list(zip(gaps, multiples, strict=True))
    lowest = max((gap - tolerance) / multiple for gap, multiple in fitted)
    highest = min((gap + tolerance) / multiple for gap, multiple in fitted)
    step = median((lowest, highest))
    fits = all(abs(gap - multiple * step) <= tolerance for gap, multiple in fitted)
    return step if fits and step > min_step else None


def _quantized_readings_warning(name: str, per_variant: list[list[float]]) -> str | None:
    pooled = sorted(value for values in per_variant for value in values)
    middle = median(pooled)
    tolerance = abs(middle) * _SAME_VALUE_FRACTION
    min_step = abs(middle) * _QUANTIZED_GAP_FRACTION
    distinct: list[float] = []
    for value in pooled:
        if not distinct or value - distinct[-1] > tolerance:
            distinct.append(value)
    gaps = [later - earlier for earlier, later in itertools.pairwise(distinct)]

    if len(distinct) >= _MIN_FIT_READINGS and middle != 0:
        fitted = _fitted_step(gaps, min_step, tolerance)
        if fitted is None:
            return None
        step = format_value(fitted, "ns")
        return f"warning: {name}: readings sit on a timer step of {step}. {_RESOLUTION_ADVICE}"

    repeats = any(
        later - earlier <= tolerance
        for values in per_variant
        for earlier, later in itertools.pairwise(sorted(values))
    )
    if not repeats:
        return None
    gap = min(gaps, default=None)
    if gap is not None and gap <= min_step:
        return None
    bound = "" if gap is None else f"; its step is at most {format_value(gap, 'ns')}"
    return (
        f"warning: {name}: readings repeat as a quantized timer's would{bound}. "
        f"{_RESOLUTION_ADVICE}"
    )
