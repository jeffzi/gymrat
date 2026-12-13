"""The contract every bench-harness adapter satisfies.

An adapter turns a bench harness's stdout into a :class:`ParsedOutput`: gymrat's
metric map, plus the step of each metric whose step the output states and the
versions the output names. Every adapter satisfies the :class:`Adapter` contract.

An adapter sends a complaint about each part of the output it cannot read cleanly
to a :data:`~gymrat.utils.WarnSink`; most such parts (a line, a run, a benchmark,
a task, a duplicate name, a metric name with an empty path segment or an empty
kind) are skipped, so every name an adapter emits follows the grammar of
:mod:`gymrat.metric_name`. It raises :class:`AdapterError`, aborting the whole
parse, when the output yields no usable metric or a metric name with more than one
``#``.
"""

from dataclasses import dataclass
from typing import Final, Protocol

from gymrat.errors import GymratError
from gymrat.utils import WarnSink, warn_to_stderr


class AdapterError(GymratError):
    """A bench script produced output the adapter could not read.

    The class itself is the signal: the CLI error formatter matches on it to
    prefix the message with the class name, which is what tells the user the
    fault is in their bench script's output rather than in gymrat's git or
    config handling. Adapters raise this and nothing else for unparseable
    output.
    """


@dataclass(frozen=True, slots=True)
class ParsedOutput:
    """What an adapter reads from one bench run's stdout.

    Attributes:
        metrics: One value per metric name.
        steps: The step of each metric whose step the output states: the
            smallest amount by which its value can change, a positive number in
            the metric's unit. A metric absent from it has no step stated by the
            output.
        versions: Each distinct version the output names, such as
            ``node 26.12.1``, in the order it first names them; empty when the
            output names none.
    """

    metrics: dict[str, float]
    steps: dict[str, float]
    versions: tuple[str, ...]


class Adapter(Protocol):
    """Turns a benchmark harness's stdout into a :class:`ParsedOutput`.

    Conformance is structural: any object exposing ``name`` and ``parse``
    satisfies the protocol without inheriting from it.
    """

    @property
    def name(self) -> str:
        """The adapter's identifier, as named by the ``adapter`` config key."""
        ...

    def parse(self, stdout: str, warn: WarnSink = warn_to_stderr) -> ParsedOutput:
        """Parse ``stdout``, routing complaints to ``warn``.

        Args:
            stdout: The bench script's full standard output.
            warn: Where to send complaints about individual unreadable lines.

        Returns:
            One value per metric name, the step of each metric whose step the
            output states, and the versions the output names.

        Raises:
            AdapterError: When ``stdout`` yields no usable metric, or yields a
                metric name the adapter cannot accept (such as one carrying
                more than one ``#``); either aborts the whole parse.
        """
        ...


TIME_SUFFIX: Final = "#time"
"""Suffix marking a metric name as a time reading, in nanoseconds.

Adapters append it to a metric prefix to form the full metric name, and
:mod:`gymrat.metric_meta` matches on it.
"""

MEMORY_SUFFIX: Final = "#memory"
"""Suffix marking a metric name as a memory reading, in bytes.

Adapters append it to a metric prefix to form the full metric name, and
:mod:`gymrat.metric_meta` matches on it.
"""
