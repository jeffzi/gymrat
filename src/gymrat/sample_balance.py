"""The refusal of a sample count that cannot balance the run order of its variants."""

from gymrat.errors import GymratError
from gymrat.utils import balanced_counts_around, balancing_cycle, is_balanced


def require_balanced_samples(samples: int, variants: int) -> None:
    """Refuse ``samples`` unless it gives every variant every run position equally often.

    Args:
        samples: The configured number of rounds.
        variants: How many variants each round benches.

    Raises:
        GymratError: ``samples`` is not a positive multiple of the balancing
            cycle for ``variants``. The message names the nearest valid counts
            and the error carries the ``unbalanced-samples`` reason.
    """
    if is_balanced(samples, variants):
        return
    choices = " or ".join(str(count) for count in balanced_counts_around(samples, variants))
    message = (
        f"samples = {samples} cannot balance {variants} variants: "
        f"use a multiple of {balancing_cycle(variants)} ({choices})"
    )
    raise GymratError(message, reason="unbalanced-samples")
