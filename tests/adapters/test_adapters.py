import pytest

from gymrat.adapters.contract import AdapterError
from gymrat.adapters.registry import get_adapter
from gymrat.errors import GymratError

# ---------------------------------------------------------------------------
# get_adapter — unknown name
# ---------------------------------------------------------------------------


def test_get_adapter_when_name_unknown_does_raise_gymrat_error_describing_valid_adapters():
    with pytest.raises(GymratError) as excinfo:
        get_adapter("unknown")

    error = excinfo.value
    # An adapter error would gain a class-name prefix on the CLI; this one names no adapter fault.
    assert not isinstance(error, AdapterError)
    assert '"unknown"' in str(error)
    assert all(
        name in (error.hint or "") for name in ("metric-lines", "mitata", "repset", "tinybench")
    )
