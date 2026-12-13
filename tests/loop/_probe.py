"""The recorded baseline rounds shared by the probe engine and CLI tests."""

from __future__ import annotations

#: The rounds the recorded baseline reports, whose ``total_ms`` median is 100.
BASELINE_SAMPLES: tuple[dict[str, float], ...] = ({"total_ms": 98.0}, {"total_ms": 102.0})
