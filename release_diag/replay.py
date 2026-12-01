"""Telemetry replay: what was actually observable at each diagnosis minute.

The scenario carries a full, ground-truth-conditioned telemetry log.  The replay
engine never lets the diagnosis engine see anything that would not have been
observable in real time:

* **passive metrics** - a sample stamped ``m`` is visible only from minute
  ``m + 1``;
* **probes** - a real HTTP probe is visible at the minute it was issued;
* **alerts** - visible at ``received_minute``, which is ``raised_minute + lag``.
  A lagged feed is exactly how "迟到告警" is replayed: at the diagnosis minute
  the alert exists in the log but has not arrived yet.
* **coverage** - the number of samples a window actually contains is itself
  observable and is tracked, so a sudden scope change is visible as a change
  in coverage *and* in the ``sample_count`` series, and the replay refuses to
  compare pre/post windows whose coverage differs without flagging it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .model import Alert, SamplingChange, Telemetry


@dataclass
class Coverage:
    sample_count: int
    scope: str
    complete: bool
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"sample_count": self.sample_count, "scope": self.scope,
                "complete": self.complete, "warnings": list(self.warnings)}


def coverage_of(samples: list[Any], expected_per_min: int, minutes: int,
                scope: str, sampling_change: SamplingChange | None) -> Coverage:
    """Describe how trustworthy ``samples`` are as evidence for ``minutes``."""
    warns: list[str] = []
    if sampling_change is not None:
        # if the change falls inside the window, coverage is mixed
        if samples and (min(s.minute for s in samples) < sampling_change.minute
                        <= max(s.minute for s in samples) + 1):
            warns.append(
                f"sampling scope changed inside window at minute {sampling_change.minute}"
                f" ({sampling_change.old_scope} -> {sampling_change.new_scope})")
    got = len(samples)
    expected = expected_per_min * minutes
    complete = got >= max(1, int(0.9 * expected))
    if not complete:
        warns.append(f"coverage {got}/{expected} samples")
    return Coverage(sample_count=got, scope=scope, complete=complete, warnings=warns)


class Replay:
    """Time-cursor over one scenario's telemetry."""

    def __init__(self, telemetry: Telemetry, sampling_change: SamplingChange | None = None,
                 expected_per_min: dict[str, int] | None = None) -> None:
        self.telemetry = telemetry
        self.sampling_change = sampling_change
        self.expected_per_min = expected_per_min or {}

    def at(self, minute: int) -> Telemetry:
        return self.telemetry.truncate(minute)

    def series_between(self, metric: str, batch: str, lo: int, hi: int,
                       at_min: int) -> list[Any]:
        return [s for s in self.telemetry.series(metric, batch)
                if lo <= s.minute < hi and s.minute < at_min]

    def coverage(self, metric: str, batch: str, lo: int, hi: int, at_min: int) -> Coverage:
        rows = self.series_between(metric, batch, lo, hi, at_min)
        scope = "all"
        if self.sampling_change and at_min >= self.sampling_change.minute \
                and self.sampling_change.batch == batch:
            scope = self.sampling_change.new_scope
        return coverage_of(rows, self.expected_per_min.get(batch, 1), max(0, hi - lo),
                           scope, self.sampling_change)

    def alerts_with_lag(self, at_min: int) -> list[Alert]:
        return self.telemetry.visible_alerts(at_min)

    def pending_alerts(self, at_min: int) -> list[Alert]:
        """Alerts that have been raised but not yet delivered -- the late ones."""
        return [a for a in self.telemetry.alerts
                if a.raised_minute <= at_min < a.received_minute]

    def lag_summary(self, at_min: int) -> dict[str, Any]:
        delivered = [a for a in self.alerts_with_lag(at_min)]
        pending = self.pending_alerts(at_min)
        max_delay = max((a.delay for a in delivered), default=0)
        return {
            "delivered": len(delivered),
            "pending": len(pending),
            "pending_alerts": [a.text or f"{a.source}:{a.metric}" for a in pending],
            "max_delay_min": max_delay,
        }


def sampling_change_visible(change: SamplingChange | None, at_min: int) -> bool:
    return change is not None and at_min >= change.minute
