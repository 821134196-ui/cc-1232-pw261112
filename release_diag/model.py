"""Core data model: release structure, telemetry, injected ground truth.

Time is integer "minutes" from scenario start. Windows are half-open ``[lo, hi)``.
A passive metric sample recorded at minute ``m`` covers ``[m, m+1)`` and is
visible to a diagnosis made at ``T`` only when ``m < T``. Probes and alerts are
visible at ``T`` when their observation/receipt minute is ``<= T``.  An alert
raised about minute ``m`` but delivered at ``m + lag`` is therefore invisible
until ``m + lag`` -- this is how late alerts are replayed.

The diagnosis engine receives the release model and the telemetry only. The
ground truth (``GroundTruth``) is used exclusively to audit the inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


# ---------------------------------------------------------------------------
# Release structure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeployStep:
    """A version/config state that became effective at ``at_min``."""

    at_min: int
    version: str
    config: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"at_min": self.at_min, "version": self.version,
                "config": dict(self.config)}


@dataclass
class Batch:
    """A group of instances rolled out together.

    ``history`` starts with the batch's state at minute 0 and appends rollout
    waves. ``instance_ids`` may be empty for a synthetic replay where no host
    labels were recorded; if present they are used for probe attribution.
    """

    service: str
    id: str
    instance_ids: tuple[str, ...]
    history: tuple[DeployStep, ...]

    def __post_init__(self) -> None:
        if not self.history:
            raise ValueError(f"batch {self.service}/{self.id} has no deploy history")
        prev = -10**12
        for step in self.history:
            if step.at_min < prev:
                raise ValueError(
                    f"batch {self.service}/{self.id} history is not time-ordered")
            prev = step.at_min

    def step_at(self, minute: int) -> DeployStep:
        chosen = self.history[0]
        for step in self.history:
            if step.at_min <= minute:
                chosen = step
            else:
                break
        return chosen

    def changes_in(self, lo: int, hi: int) -> tuple[DeployStep, ...]:
        """Steps effective in ``[lo, hi)``, excluding the initial state."""
        return tuple(s for s in self.history[1:] if lo <= s.at_min < hi)

    def baseline(self) -> DeployStep:
        return self.history[0]


@dataclass
class Service:
    name: str
    batches: tuple[Batch, ...]

    def batch(self, batch_id: str) -> Batch:
        for b in self.batches:
            if b.id == batch_id:
                return b
        raise KeyError(f"service {self.name} has no batch {batch_id}")

    def __post_init__(self) -> None:
        for b in self.batches:
            if b.service != self.name:
                raise ValueError(f"batch {b.id} claims service {b.service}")

    def versions_in(self, lo: int, hi: int) -> set[str]:
        out: set[str] = set()
        for b in self.batches:
            out.add(b.step_at(lo).version)
            for step in b.changes_in(lo, hi):
                out.add(step.version)
        return out


@dataclass
class Release:
    """One or more services under simultaneous rolling upgrade."""

    services: Mapping[str, Service]
    start_min: int = 0

    def all_batches(self) -> list[Batch]:
        return [b for svc in self.services.values() for b in svc.batches]

    def batch(self, batch_id: str) -> Batch:
        for b in self.all_batches():
            if b.id == batch_id:
                return b
        raise KeyError(batch_id)

    def service_for_batch(self, batch_id: str) -> Service:
        return self.services[self.batch(batch_id).service]

    def service_names(self) -> list[str]:
        return list(self.services)

    def deployments_between(self, lo: int, hi: int) -> dict[str, tuple[DeployStep, ...]]:
        out = {}
        for b in self.all_batches():
            steps = b.changes_in(lo, hi)
            if steps:
                out[b.id] = steps
        return out


# ---------------------------------------------------------------------------
# Injected ground truth (verification only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GoodWindow:
    """A window in which a fault is actually causing damage."""
    lo: int
    hi: int


@dataclass
class FaultSource:
    """A pre-injected fault, used to check what the inference concluded.

    ``kind`` is one of ``shared_dependency``, ``release_regression``,
    ``config_regression``, ``sampling_scope``. ``active_windows`` are the
    minutes during which the fault causes visible damage; ``recovery_minute``
    is the end of the last such window. ``gated_on_dependency`` marks a release
    regression that only causes damage while the shared dependency is degraded:
    that is the case that hides behind shared flakiness.
    """

    id: str
    kind: str
    description: str
    affected_batches: tuple[str, ...] = ()
    affected_services: tuple[str, ...] = ()
    active_windows: tuple[GoodWindow, ...] = ()
    gated_on_dependency: bool = False
    config_path: str | None = None
    from_version: str | None = None
    to_version: str | None = None
    severity: float = 1.0
    meets: str = ""

    @property
    def is_batch_fault(self) -> bool:
        return self.kind in ("release_regression", "config_regression")

    @property
    def recovery_minute(self) -> int | None:
        return max((w.hi for w in self.active_windows), default=None)

    def active_at(self, minute: int) -> bool:
        return any(w.lo <= minute < w.hi for w in self.active_windows)


@dataclass(frozen=True)
class SamplingChange:
    minute: int
    batch: str
    old_scope: str
    new_scope: str
    count_before: int = 100
    count_after: int = 100
    note: str = ""


@dataclass
class GroundTruth:
    faults: tuple[FaultSource, ...]
    dep_windows: tuple[GoodWindow, ...] = ()
    sampling_change: SamplingChange | None = None
    note: str = ""

    def faults_of_kind(self, kind: str) -> tuple[FaultSource, ...]:
        return tuple(f for f in self.faults if f.kind == kind)

    def batch_faults(self) -> tuple[FaultSource, ...]:
        return tuple(f for f in self.faults if f.is_batch_fault)

    def fault_batches(self) -> set[str]:
        return {b for f in self.batch_faults() for b in f.affected_batches}

    def fault_kind(self, batch: str) -> str | None:
        for f in self.batch_faults():
            if batch in f.affected_batches:
                return f.kind
        return None

    def recovery_minute(self, batch: str) -> int | None:
        ends = [f.recovery_minute for f in self.batch_faults()
                if batch in f.affected_batches and f.recovery_minute is not None]
        return max(ends) if ends else None

    def has_shared_dependency_fault(self) -> bool:
        return bool(self.faults_of_kind("shared_dependency"))

    def has_sampling_fault(self) -> bool:
        return self.sampling_change is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "faults": [
                {"id": f.id, "kind": f.kind, "affected_batches": list(f.affected_batches),
                 "active_windows": [[w.lo, w.hi] for w in f.active_windows],
                 "gated_on_dependency": f.gated_on_dependency, "meets": f.meets}
                for f in self.faults
            ],
            "dep_windows": [[w.lo, w.hi] for w in self.dep_windows],
            "sampling_change": None if not self.sampling_change else {
                "minute": self.sampling_change.minute,
                "batch": self.sampling_change.batch,
                "old_scope": self.sampling_change.old_scope,
                "new_scope": self.sampling_change.new_scope,
            },
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricSample:
    minute: int
    value: float
    labels: Mapping[str, str] = field(default_factory=dict)

    @property
    def metric(self) -> str:
        return self.labels.get("metric", "?")

    @property
    def batch(self) -> str:
        return self.labels.get("batch", "?")

    @property
    def service(self) -> str:
        return self.labels.get("service", "?")


@dataclass(frozen=True)
class ProbeObservation:
    """One real HTTP probe of one instance (or of the shared dependency)."""

    minute: int
    instance: str
    batch: str
    service: str
    ok: bool
    latency_ms: float
    status: int | None
    version: str | None = None
    error: str | None = None
    body: str | None = None


@dataclass(frozen=True)
class Alert:
    """An externally delivered alert, carrying both raise and receipt times."""

    raised_minute: int
    received_minute: int
    source: str
    batch: str | None = None
    service: str | None = None
    metric: str | None = None
    value: float | None = None
    text: str = ""

    @property
    def delay(self) -> int:
        return self.received_minute - self.raised_minute


@dataclass
class Telemetry:
    metric_samples: list[MetricSample] = field(default_factory=list)
    probes: list[ProbeObservation] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)

    # ---- queries ---------------------------------------------------------
    def series(self, metric: str, batch: str) -> list[MetricSample]:
        rows = [s for s in self.metric_samples
                if s.labels.get("metric") == metric and s.labels.get("batch") == batch]
        return sorted(rows, key=lambda s: s.minute)

    def metric_names(self) -> list[str]:
        return sorted({s.metric for s in self.metric_samples})

    def visible_probes(self, at_min: int) -> list[ProbeObservation]:
        return [p for p in self.probes if p.minute <= at_min]

    def visible_alerts(self, at_min: int) -> list[Alert]:
        return [a for a in self.alerts if a.received_minute <= at_min]

    def truncate(self, at_min: int) -> "Telemetry":
        """Only what is observable at ``at_min``."""
        return Telemetry(
            metric_samples=[s for s in self.metric_samples if s.minute < at_min],
            probes=[p for p in self.probes if p.minute <= at_min],
            alerts=[a for a in self.alerts if a.received_minute <= at_min],
        )

    def extend(self, other: "Telemetry") -> None:
        self.metric_samples.extend(other.metric_samples)
        self.probes.extend(other.probes)
        self.alerts.extend(other.alerts)


# ---------------------------------------------------------------------------
# Scenario bundle
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    id: str
    title: str
    description: str
    release: Release
    truth: GroundTruth
    telemetry: Telemetry
    at_mins: tuple[int, ...]
    horizon: int
    alert_lag: int = 0
    seed: int = 0
    spec: Any = None          # ClusterSpec for the live HTTP demo
    expectations: Mapping[str, Any] = field(default_factory=dict)
