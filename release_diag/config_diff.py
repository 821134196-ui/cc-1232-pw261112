"""Config flattening, diffing and footprint classification.

Two comparisons are made:

* **state diff** - batch's config vs the *baseline* config (its history[0], i.e.
  the pre-release fleet config). Answers "is this batch running a config that
  differs from the rest of the fleet, and at which deploy step did it start
  differing?"  This is the evidence used to tie a config regression to a batch
  (a step's version is the version of the step that *introduced* the delta).
* **step diff** - consecutive deploy steps of a batch. Answers "did a config
  change ride along with the version bump?"

Classification records the *expected metric footprint* of a changed knob. This
is what stops a sampling-scope edit from being read as an error signal: the
footprint of a scope change is ``sample_count`` (a coverage metric), never
``error_rate``. The classifier never asserts causality; the attribution layer
checks alignment between footprint and where the metric actually moved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .model import Batch, DeployStep, Release

UNSET = "<unset>"

# path fragment -> (kind, expected metrics, note)
_RULES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("scope", "sampling_scope", ("sample_count",), "sampling scope changed"),
    ("sampler", "sampling_scope", ("sample_count",), "sampling scope changed"),
    ("sampl", "sampling_scope", ("sample_count",), "sampling scope changed"),
    ("scrape", "sampling_scope", ("sample_count",), "collection scope changed"),
    ("timeout", "timeout", ("error_rate", "p99_latency_ms"), "dependency timeout changed"),
    ("retry", "retry", ("error_rate",), "retry policy changed"),
    ("rate_limit", "rate_limit", (), "rate limit changed"),
    ("rps", "rate_limit", (), "rate limit changed"),
    ("endpoint", "endpoint", ("error_rate",), "upstream endpoint changed"),
    ("host", "endpoint", ("error_rate",), "upstream endpoint changed"),
    ("dsn", "endpoint", ("error_rate",), "upstream endpoint changed"),
    ("pool", "capacity", ("p99_latency_ms",), "connection pool changed"),
    ("max_conn", "capacity", ("p99_latency_ms",), "connection pool changed"),
)


def classify_path(path: str) -> tuple[str, tuple[str, ...], str]:
    low = path.lower()
    for fragment, kind, metrics, note in _RULES:
        if fragment in low:
            return kind, metrics, note
    return "other", (), "config value changed"


def flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(flatten(value, name))
        elif isinstance(value, (list, tuple)):
            out[name] = "|".join(str(v) for v in value)
        else:
            out[name] = value
    return out


def state_diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    a, b = flatten(before), flatten(after)
    rows = []
    for path in sorted(set(a) | set(b)):
        va, vb = a.get(path, UNSET), b.get(path, UNSET)
        if va != vb:
            rows.append((path, va, vb))
    return rows


@dataclass(frozen=True)
class ConfigDelta:
    batch: str
    service: str
    path: str
    baseline: Any
    current: Any
    kind: str
    expected_metrics: tuple[str, ...]
    note: str
    introduced_at_min: int
    introduced_version: str

    @property
    def is_sampling(self) -> bool:
        return self.kind == "sampling_scope"

    @property
    def is_failure_relevant(self) -> bool:
        """Changes to a knob that can cause failures (not coverage knobs)."""
        return self.kind not in ("sampling_scope", "others", "other")

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch, "service": self.service, "path": self.path,
            "baseline": _jsonable(self.baseline), "current": _jsonable(self.current),
            "kind": self.kind, "note": self.note,
            "introduced_at_min": self.introduced_at_min,
            "introduced_version": self.introduced_version,
        }


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


@dataclass
class ConfigFootprint:
    """Config evidence, keyed by batch. Only states that differ from baseline."""

    deltas: list[ConfigDelta] = field(default_factory=list)
    step_changes: list[ConfigDelta] = field(default_factory=list)

    def for_batch(self, batch: str) -> list[ConfigDelta]:
        return [d for d in self.deltas if d.batch == batch]

    def sampling_deltas(self) -> list[ConfigDelta]:
        return [d for d in self.deltas if d.is_sampling]

    def batches_with_failure_relevant_deltas(self) -> set[str]:
        return {d.batch for d in self.deltas if d.is_failure_relevant}

    def batches_with_any_delta(self) -> set[str]:
        return {d.batch for d in self.deltas}

    def earliest_sampling_minute(self) -> int | None:
        mins = [d.introduced_at_min for d in self.deltas if d.is_sampling]
        return min(mins) if mins else None

    def first_delta_minute(self) -> int | None:
        mins = [d.introduced_at_min for d in self.deltas]
        return min(mins) if mins else None

    def as_dict(self) -> dict[str, Any]:
        return {"state_deltas": [d.as_dict() for d in self.deltas],
                "step_changes": [d.as_dict() for d in self.step_changes]}


def _first_step_introducing(batch: Batch) -> DeployStep | None:
    """The earliest step after baseline whose config differs from baseline."""
    base_cfg = flatten(batch.baseline().config)
    for step in batch.history[1:]:
        if flatten(step.config) != base_cfg:
            return step
    return None


def build_footprint(release: Release) -> ConfigFootprint:
    fp = ConfigFootprint()
    for batch in release.all_batches():
        step = _first_step_introducing(batch)
        if step is None:
            continue
        for path, va, vb in state_diff(batch.baseline().config, step.config):
            kind, metrics, note = classify_path(path)
            fp.deltas.append(ConfigDelta(
                batch=batch.id, service=batch.service, path=path, baseline=va,
                current=vb, kind=kind, expected_metrics=metrics, note=note,
                introduced_at_min=step.at_min, introduced_version=step.version))
        prev = batch.baseline()
        for later in batch.history[1:]:
            for path, va, vb in state_diff(prev.config, later.config):
                kind, metrics, note = classify_path(path)
                fp.step_changes.append(ConfigDelta(
                    batch=batch.id, service=batch.service, path=path,
                    baseline=va, current=vb, kind=kind, expected_metrics=metrics,
                    note=note, introduced_at_min=later.at_min,
                    introduced_version=later.version))
            prev = later
    return fp
