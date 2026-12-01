"""Live demonstration: real HTTP probes of a local fake cluster.

Builds a cluster from a ``ClusterSpec`` whose faults are declared independently
of the diagnosis, moves a simulated cluster clock forward, probes every
instance over real HTTP at each step, records the observations, and then runs
the same attribution engine on the recorded probes and passive metrics.

This proves the pipeline end-to-end: bytes on a socket, labels read from the
response, version identified per batch, and the same decision logic.  The spec
is the "预先注入的故障来源"; after the run the live observations are audited
against it.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .attribution import Attributor, Diagnosis, Thresholds
from .fake_cluster import ClusterServer, ClusterSpec
from .model import (
    Alert, Batch, DeployStep, FaultSource, GoodWindow, GroundTruth,
    MetricSample, ProbeObservation, Release, SamplingChange, Scenario, Service,
    Telemetry,
)
from .probe import ProbeClient
from .replay import Replay


LIVE_CFG = {
    "dep.timeout_ms": 3000,
    "telemetry.sampling_scope": "all-calls",
}


def live_spec() -> tuple[ClusterSpec, Release, GroundTruth]:
    """Two services, four batches, one dependency, staged faults.

    The faults overlap in time only with the dependency, never with each other,
    so a live run demonstrates three distinct conclusions in sequence:

      * minutes 18-30: dependency window, all batches equally bad -> hold;
      * minutes 48-58: checkout A2 (v1.2 at 40) release bug, gated on the
        degraded dependency -> rollback A2;
      * minutes 66-74: orders B2 (v1.2 at 62, dependency timeout 150 ms)
        config regression -> rollback the config knob;
      * orders B2 also widened its telemetry sampling scope at 38.
    """
    base = dict(LIVE_CFG)
    spec = ClusterSpec(
        services={
            "checkout": {
                "batches": {
                    "A1": [{"at_min": 0, "version": "v1.0", "config": dict(base)},
                           {"at_min": 15, "version": "v1.1", "config": dict(base)}],
                    "A2": [{"at_min": 0, "version": "v1.0", "config": dict(base)},
                           {"at_min": 40, "version": "v1.2", "config": dict(base)}],
                },
                "instances": {"A1": ["a1-1", "a1-2"], "A2": ["a2-1", "a2-2"]},
            },
            "orders": {
                "batches": {
                    "B1": [{"at_min": 0, "version": "v1.0", "config": dict(base)},
                           {"at_min": 22, "version": "v1.1", "config": dict(base)}],
                    "B2": [{"at_min": 0, "version": "v1.0",
                            "config": dict(base, **{"telemetry.sampling_scope": "sampled-subset"})},
                           {"at_min": 36, "version": "v1.1",
                            "config": dict(base, **{"telemetry.sampling_scope": "sampled-subset"})},
                           {"at_min": 62, "version": "v1.2",
                            "config": dict(base, **{"dep.timeout_ms": 150})}],
                },
                "instances": {"B1": ["b1-1", "b1-2"], "B2": ["b2-1", "b2-2"]},
            },
        },
        dep_windows=[{"lo": 18, "hi": 30}, {"lo": 48, "hi": 60}, {"lo": 66, "hi": 76}],
        release_bugs=[{"batch": "A2", "windows": [{"lo": 48, "hi": 60}],
                       "recovery_minute": 60}],
        bad_timeouts=[{"batch": "B2", "timeout_ms": 150, "versions": ["v1.2"],
                       "recovery_minute": 78}],
        sampling_scope_change={"at_min": 38, "scope_before": "sampled-subset",
                               "scope_after": "all-calls",
                               "count_before": 40, "count_after": 140},
        seed=7,
    )
    release = Release(services={
        "checkout": Service("checkout", (
            _batch("checkout", "A1", ["a1-1", "a1-2"], spec.services["checkout"]["batches"]["A1"]),
            _batch("checkout", "A2", ["a2-1", "a2-2"], spec.services["checkout"]["batches"]["A2"]),
        )),
        "orders": Service("orders", (
            _batch("orders", "B1", ["b1-1", "b1-2"], spec.services["orders"]["batches"]["B1"]),
            _batch("orders", "B2", ["b2-1", "b2-2"], spec.services["orders"]["batches"]["B2"]),
        )),
    })
    truth = GroundTruth(
        faults=(
            FaultSource(
                id="dep-flap-live", kind="shared_dependency",
                description="shared upstream flaps in three windows",
                affected_batches=("A1", "A2", "B1", "B2"),
                affected_services=("checkout", "orders"),
                active_windows=(GoodWindow(18, 30), GoodWindow(48, 60), GoodWindow(66, 76)),
                meets="shared dependency, not a batch"),
            FaultSource(
                id="rel-a2-live", kind="release_regression",
                description="A2 v1.2 retry loop collapses under dependency errors",
                affected_batches=("A2",), affected_services=("checkout",),
                active_windows=(GoodWindow(48, 60),),
                gated_on_dependency=True,
                from_version="v1.1", to_version="v1.2",
                meets="A2 v1.2 release regression"),
            FaultSource(
                id="cfg-b2-live", kind="config_regression",
                description="B2 v1.2 dependency timeout 150 ms",
                affected_batches=("B2",), affected_services=("orders",),
                active_windows=(GoodWindow(66, 76),),
                config_path="dep.timeout_ms",
                from_version="v1.1", to_version="v1.2",
                meets="B2 v1.2 config regression"),
        ),
        dep_windows=(GoodWindow(18, 30), GoodWindow(48, 60), GoodWindow(66, 76)),
        sampling_change=SamplingChange(
            minute=38, batch="B2", old_scope="sampled-subset", new_scope="all-calls",
            count_before=40, count_after=140,
            note="B2 sampling scope widened mid-run"),
        note="live HTTP run with a release bug and a config regression in sequence")
    return spec, release, truth


def _batch(service: str, batch_id: str, instances: list[str],
           steps: list[dict[str, Any]]) -> Batch:
    return Batch(service=service, id=batch_id, instance_ids=tuple(instances),
                 history=tuple(DeployStep(at_min=s["at_min"], version=s["version"],
                                          config=dict(s["config"])) for s in steps))


@dataclass
class LiveRun:
    minutes: tuple[int, ...]
    probes: list[ProbeObservation] = field(default_factory=list)
    metrics: list[MetricSample] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    per_minute: dict[int, dict[str, Any]] = field(default_factory=dict)

    def telemetry(self) -> Telemetry:
        return Telemetry(metric_samples=list(self.metrics),
                         probes=list(self.probes), alerts=list(self.alerts))

    def probe_stats(self) -> list[dict[str, Any]]:
        out = []
        for p in self.probes:
            out.append({"minute": p.minute, "instance": p.instance, "batch": p.batch,
                        "service": p.service, "version": p.version, "ok": p.ok,
                        "status": p.status, "latency_ms": p.latency_ms, "error": p.error})
        return out


def run_live(minutes: tuple[int, ...] | None = None,
             probes_per_instance: int = 8, base_port: int = 0,
             max_workers: int = 32,
             probes_every: int = 2,
             full_window: tuple[int, int] = (0, 84),
             sleep_scale: float = 0.0) -> tuple[LiveRun, Any, Release, GroundTruth]:
    """Probe every instance ``probes_per_instance`` times per probe minute.

    Real HTTP requests, real JSON responses, real sockets; only the emulated
    latency's wall-clock sleep is scaled down (``sleep_scale``).  The reported
    latency values are unchanged.
    """
    spec, release, truth = live_spec()
    spec.sleep_scale = sleep_scale
    if minutes is None:
        lo, hi = full_window
        minutes = tuple(range(lo, hi + 1, probes_every))
    instances = {iid: (batch_id, svc_name)
                 for svc_name, svc in spec.services.items()
                 for batch_id, ids in svc["instances"].items()
                 for iid in ids}
    clock = {"minute": 0}
    server = ClusterServer(spec, port=base_port, minute_fn=lambda: clock["minute"]).start()
    client = ProbeClient(server.base_url, timeout_s=3.0, clock=lambda: clock["minute"])
    run = LiveRun(minutes=minutes)
    try:
        for minute in minutes:
            clock["minute"] = minute
            per = {"minute": minute, "probes": [], "dep": None}
            jobs = [(iid, batch_id, svc_name)
                    for iid, (batch_id, svc_name) in instances.items()
                    for _ in range(probes_per_instance)]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                probes = list(pool.map(
                    lambda j: client.probe_instance(j[0], j[1], j[2], minute), jobs))
                dep_probes = list(pool.map(
                    lambda _: client.probe_dependency(minute),
                    range(max(2, probes_per_instance))))
            for obs in probes:
                run.probes.append(obs)
                per["probes"].append({"instance": obs.instance, "batch": obs.batch,
                                      "version": obs.version, "ok": obs.ok,
                                      "status": obs.status, "latency_ms": obs.latency_ms})
            run.probes.extend(dep_probes)
            per["dep"] = {"ok": sum(1 for p in dep_probes if p.ok) / len(dep_probes),
                          "latency_ms": round(sum(p.latency_ms for p in dep_probes) / len(dep_probes), 1)}
            run.per_minute[minute] = per
            run.metrics.extend(_live_metrics(release, run.probes, minute))
    finally:
        server.stop()
    return run, spec, release, truth


def _reported_latency(obs: ProbeObservation) -> float:
    """Latency as reported by the server, not the client's wall clock.

    Under a probe burst the client's wall-clock latency includes connect
    queueing and inflates every probe equally; the server's own reported
    latency is the quantity that reflects the instance's behavior.
    """
    if obs.body:
        try:
            return float(json.loads(obs.body).get("latency_ms", obs.latency_ms))
        except Exception:
            pass
    return obs.latency_ms


def _live_metrics(release: Release, probes: list[ProbeObservation],
                  minute: int) -> list[MetricSample]:
    """Turn this minute's real probes into error_rate / latency metric samples."""
    out: list[MetricSample] = []
    for b in release.all_batches():
        rows = [p for p in probes if p.batch == b.id and p.minute == minute]
        if not rows:
            continue
        err = sum(1 for p in rows if not p.ok) / len(rows)
        lat = sorted(_reported_latency(p) for p in rows)[int(0.9 * (len(rows) - 1))]
        sc = b.step_at(minute)
        out.append(MetricSample(minute=minute, value=round(err, 3),
                                labels={"metric": "error_rate", "batch": b.id,
                                        "service": b.service, "version": sc.version}))
        out.append(MetricSample(minute=minute, value=round(lat, 1),
                                labels={"metric": "p99_latency_ms", "batch": b.id,
                                        "service": b.service, "version": sc.version}))
    dep_rows = [p for p in probes if p.batch == "shared-dependency" and p.minute == minute]
    if dep_rows:
        err = sum(1 for p in dep_rows if not p.ok) / len(dep_rows)
        lat = sorted(_reported_latency(p) for p in dep_rows)[len(dep_rows) // 2]
        out.append(MetricSample(minute=minute, value=round(err, 3),
                                labels={"metric": "dep_error_rate",
                                        "batch": "shared-dependency",
                                        "service": "dependency", "version": "-"}))
        out.append(MetricSample(minute=minute, value=round(lat, 1),
                                labels={"metric": "dep_latency_ms",
                                        "batch": "shared-dependency",
                                        "service": "dependency", "version": "-"}))
    return out


def version_by_batch(run: LiveRun) -> dict[str, dict[str, Any]]:
    """Identified version per batch and minute, from probe responses only."""
    out: dict[str, dict[str, Any]] = {}
    for p in run.probes:
        if p.batch == "shared-dependency":
            continue
        row = out.setdefault(p.batch, {"service": p.service, "timeline": {},
                                       "instances": set(), "observed": {}})
        row["instances"].add(p.instance)
        if p.version:
            row["timeline"].setdefault(p.version, [None, None])
            span = row["timeline"][p.version]
            span[0] = p.minute if span[0] is None else min(span[0], p.minute)
            span[1] = p.minute if span[1] is None else max(span[1], p.minute)
            row["observed"][p.minute] = p.version
    return {
        k: {
            "service": v["service"],
            "instances": sorted(v["instances"]),
            "at_first_probe": min(sorted(v["observed"]), key=lambda m: m),
            "latest_version": v["observed"][max(v["observed"])],
            "version_timeline": {ver: {"from": span[0], "to": span[1]}
                                 for ver, span in v["timeline"].items()},
        }
        for k, v in out.items()
    }


def live_thresholds() -> Thresholds:
    """Thresholds calibrated to the local cluster's latency scale.

    The synthetic scenarios emulate a 620 ms degraded dependency; the local
    cluster emulates 140 ms.  Thresholds are absolute units, so the live demo
    must calibrate them to the environment, exactly as a real deployment would.
    """
    return Thresholds(dep_error_rate=0.12, dep_latency_ms=90.0,
                      latency_excess_ms=60.0, batch_excess=0.10)


def analyze_live(run: LiveRun, release: Release, threshold: float = 0.10,
                 window: int = 8) -> list[dict[str, Any]]:
    """Diagnose at a checkpoint grid, then build a decision ledger.

    A live run has no alert feed, so every diagnosis here is evidence-only; the
    ledger reuses the audit's outcome vocabulary with alert counts left at 0.
    """
    tel = run.telemetry()
    attributor = Attributor(release, live_thresholds())
    checkpoints = [m for m in run.minutes if m >= 10]
    out = []
    for minute in checkpoints:
        diag = attributor.diagnose(tel.truncate(minute), minute, window=window)
        out.append({"at_min": minute, **diag.as_dict()})
    return out


def diagnose_live(run: LiveRun, release: Release, thresholds: Thresholds | None = None,
                  window: int = 10) -> list[tuple[int, Diagnosis]]:
    attributor = Attributor(release, thresholds or live_thresholds())
    tel = run.telemetry()
    out = []
    for minute in run.minutes:
        diag = attributor.diagnose(tel.truncate(minute + 1), minute + 1, window=window)
        out.append((minute, diag))
    return out


def live_report() -> dict[str, Any]:
    run, spec, release, truth = run_live()
    diags = diagnose_live(run, release)
    stats = run.probe_stats()
    by_batch = version_by_batch(run)
    return {
        "minutes": list(run.minutes),
        "probe_count": len(stats),
        "probes_ok": sum(1 for s in stats if s["ok"]),
        "versions": by_batch,
        "diagnoses": [d.as_dict() for _, d in diags],
        "spec": spec.as_dict(),
        "truth": truth.as_dict(),
        "per_minute": run.per_minute,
    }


if __name__ == "__main__":
    print(json.dumps(live_report(), indent=2))
