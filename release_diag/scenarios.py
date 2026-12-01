"""Scenario generation from injected ground truth.

The telemetry simulator is written *from the ground truth*, independently of
the diagnosis engine: each minute's observed metrics are generated from the
faults that were injected, the shared dependency's degradation windows, and the
sampling-scope changes. The diagnosis engine later receives only the release
model and the telemetry; the truth is withheld and used to audit the result.

Two things are deliberate:

* **probes bypass the sampler.** A probe hits the application directly, so it
  reports the true per-batch failure rate even when the collector's sampling
  scope has changed. That is what lets the engine tell a coverage artifact
  from a real regression.
* **alerts are generated and delivered with a lag.** An alert raised about
  minute ``m`` is only observable from ``m + lag``. At a diagnosis minute
  before delivery the alert is *pending* -- the late-alert replay.
"""

from __future__ import annotations

import random
from typing import Any

from .model import (
    Alert, Batch, DeployStep, FaultSource, GoodWindow, GroundTruth,
    MetricSample, ProbeObservation, Release, SamplingChange, Scenario,
    Service, Telemetry,
)


# ---------------------------------------------------------------------------
# Timelines
# ---------------------------------------------------------------------------

def _b(batch_id: str, service: str, instances: tuple[str, ...],
       steps: list[tuple[int, str, dict]]) -> Batch:
    return Batch(service=service, id=batch_id, instance_ids=instances,
                 history=tuple(DeployStep(at_min=m, version=v, config=dict(c))
                               for m, v, c in steps))


CFG_BASE = {
    "dep.timeout_ms": 3000,
    "dep.retries": 2,
    "telemetry.sampling_scope": "all-calls",
    "telemetry.sampling_rate": 1.0,
    "pool.max_conn": 32,
}


def two_services(*, a1_steps, a2_steps, b1_steps, b2_steps) -> Release:
    checkout = Service("checkout", (
        _b("A1", "checkout", ("a1-1", "a1-2"), a1_steps),
        _b("A2", "checkout", ("a2-1", "a2-2"), a2_steps),
    ))
    orders = Service("orders", (
        _b("B1", "orders", ("b1-1", "b1-2"), b1_steps),
        _b("B2", "orders", ("b2-1", "b2-2"), b2_steps),
    ))
    return Release(services={"checkout": checkout, "orders": orders})


def steps(*entries: tuple[int, str, dict | None]):
    """Build a deploy history starting from the base config at minute 0.

    A step's config dict is merged *over* the previous step's config (deploy
    configs are usually partial overrides), so a baseline dict at minute 0
    overrides individual keys only.
    """
    out = []
    prev = CFG_BASE
    for at, version, cfg in entries:
        prev = dict(prev)
        if cfg:
            prev.update(cfg)
        out.append((at, version, prev))
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def _fault_at(faults: tuple[FaultSource, ...], batch: str, minute: int,
              dep_degraded: bool) -> FaultSource | None:
    """The batch-level fault (if any) that is causing damage right now.

    A ``shared_dependency`` fault is *not* a batch fault: its damage reaches
    every batch through ``dep_windows`` and is modeled there. Applying a
    per-batch term on top would double-count it and erase the differential
    which the engine uses to tell a bad batch from a bad dependency.
    """
    for f in faults:
        if f.kind == "shared_dependency":
            continue
        if batch in f.affected_batches and f.active_at(minute):
            if f.gated_on_dependency and not dep_degraded:
                continue
            return f
    return None


def _dep_degraded(truth: GroundTruth, minute: int) -> bool:
    return any(w.lo <= minute < w.hi for w in truth.dep_windows)


def simulate_telemetry(release: Release, truth: GroundTruth, horizon: int,
                       *, seed: int = 11, sample_every: int = 1,
                       probe_every: int = 1) -> Telemetry:
    rng = random.Random(seed)
    tel = Telemetry()
    change = truth.sampling_change

    def observed_error(batch: str, minute: int, *, bypass_sampler: bool) -> float:
        dep = _dep_degraded(truth, minute)
        err = 0.02
        if dep:
            err += 0.20
        f = _fault_at(truth.faults, batch, minute, dep)
        if f is not None:
            extra = 0.45 if f.kind == "release_regression" else 0.60
            err += extra * f.severity
        if (not bypass_sampler and change is not None
                and batch == change.batch and minute >= change.minute):
            err += 0.30          # widened scope now includes the failing path
        err += rng.uniform(-0.008, 0.012)
        return max(0.0, min(0.99, err))

    def latency(batch: str, minute: int) -> float:
        dep = _dep_degraded(truth, minute)
        base = 55.0
        if dep:
            base += 520.0
        f = _fault_at(truth.faults, batch, minute, dep)
        if f is not None:
            base += 260.0
        return round(base + rng.uniform(-25, 40), 1)

    def scope_count(batch: str, minute: int) -> int:
        if change is not None and batch == change.batch and minute >= change.minute:
            return int(change.count_after)
        return int(change.count_before) if change is not None else 100

    batches = release.all_batches()
    for m in range(horizon):
        for batch in batches:
            sc = batch.step_at(m)
            tel.metric_samples.append(MetricSample(
                minute=m, value=round(observed_error(batch.id, m, bypass_sampler=False), 3),
                labels={"metric": "error_rate", "batch": batch.id, "service": batch.service,
                        "version": sc.version}))
            tel.metric_samples.append(MetricSample(
                minute=m, value=latency(batch.id, m),
                labels={"metric": "p99_latency_ms", "batch": batch.id,
                        "service": batch.service, "version": sc.version}))
            tel.metric_samples.append(MetricSample(
                minute=m, value=scope_count(batch.id, m),
                labels={"metric": "sample_count", "batch": batch.id,
                        "service": batch.service, "version": sc.version}))
        dep = _dep_degraded(truth, m)
        dep_err = (0.30 if dep else 0.02) + rng.uniform(-0.01, 0.01)
        dep_lat = (620.0 if dep else 58.0) + rng.uniform(-20, 30)
        tel.metric_samples.append(MetricSample(
            minute=m, value=round(max(0.0, dep_err), 3),
            labels={"metric": "dep_error_rate", "batch": "shared-dependency",
                    "service": "dependency", "version": "-"}))
        tel.metric_samples.append(MetricSample(
            minute=m, value=round(dep_lat, 1),
            labels={"metric": "dep_latency_ms", "batch": "shared-dependency",
                    "service": "dependency", "version": "-"}))

    # ---- probes (bypass the sampler, so report true failure rates) --------
    for m in range(0, horizon, probe_every):
        for batch in batches:
            inst = batch.instance_ids[0]
            ok = rng.random() >= observed_error(batch.id, m, bypass_sampler=True)
            tel.probes.append(ProbeObservation(
                minute=m, instance=inst, batch=batch.id, service=batch.service,
                ok=ok, latency_ms=latency(batch.id, m),
                status=200 if ok else rng.choice([500, 502, 504]),
                version=batch.step_at(m).version,
                error=None if ok else "probe failed"))
        dep = _dep_degraded(truth, m)
        ok = rng.random() >= (0.30 if dep else 0.02)
        tel.probes.append(ProbeObservation(
            minute=m, instance="shared-dependency", batch="shared-dependency",
            service="dependency", ok=ok, latency_ms=(620.0 if dep else 58.0),
            status=200 if ok else 503, version=None,
            error=None if ok else "dependency degraded"))
    return tel


# ---------------------------------------------------------------------------
# Scenario assembly
# ---------------------------------------------------------------------------

def make_scenario(mid: str, title: str, description: str, release: Release,
                  truth: GroundTruth, horizon: int, at_mins: tuple[int, ...],
                  alerts: list[dict[str, Any]], seed: int,
                  expectations: dict[str, Any]) -> Scenario:
    tel = simulate_telemetry(release, truth, horizon, seed=seed)
    for spec in alerts:
        tel.alerts.append(Alert(
            raised_minute=spec["raised"], received_minute=spec["received"],
            source=spec.get("source", "alertmanager"),
            batch=spec.get("batch"), service=spec.get("service"),
            metric=spec.get("metric"), value=spec.get("value"),
            text=spec.get("text", "")))
    return Scenario(id=mid, title=title, description=description, release=release,
                    truth=truth, telemetry=tel, at_mins=at_mins, horizon=horizon,
                    seed=seed, expectations=expectations)


def scenarios() -> list[Scenario]:
    out: list[Scenario] = []

    # ------------------------------------------------------------------ S1
    # Shared dependency fails intermittently; all four batches wobble equally.
    # No batch is at fault. Diagnosis must not blame a batch, and a retry/rollback
    # of a service cannot fix the shared dependency.
    rel1 = two_services(
        a1_steps=steps((0, "v1", None), (15, "v1.1", None)),
        a2_steps=steps((0, "v1", None), (30, "v1.1", None)),
        b1_steps=steps((0, "v1", None), (22, "v1.1", None)),
        b2_steps=steps((0, "v1", None), (36, "v1.1", None)),
    )
    truth1 = GroundTruth(
        faults=(FaultSource(
            id="dep-flap-1", kind="shared_dependency",
            description="upstream cache-cluster flap; shared by checkout and orders",
            affected_batches=("A1", "A2", "B1", "B2"),
            affected_services=("checkout", "orders"),
            active_windows=(GoodWindow(18, 30), GoodWindow(48, 60)),
            meets="no batch is blamed; dependency is the source"),
        ),
        dep_windows=(GoodWindow(18, 30), GoodWindow(48, 60)),
        note="uniform degradation across all batches, two windows")
    out.append(make_scenario(
        "S1-shared-dependency", "Shared dependency flaps under both services",
        "All batches degrade together during dependency windows; nothing was "
        "deployed wrongly. Naive 'metrics worse -> rollback latest' is wrong.",
        rel1, truth1, horizon=82, at_mins=(12, 26, 40, 54, 68, 80),
        alerts=[{"raised": 20, "received": 32, "source": "dep-monitor",
                 "batch": "shared-dependency", "service": "dependency",
                 "metric": "dep_latency_ms", "text": "shared dependency latency high"},
                {"raised": 50, "received": 66, "source": "dep-monitor",
                 "batch": "shared-dependency", "metric": "dep_latency_ms",
                 "text": "shared dependency degraded (late)"}],
        seed=11,
        expectations={
            "at_26": {"conclusion": "shared_dependency", "action": "hold"},
            "at_54": {"conclusion": "shared_dependency", "action": "hold"},
            "no_batch_rollback": True,
        }))

    # ------------------------------------------------------------------ S2
    # A2 shipped v1.2 at minute 40 with a release regression that only misbehaves
    # while the shared dependency is degraded. A1 (v1.1, deployed earlier) and
    # both orders batches look bad too. Only A2 should be rolled back.
    rel2 = two_services(
        a1_steps=steps((0, "v1", None), (15, "v1.1", None)),
        a2_steps=steps((0, "v1", None), (40, "v1.2", None)),
        b1_steps=steps((0, "v1", None), (22, "v1.1", None)),
        b2_steps=steps((0, "v1", None), (36, "v1.1", None)),
    )
    truth2 = GroundTruth(
        faults=(
            FaultSource(
                id="dep-flap-2", kind="shared_dependency",
                description="upstream cache-cluster flap",
                affected_batches=("A1", "A2", "B1", "B2"),
                affected_services=("checkout", "orders"),
                active_windows=(GoodWindow(20, 32), GoodWindow(44, 56)),
                meets="dependency contributes, but not the whole story"),
            FaultSource(
                id="rel-a2-v1.2", kind="release_regression",
                description="A2 v1.2 retry loop collapses under dependency errors",
                affected_batches=("A2",), affected_services=("checkout",),
                active_windows=(GoodWindow(44, 56),), gated_on_dependency=True,
                from_version="v1.1", to_version="v1.2",
                meets="A2 v1.2 is the release regression; A1 is innocent"),
        ),
        dep_windows=(GoodWindow(20, 32), GoodWindow(44, 56)),
        note="release regression gated on shared dependency")
    out.append(make_scenario(
        "S2-release-regression", "One batch's code regresses behind shared flakiness",
        "A2 v1.2 collapses only while the dependency is degraded; all batches "
        "degrade somewhat. Correct attribution is A2, not A1 or orders.",
        rel2, truth2, horizon=82, at_mins=(18, 28, 42, 50, 60, 74),
        alerts=[{"raised": 46, "received": 58, "source": "slo-monitor",
                 "batch": "A2", "service": "checkout", "metric": "error_rate",
                 "text": "checkout A2 error budget burn"}],
        seed=21,
        expectations={
            "at_28": {"conclusion": "shared_dependency", "action": "hold"},
            "at_50": {"conclusion": "release_regression", "batch": "A2",
                      "action": "rollback", "version": "v1.2"},
            "batch_blamed": "A2",
        }))

    # ------------------------------------------------------------------ S3
    # B2 shipped a config change at 42: dependency timeout 3000 -> 250 ms, below
    # the dependency's degraded latency. Same symptom as S2, different cause and
    # different remedy (config rollback, not code rollback).
    rel3 = two_services(
        a1_steps=steps((0, "v1", None), (16, "v1.1", None)),
        a2_steps=steps((0, "v1", None), (34, "v1.1", None)),
        b1_steps=steps((0, "v1", None), (24, "v1.1", None)),
        b2_steps=steps(
            (0, "v1", None),
            (42, "v1.2", {"dep.timeout_ms": 250}),
        ),
    )
    truth3 = GroundTruth(
        faults=(
            FaultSource(
                id="dep-flap-3", kind="shared_dependency",
                description="upstream cache-cluster flap",
                affected_batches=("A1", "A2", "B1", "B2"),
                active_windows=(GoodWindow(24, 36), GoodWindow(46, 58)),
                meets="dependency contributes"),
            FaultSource(
                id="cfg-b2-timeout", kind="config_regression",
                description="B2 lowered dependency timeout to 250ms",
                affected_batches=("B2",), affected_services=("orders",),
                active_windows=(GoodWindow(46, 58),),
                config_path="dep.timeout_ms",
                from_version="v1.1", to_version="v1.2",
                meets="B2 config regression, restore timeout; code rollback unnecessary"),
        ),
        dep_windows=(GoodWindow(24, 36), GoodWindow(46, 58)),
        note="config regression, failure-relevant knob")
    out.append(make_scenario(
        "S3-config-regression", "Timeout lowered below degraded latency",
        "B2's 250 ms dependency timeout is shorter than the degraded dependency's "
        "latency. Looks like S2 but the fix is a config restore.",
        rel3, truth3, horizon=82, at_mins=(18, 30, 44, 52, 62, 76),
        alerts=[{"raised": 48, "received": 57, "source": "slo-monitor",
                 "batch": "B2", "service": "orders", "metric": "error_rate",
                 "text": "orders B2 5xx spike"}],
        seed=31,
        expectations={
            "at_52": {"conclusion": "config_regression", "batch": "B2",
                      "action": "rollback_config", "config_path": "dep.timeout_ms"},
        }))

    # ------------------------------------------------------------------ S4
    # No fault at all. B2 changed telemetry sampling scope at 36 (effective at
    # 38): the widened scope starts counting a failing dependency path, so B2's
    # error_rate jumps and sample_count jumps. Direct probes of B2 stay healthy.
    # Reading the metric jump as a release regression would be a wrong rollback.
    rel4 = two_services(
        a1_steps=steps((0, "v1", None), (14, "v1.1", None)),
        a2_steps=steps((0, "v1", None), (28, "v1.1", None)),
        b1_steps=steps((0, "v1", None), (20, "v1.1", None)),
        b2_steps=steps(
            (0, "v1", {"telemetry.sampling_scope": "sampled-subset",
                       "telemetry.sampling_rate": 0.4}),
            (36, "v1.2", {"telemetry.sampling_scope": "all-calls",
                          "telemetry.sampling_rate": 1.6}),
        ),
    )
    truth4 = GroundTruth(
        faults=(),
        dep_windows=(),
        sampling_change=SamplingChange(
            minute=38, batch="B2", old_scope="sampled-subset",
            new_scope="all-calls", count_before=40, count_after=140,
            note="scope widened at 38 after B2 v1.2 rolled out at 36"),
        note="no faults; coverage artifact only")
    out.append(make_scenario(
        "S4-sampling-scope", "Sampling scope widens: metric jumps, probes disagree",
        "B2 error_rate and sample_count jump together at 38 with no injected "
        "fault; direct probes of B2 are healthy. Correct action is to hold.",
        rel4, truth4, horizon=82, at_mins=(16, 30, 40, 48, 60, 74),
        alerts=[{"raised": 40, "received": 46, "source": "slo-monitor",
                 "batch": "B2", "service": "orders", "metric": "error_rate",
                 "text": "orders B2 error rate above threshold"}],
        seed=41,
        expectations={
            "at_48": {"conclusion": "sampling_scope", "action": "hold"},
            "no_batch_rollback": True,
        }))

    # ------------------------------------------------------------------ S5
    # A real A2 release regression is subtle. The alert is raised at 44 but
    # delivered at 60 (16 minutes late). At 46 evidence is below threshold and
    # the alert is pending -> hold. By 52 the probe/metric evidence is clear and
    # an action is justified even though the alert still has not arrived.
    rel5 = two_services(
        a1_steps=steps((0, "v1", None), (15, "v1.1", None)),
        a2_steps=steps((0, "v1", None), (40, "v1.2", None)),
        b1_steps=steps((0, "v1", None), (22, "v1.1", None)),
        b2_steps=steps((0, "v1", None), (36, "v1.1", None)),
    )
    truth5 = GroundTruth(
        faults=(
            FaultSource(
                id="dep-flap-5", kind="shared_dependency",
                description="brief upstream flap early, then quiet",
                affected_batches=("A1", "A2", "B1", "B2"),
                active_windows=(GoodWindow(18, 28),),
                meets="dependency quiet during the A2 incident"),
            FaultSource(
                id="rel-a2-subtle", kind="release_regression",
                description="A2 v1.2 leaks retries; error rate rises slowly",
                affected_batches=("A2",), affected_services=("checkout",),
                active_windows=(GoodWindow(44, 72),),
                from_version="v1.1", to_version="v1.2", severity=0.35,
                meets="A2 v1.2 modest release regression, detected at 52"),
        ),
        dep_windows=(GoodWindow(18, 28),),
        note="subtle regression + alert delayed 16 minutes")
    out.append(make_scenario(
        "S5-late-alert", "Real regression, but the alert arrives 16 minutes late",
        "At 46 evidence is weak and the alert is still pending; hold. By 52 "
        "direct evidence is sufficient and acting does not require the alert.",
        rel5, truth5, horizon=82, at_mins=(20, 30, 46, 52, 60, 74),
        alerts=[{"raised": 44, "received": 60, "source": "slo-monitor",
                 "batch": "A2", "service": "checkout", "metric": "error_rate",
                 "text": "checkout A2 error rate high (delivered 16m late)"}],
        seed=51,
        expectations={
            "at_46": {"conclusion": "insufficient_evidence", "action": "hold",
                      "late_alert_pending": True},
            "at_52": {"conclusion": "release_regression", "batch": "A2",
                      "action": "rollback"},
        }))

    # ------------------------------------------------------------------ S6
    # B2 was deployed at 40 and the dependency window [42,58) starts right after.
    # Metrics worsen for every batch simultaneously. A "rollback the latest
    # deploy" reflex would roll back B2 -- a wrong rollback. Truth: no batch fault.
    rel6 = two_services(
        a1_steps=steps((0, "v1", None), (14, "v1.1", None)),
        a2_steps=steps((0, "v1", None), (30, "v1.1", None)),
        b1_steps=steps((0, "v1", None), (20, "v1.1", None)),
        b2_steps=steps((0, "v1", None), (40, "v1.2", None)),
    )
    truth6 = GroundTruth(
        faults=(FaultSource(
            id="dep-flap-6", kind="shared_dependency",
            description="upstream flap that coincides with B2 rollout",
            affected_batches=("A1", "A2", "B1", "B2"),
            active_windows=(GoodWindow(42, 58),),
            meets="coincidental dependency window; B2 is innocent"),
        ),
        dep_windows=(GoodWindow(42, 58),),
        note="correlation trap: latest deploy + dependency window coincide")
    out.append(make_scenario(
        "S6-wrong-rollback-trap", "Latest deploy coincides with a dependency window",
        "Aggregate metrics worsen right after B2 v1.2 rolled out, but every batch "
        "worsens equally and the dependency probe is degraded. Hold, do not roll back.",
        rel6, truth6, horizon=82, at_mins=(18, 34, 48, 56, 66, 78),
        alerts=[{"raised": 44, "received": 52, "source": "slo-monitor",
                 "batch": "B2", "service": "orders", "metric": "error_rate",
                 "text": "orders error rate up after deploy (spurious attribution)"}],
        seed=61,
        expectations={
            "at_48": {"conclusion": "shared_dependency", "action": "hold"},
            "no_batch_rollback": True,
        }))

    return out


def scenario_by_id(sid: str) -> Scenario:
    for s in scenarios():
        if s.id == sid:
            return s
    raise KeyError(sid)
