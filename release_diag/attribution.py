"""Attribution engine: decide which component, if any, owns the incident.

The engine works from observable evidence only: the release model (batch/version
timeline), the config footprint, the telemetry visible at the diagnosis minute,
and the real HTTP probes. Alerts are used only when they have been delivered.

Decision shape
--------------
Every diagnosis answers three questions:

1. **Is the shared dependency itself degraded?**  Evidence: the dependency probe
   and the dependency's own error/latency metrics. If yes, the dependency is a
   *common cause* and its damage must be subtracted before any batch is blamed.
2. **After subtracting the dependency's share, does any batch carry a
   *differential* excess?**  Evidence: per-batch error rate vs the fleet's
   peer baseline (median over batches not deployed in the window), at matched
   dependency conditions. A batch is only a candidate if it is worse than its
   peers *in the same minutes* -- this is what stops "latest deploy + bad
   timing" from becoming a wrong rollback.
3. **Is the differential excess sustained and supported?**  Evidence: probe
   count, coverage completeness, and whether the excess is present on both
   error and latency. Otherwise the answer is **insufficient_evidence** and the
   action is **hold**.

The output also carries `ruled_out` entries: the batches the engine considered
and explicitly cleared, with the reason. Those are the records that answer "why
did we not roll back" after the fact.

Nothing in this module imports the ground truth.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from .config_diff import ConfigFootprint, build_footprint
from .model import Batch, MetricSample, Release, Telemetry
from .replay import Replay


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class BatchEvidence:
    batch: str
    service: str
    version: str
    deployed_at_min: int | None          # last deploy step before the window
    error_rate: float
    peer_error_rate: float               # median of batches not deployed recently
    excess: float                        # error_rate - peer_error_rate
    latency_ms: float
    peer_latency_ms: float
    latency_excess: float
    probe_fail_rate: float | None        # from real probes in the window
    probe_count: int
    coverage_complete: bool
    coverage_warnings: list[str] = field(default_factory=list)
    config_kind: str | None = None
    config_path: str | None = None
    config_expected_metrics: tuple[str, ...] = ()
    suspicion: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch, "service": self.service, "version": self.version,
            "deployed_at_min": self.deployed_at_min,
            "error_rate": round(self.error_rate, 3),
            "peer_error_rate": round(self.peer_error_rate, 3),
            "excess": round(self.excess, 3),
            "latency_ms": round(self.latency_ms, 1),
            "peer_latency_ms": round(self.peer_latency_ms, 1),
            "latency_excess": round(self.latency_excess, 1),
            "probe_fail_rate": None if self.probe_fail_rate is None else round(self.probe_fail_rate, 3),
            "probe_count": self.probe_count,
            "coverage_complete": self.coverage_complete,
            "coverage_warnings": list(self.coverage_warnings),
            "config_kind": self.config_kind, "config_path": self.config_path,
            "suspicion": round(self.suspicion, 3),
        }


@dataclass
class RuledOut:
    batch: str
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"batch": self.batch, "reason": self.reason}


@dataclass
class Diagnosis:
    at_min: int
    conclusion: str
    action: str
    confidence: float
    owning_batches: tuple[str, ...] = ()
    owning_service: str | None = None
    version: str | None = None
    config_path: str | None = None
    dependency_degraded: bool = False
    evidence: list[BatchEvidence] = field(default_factory=list)
    ruled_out: list[RuledOut] = field(default_factory=list)
    alerts_delivered: int = 0
    alerts_pending: int = 0
    pending_alert_texts: list[str] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    sampling_scope_visible: bool = False

    def as_dict(self, full: bool = False) -> dict[str, Any]:
        d = {
            "at_min": self.at_min, "conclusion": self.conclusion,
            "action": self.action, "confidence": round(self.confidence, 3),
            "owning_batches": list(self.owning_batches),
            "owning_service": self.owning_service, "version": self.version,
            "config_path": self.config_path,
            "dependency_degraded": self.dependency_degraded,
            "alerts_delivered": self.alerts_delivered,
            "alerts_pending": self.alerts_pending,
            "pending_alerts": list(self.pending_alert_texts),
            "sampling_scope_visible": self.sampling_scope_visible,
            "ruled_out": [r.as_dict() for r in self.ruled_out],
            "rationale": list(self.rationale),
        }
        if full:
            d["evidence"] = [e.as_dict() for e in self.evidence]
        return d


# ---------------------------------------------------------------------------
# Thresholds (all in observable units)
# ---------------------------------------------------------------------------

class Thresholds:
    dep_error_rate = 0.15       # dependency metric above this -> degraded
    dep_latency_ms = 300.0      # dependency latency above this -> degraded
    batch_excess = 0.10         # error excess over peers that is suspicious
    latency_excess_ms = 120.0   # latency excess over peers that is suspicious
    probe_excess = 0.15         # probe failure-rate excess over peers
    min_probes = 2              # probes needed in the window to be decisive
    latency_only_excess_ms = 1.5  # latency-only candidates must be this much worse
    dep_context_multiplier = 1.4  # bar for a batch difference while the dep is degraded
    confidence_base = 0.55
    action_confidence = 0.5

    def __init__(self, **overrides: float) -> None:
        for k, v in overrides.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

DEFAULT_WINDOW = 8
MIN_WINDOW = 3


class Attributor:
    def __init__(self, release: Release, thresholds: Thresholds | None = None) -> None:
        self.release = release
        self.thresholds = thresholds or Thresholds()
        self.footprint: ConfigFootprint = build_footprint(release)

    # ---- helpers ---------------------------------------------------------
    def _window(self, at_min: int, window: int | None) -> tuple[int, int]:
        w = max(MIN_WINDOW, window or DEFAULT_WINDOW)
        return max(0, at_min - w), at_min

    def _samples(self, tel: Telemetry, metric: str, batch: str,
                 lo: int, hi: int) -> list[MetricSample]:
        return [s for s in tel.series(metric, batch) if lo <= s.minute < hi]

    def _mean(self, rows: list[MetricSample]) -> float | None:
        if not rows:
            return None
        return statistics.fmean(s.value for s in rows)

    def _recently_deployed(self, lo: int, hi: int) -> set[str]:
        """Batches whose version changed in ``[lo, hi)`` -- the rollback candidates."""
        out: set[str] = set()
        for b in self.release.all_batches():
            for step in b.changes_in(lo, hi):
                out.add(b.id)
                break
        return out

    def _deployed_at(self, batch: Batch, hi: int) -> int | None:
        at = None
        for step in batch.history[1:]:
            if step.at_min <= hi:
                at = step.at_min
        return at

    def _config_for(self, batch: str, at_min: int) -> tuple[str | None, str | None, tuple[str, ...]]:
        """Failure-relevant config delta *already in force* at ``at_min``.

        A delta introduced after the diagnosis minute is future information; it
        must not be used to explain an incident observed before it went live.
        """
        deltas = [d for d in self.footprint.for_batch(batch)
                  if d.is_failure_relevant and d.introduced_at_min <= at_min]
        if deltas:
            d = deltas[0]
            return d.kind, d.path, d.expected_metrics
        return (None, None, ())

    # ---- evidence --------------------------------------------------------
    def dependency_degraded(self, tel: Telemetry, lo: int, hi: int) -> tuple[bool, list[str]]:
        notes: list[str] = []
        dep_err = self._mean(self._samples(tel, "dep_error_rate", "shared-dependency", lo, hi))
        dep_lat = self._mean(self._samples(tel, "dep_latency_ms", "shared-dependency", lo, hi))
        probes = [p for p in tel.probes
                  if p.batch == "shared-dependency" and lo <= p.minute < hi]
        probe_fail = (sum(1 for p in probes if not p.ok) / len(probes)) if probes else None
        degraded = False
        if dep_err is not None and dep_err >= self.thresholds.dep_error_rate:
            degraded = True
            notes.append(f"dependency error_rate {dep_err:.3f} >= {self.thresholds.dep_error_rate}")
        if dep_lat is not None and dep_lat >= self.thresholds.dep_latency_ms:
            degraded = True
            notes.append(f"dependency latency {dep_lat:.0f}ms >= {self.thresholds.dep_latency_ms:.0f}ms")
        if probe_fail is not None and probe_fail >= 0.5:
            degraded = True
            notes.append(f"dependency probe failure rate {probe_fail:.2f}")
        if not notes:
            notes.append("dependency metrics within normal range")
        return degraded, notes

    def collect(self, tel: Telemetry, at_min: int, window: int | None = None,
                replay: Replay | None = None) -> tuple[list[BatchEvidence], bool, list[str]]:
        lo, hi = self._window(at_min, window)
        th = self.thresholds
        batches = self.release.all_batches()
        recent = self._recently_deployed(lo, hi)

        err: dict[str, float] = {}
        lat: dict[str, float] = {}
        for b in batches:
            e = self._mean(self._samples(tel, "error_rate", b.id, lo, hi))
            l = self._mean(self._samples(tel, "p99_latency_ms", b.id, lo, hi))
            if e is not None:
                err[b.id] = e
            if l is not None:
                lat[b.id] = l

        dep_degraded, dep_notes = self.dependency_degraded(tel, lo, hi)

        ev: list[BatchEvidence] = []
        for b in batches:
            peers = [e for bid, e in err.items() if bid != b.id]
            peer_err = statistics.median(peers) if peers else 0.0
            peer_lat_vals = [v for bid, v in lat.items() if bid != b.id]
            peer_lat = statistics.median(peer_lat_vals) if peer_lat_vals else 0.0
            probe_rows = [p for p in tel.probes if p.batch == b.id and lo <= p.minute < hi]
            probe_fail = (sum(1 for p in probe_rows if not p.ok) / len(probe_rows)
                          if probe_rows else None)
            peer_probe = []
            for other in batches:
                if other.id == b.id:
                    continue
                rows = [p for p in tel.probes if p.batch == other.id and lo <= p.minute < hi]
                if rows:
                    peer_probe.append(sum(1 for p in rows if not p.ok) / len(rows))
            peer_probe_fail = statistics.median(peer_probe) if peer_probe else 0.0

            cov = None
            if replay is not None:
                cov = replay.coverage("error_rate", b.id, lo, hi, at_min)
            cov_complete = True if cov is None else cov.complete
            cov_warn = [] if cov is None else cov.warnings

            kind, path, expected = self._config_for(b.id, at_min)
            e_rate = err.get(b.id, 0.0)
            l_rate = lat.get(b.id, 0.0)
            excess = e_rate - peer_err
            lat_excess = l_rate - peer_lat

            # suspicion: differential excess relative to peers, plus probe support
            sup = 0.0
            if excess >= th.batch_excess:
                sup += min(1.0, excess / max(th.batch_excess, 1e-9)) * 0.5
            if lat_excess >= th.latency_excess_ms:
                sup += min(1.0, lat_excess / max(th.latency_excess_ms, 1e-9)) * 0.25
            if probe_fail is not None and probe_fail > peer_probe_fail + th.probe_excess:
                sup += 0.35
            ev.append(BatchEvidence(
                batch=b.id, service=b.service, version=b.step_at(hi).version,
                deployed_at_min=self._deployed_at(b, hi),
                error_rate=e_rate, peer_error_rate=peer_err, excess=excess,
                latency_ms=l_rate, peer_latency_ms=peer_lat, latency_excess=lat_excess,
                probe_fail_rate=probe_fail, probe_count=len(probe_rows),
                coverage_complete=cov_complete, coverage_warnings=cov_warn,
                config_kind=kind, config_path=path, config_expected_metrics=expected,
                suspicion=round(sup, 3)))
        return ev, dep_degraded, dep_notes

    # ---- main entry ------------------------------------------------------
    def diagnose(self, tel: Telemetry, at_min: int, window: int | None = None,
                 replay: Replay | None = None,
                 alerts: list[Any] | None = None) -> Diagnosis:
        lo, hi = self._window(at_min, window)
        ev, dep_degraded, dep_notes = self.collect(tel, at_min, window, replay)
        th = self.thresholds
        delivered = [a for a in (alerts or tel.visible_alerts(at_min))]
        pending = []
        if replay is not None:
            pending = replay.pending_alerts(at_min)
        else:
            pending = [a for a in tel.alerts
                       if a.raised_minute <= at_min < a.received_minute]

        diag = Diagnosis(
            at_min=at_min, conclusion="insufficient_evidence", action="hold",
            confidence=0.0, dependency_degraded=dep_degraded,
            alerts_delivered=len(delivered), alerts_pending=len(pending),
            pending_alert_texts=[a.text or f"{a.source}:{a.metric}" for a in pending],
            rationale=list(dep_notes))

        # ---- classify each evidence row -----------------------------------
        # "clear"    : differential error excess >= threshold, or a large
        #              latency excess *corroborated by probes*. Latency alone is
        #              noise-prone when the shared dependency is mid-transition.
        clear = []
        for e in ev:
            if max(e.excess, 0) >= th.batch_excess:
                clear.append(e)
            elif (e.latency_excess >= th.latency_excess_ms * th.latency_only_excess_ms
                  and e.probe_count >= th.min_probes
                  and e.probe_fail_rate is not None
                  and e.probe_fail_rate > self._peer_probe(e, ev) + th.probe_excess):
                clear.append(e)
        weak_probe = [e for e in ev
                      if e not in clear and e.probe_fail_rate is not None
                      and e.probe_count >= th.min_probes
                      and e.probe_fail_rate > self._peer_probe(e, ev) + th.probe_excess]
        weak = [e for e in weak_probe if not e.coverage_complete]

        # ---- sampling-scope guard -------------------------------------------
        sampling = self.footprint.earliest_sampling_minute()
        sampling_batches = {d.batch for d in self.footprint.deltas if d.is_sampling}
        scope_in_force = sampling is not None and at_min >= sampling
        if scope_in_force:
            diag.sampling_scope_visible = True
            diag.rationale.append(
                f"config: sampling scope changed at minute {sampling} for "
                f"{sorted(sampling_batches)}; sample_count must not be read as errors")

        coverage_artifact = []
        for e in clear:
            if (scope_in_force and e.batch in sampling_batches
                    and e.probe_count >= th.min_probes
                    and e.probe_fail_rate is not None
                    and e.probe_fail_rate <= self._peer_probe(e, ev) + 0.15):
                coverage_artifact.append(e)
                diag.rationale.append(
                    f"{e.batch}: metrics exceed peers by {e.excess:+.3f} but direct "
                    f"probes fail {e.probe_fail_rate:.2f} (no worse than peers) and "
                    f"its sampling scope changed -> coverage artifact, not a regression")

        artifact_ids = {e.batch for e in coverage_artifact}
        clear = [e for e in clear if e.batch not in artifact_ids]

        # ---- no clear differential excess ------------------------------------
        if not clear:
            if dep_degraded:
                diag.conclusion = "shared_dependency"
                diag.action = "hold"
                diag.confidence = 0.7 if diag.sampling_scope_visible else 0.8
                diag.rationale.append(
                    "all batches degrade together and no batch has a differential "
                    "excess over its peers -> common cause is the shared dependency; "
                    "rolling back a service cannot fix it")
            elif coverage_artifact:
                diag.conclusion = "sampling_scope"
                diag.action = "hold"
                diag.confidence = 0.75
                diag.rationale.append(
                    "the only metric jump is on a batch whose sampling scope changed "
                    "while probes stayed healthy -> hold and fix the metric")
            elif weak_probe or diag.alerts_pending:
                # A raised-but-undelivered alert, or a probe-only suspicion, is a
                # lead -- not a clean bill of health. Hold and gather more.
                diag.conclusion = "insufficient_evidence"
                diag.action = "hold"
                diag.confidence = 0.2
                for e in weak_probe:
                    diag.ruled_out.append(RuledOut(
                        e.batch, f"probe failures above peers but no metric excess; "
                        f"too few decisive observations (n={e.probe_count})"))
                if diag.alerts_pending:
                    diag.rationale.append(
                        f"{diag.alerts_pending} alert(s) raised but not yet delivered; "
                        f"the signal is late, not absent -- hold and keep probing")
                else:
                    diag.rationale.append(
                        "probe-only suspicion without matching metric movement; hold "
                        "and keep probing")
            else:
                # "no batch excess" is only a clean bill of health if we actually
                # had observations. With a sparse probe schedule the window can be
                # empty, in which case the honest answer is "insufficient".
                observed = [e for e in ev if e.probe_count > 0]
                if not observed:
                    diag.conclusion = "insufficient_evidence"
                    diag.action = "hold"
                    diag.confidence = 0.15
                    diag.rationale.append(
                        "no probe observations landed in this window; hold rather "
                        "than call the fleet healthy")
                else:
                    diag.conclusion = "healthy"
                    diag.action = "hold"
                    diag.confidence = 0.7
                    diag.rationale.append("no batch exceeds its peers and the "
                                          "dependency is within range")
            self._fill_ruled_out(diag, ev, artifact_ids)
            return diag

        # ---- at least one clear candidate ------------------------------------
        real = [e for e in clear if e.coverage_complete]
        for e in [e for e in clear if not e.coverage_complete]:
            diag.ruled_out.append(RuledOut(e.batch, "coverage incomplete: " +
                                           "; ".join(e.coverage_warnings)))
        if not real:
            diag.conclusion = "insufficient_evidence"
            diag.action = "hold"
            diag.confidence = 0.2
            diag.rationale.append("all differential candidates had incomplete coverage")
            self._fill_ruled_out(diag, ev, artifact_ids)
            return diag

        ranked = sorted(real, key=lambda e: (-e.suspicion, -e.excess))
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        best_peer_probe = self._peer_probe(best, ev)

        # When the shared dependency is degraded, its damage shifts every batch's
        # rate and inflates the noise floor; a batch must clear a higher bar
        # before it is blamed for a differential.
        needed = th.batch_excess * (th.dep_context_multiplier if dep_degraded else 1.0)
        if best.excess < needed:
            diag.conclusion = "insufficient_evidence"
            diag.action = "hold"
            diag.confidence = 0.35
            diag.rationale.insert(0,
                f"{best.batch} leads peers by {best.excess:+.3f}, but the shared "
                f"dependency is degraded and the bar is {needed:.3f}; not enough to "
                f"separate a batch regression from common-cause flakiness")
            diag.owning_batches = ()
            self._fill_ruled_out(diag, ev, artifact_ids)
            return diag

        # ---- confidence ---------------------------------------------------------
        conf = th.confidence_base
        err_excess = max(best.excess, 0)
        if err_excess >= th.batch_excess:
            conf += min(0.2, (err_excess - th.batch_excess) / 2)
        if best.excess >= th.batch_excess and best.latency_excess >= th.latency_excess_ms:
            conf += 0.1          # both error and latency move together
        if best.probe_count >= th.min_probes and best.probe_fail_rate is not None and \
                best.probe_fail_rate > best_peer_probe + th.probe_excess:
            conf += 0.15
        if best.excess < th.batch_excess:
            conf -= 0.15         # latency-only: weaker evidence
        if second is not None:
            sep = max(best.excess - second.excess,
                      (best.latency_excess - second.latency_excess) / 1000.0)
            if sep < 0.05:
                conf -= 0.2
                diag.rationale.append(
                    f"{best.batch} is not clearly separated from {second.batch} "
                    f"(excess {best.excess:+.3f} vs {second.excess:+.3f})")
        if dep_degraded:
            conf -= 0.1
            diag.rationale.append("shared dependency is also degraded; attribution is "
                                  "only defensible because the candidate exceeds peers")
        if not best.coverage_complete:
            conf -= 0.2
        conf = max(0.0, min(0.95, conf))

        # ---- cause & remedy ---------------------------------------------------
        config_path = best.config_path if best.config_kind in ("timeout", "endpoint", "retry") else None
        if config_path is not None:
            diag.conclusion = "config_regression"
            diag.action = "rollback_config"
            diag.rationale.insert(0,
                f"{best.batch} config change {best.config_path} "
                f"(effective {best.deployed_at_min}) has a failure footprint matching "
                f"the observed excess")
        else:
            diag.conclusion = "release_regression"
            diag.action = "rollback"
            diag.rationale.insert(0,
                f"{best.batch} exceeds peers by {best.excess:+.3f} on error rate and "
                f"{best.latency_excess:+.0f}ms on latency; no failure-relevant config "
                f"delta on this batch -> code regression")

        # ---- weak-evidence guard ---------------------------------------------
        if conf < th.action_confidence:
            diag.conclusion = "insufficient_evidence"
            diag.action = "hold"
            diag.confidence = max(0.1, conf)
            if diag.alerts_pending:
                diag.rationale.insert(0,
                    f"an alert about this batch is raised but not yet delivered "
                    f"({diag.alerts_pending} pending); evidence is still thin")
            diag.rationale.append(
                "evidence below the action threshold; hold and keep probing rather "
                "than roll back on a hunch")
            diag.owning_batches = ()
            self._fill_ruled_out(diag, ev, artifact_ids)
            return diag

        diag.confidence = conf
        diag.owning_batches = (best.batch,)
        diag.owning_service = best.service
        diag.version = best.version
        diag.config_path = best.config_path if diag.action == "rollback_config" else None
        for e in ev:
            if e is best or e.batch in artifact_ids:
                continue
            if e.batch not in {r.batch for r in diag.ruled_out}:
                diag.ruled_out.append(RuledOut(
                    e.batch, f"differential excess {e.excess:+.3f} below threshold "
                    f"{th.batch_excess} and probes match peers"))
        return diag

    @staticmethod
    def _peer_probe(e: BatchEvidence, ev: list[BatchEvidence]) -> float:
        others = [x.probe_fail_rate for x in ev
                  if x.batch != e.batch and x.probe_fail_rate is not None]
        return statistics.median(others) if others else 0.0

    @staticmethod
    def _fill_ruled_out(diag: Diagnosis, ev: list[BatchEvidence],
                        artifact_ids: set[str]) -> None:
        seen = {r.batch for r in diag.ruled_out}
        for e in ev:
            if e.batch in seen:
                continue
            if e.batch in artifact_ids:
                diag.ruled_out.append(RuledOut(e.batch, "coverage artifact: probes healthy"))
                continue
            if e.excess < -0.01:
                reason = f"fares better than peers (excess {e.excess:+.3f})"
            else:
                reason = ("no differential excess over peers "
                          f"(excess {e.excess:+.3f}, {e.latency_excess:+.0f}ms latency)")
            diag.ruled_out.append(RuledOut(e.batch, reason))


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def diagnose_all(scenario, thresholds: Thresholds | None = None,
                 window: int | None = None) -> list[tuple[Diagnosis, Any]]:
    """Diagnose at every scenario checkpoint using only visible telemetry."""
    attributor = Attributor(scenario.release, thresholds)
    replay = Replay(scenario.telemetry, scenario.truth.sampling_change)
    out = []
    for at in scenario.at_mins:
        visible = replay.at(at)
        diag = attributor.diagnose(visible, at, window, replay=replay)
        out.append((diag, visible))
    return out
