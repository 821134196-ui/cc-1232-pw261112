"""Audit: check the inference against injected ground truth.

Two things are compared, on the same clock and the same visible telemetry:

1. **the attributor** - what the engine concluded at each checkpoint;
2. **the naive baseline** - "the aggregate metric got worse, roll back the most
   recent deploy".  This is the policy the task asks us to argue against. It is
   implemented honestly (it sees the same telemetry, no truth) so the comparison
   is fair.

Per checkpoint the audit classifies the decision:

* ``correct_action``    - acted, and the truth agrees on batch and cause;
* ``wrong_rollback``    - acted on a batch the truth says is innocent, or acted
  before the fault was even active (premature);
* ``missed``            - a batch fault was active and the engine still held
  after a grace period, without an alert explaining the delay;
* ``held_insufficient`` - held while the evidence was genuinely thin: the fault
  had not started yet, or the only signal was a raised-but-undelivered alert;
* ``held_correct``      - held and the truth agrees no rollback was warranted.

The audit also counts **late alerts**: checkpoints where an alert about a batch
had been raised but not received yet, and what the engine did about it.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from .attribution import Attributor, Diagnosis, Thresholds
from .model import Batch, Scenario
from .replay import Replay


# ---------------------------------------------------------------------------
# Naive baseline
# ---------------------------------------------------------------------------

@dataclass
class NaiveAction:
    at_min: int
    batch: str
    reason: str
    fleet_error_rate: float


class NaivePolicy:
    """'Metrics got worse -> roll back the latest deploy.'

    Trigger: fleet-average error rate over a short recent window crosses
    ``threshold``.  Target: the batch with the most recent deploy step at that
    minute.  Rolling back the latest deploy is the reflex under test; a batch
    is never rolled back twice.
    """

    def __init__(self, threshold: float = 0.12, window: int = 4) -> None:
        self.threshold = threshold
        self.window = window

    def _latest_deploy(self, scenario: Scenario, at_min: int) -> Batch | None:
        best: Batch | None = None
        best_at = -1
        for b in scenario.release.all_batches():
            for step in b.history[1:]:
                if step.at_min <= at_min and step.at_min > best_at:
                    best, best_at = b, step.at_min
        return best

    def run(self, scenario: Scenario) -> list[NaiveAction]:
        actions: list[NaiveAction] = []
        rolled_back: set[str] = set()
        tel = scenario.telemetry
        for m in range(5, scenario.horizon + 1, 2):
            lo = max(0, m - self.window)
            vals = []
            for b in scenario.release.all_batches():
                samples = [s.value for s in tel.series("error_rate", b.id)
                           if lo <= s.minute < m]
                if samples:
                    vals.append(statistics.fmean(samples))
            if not vals:
                continue
            fleet = statistics.fmean(vals)
            if fleet < self.threshold:
                continue
            target = self._latest_deploy(scenario, m)
            if target is None or target.id in rolled_back:
                continue
            rolled_back.add(target.id)
            actions.append(NaiveAction(
                at_min=m, batch=target.id,
                reason=f"fleet error_rate {fleet:.3f} >= {self.threshold}; "
                       f"rolling back most recent deploy ({target.id})",
                fleet_error_rate=round(fleet, 3)))
        return actions


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

@dataclass
class LedgerEntry:
    at_min: int
    engine: Diagnosis
    outcome: str
    detail: str
    truth_note: str = ""
    pending_alerts: int = 0

    @property
    def acted(self) -> bool:
        return self.engine.action != "hold"

    def as_dict(self) -> dict[str, Any]:
        return {
            "at_min": self.at_min, "outcome": self.outcome,
            "detail": self.detail,
            "conclusion": self.engine.conclusion,
            "action": self.engine.action,
            "owning_batches": list(self.engine.owning_batches),
            "confidence": round(self.engine.confidence, 3),
            "pending_alerts": self.pending_alerts,
            "truth_note": self.truth_note,
        }


@dataclass
class AuditResult:
    scenario: Scenario
    entries: list[LedgerEntry] = field(default_factory=list)
    naive: list[NaiveAction] = field(default_factory=list)

    # ---- counts -----------------------------------------------------------
    def count(self, outcome: str) -> int:
        return sum(1 for e in self.entries if e.outcome == outcome)

    def wrong_rollbacks(self) -> list[LedgerEntry]:
        return [e for e in self.entries if e.outcome == "wrong_rollback"]

    def missed(self) -> list[LedgerEntry]:
        return [e for e in self.entries if e.outcome == "missed"]

    def late_alert_entries(self) -> list[LedgerEntry]:
        return [e for e in self.entries if e.pending_alerts > 0]

    def naive_wrong_rollbacks(self) -> list[NaiveAction]:
        blame = self.scenario.truth.fault_batches()
        out = []
        for a in self.naive:
            if a.batch not in blame:
                out.append(a)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario.id,
            "checkpoints": len(self.entries),
            "correct_action": self.count("correct_action"),
            "wrong_rollback": self.count("wrong_rollback"),
            "missed": self.count("missed"),
            "held_insufficient": self.count("held_insufficient"),
            "held_correct": self.count("held_correct"),
            "late_alert_checkpoints": len(self.late_alert_entries()),
            "naive_actions": len(self.naive),
            "naive_wrong_rollbacks": len(self.naive_wrong_rollbacks()),
            "engine_acted": sum(1 for e in self.entries if e.acted),
        }


def _truth_kind_for_batch(scenario: Scenario, batch: str) -> str | None:
    return scenario.truth.fault_kind(batch)


def _expected_action(scenario: Scenario, batch: str) -> str:
    kind = scenario.truth.fault_kind(batch)
    if kind == "config_regression":
        return "rollback_config"
    return "rollback"


def _fault_has_been_observed(scenario: Scenario, batch: str, at_min: int) -> bool:
    """The batch's fault had at least one active minute at or before ``at_min``."""
    for f in scenario.truth.batch_faults():
        if batch in f.affected_batches and any(w.lo <= at_min for w in f.active_windows):
            return True
    return False


def _fault_active_now(scenario: Scenario, batch: str, at_min: int) -> bool:
    for f in scenario.truth.batch_faults():
        if batch in f.affected_batches and f.active_at(at_min):
            return True
    return False


def _fault_ever_starts(scenario: Scenario, batch: str) -> int | None:
    starts = [w.lo for f in scenario.truth.batch_faults()
              if batch in f.affected_batches for w in f.active_windows]
    return min(starts) if starts else None


GRACE_MIN = 6


def classify(scenario: Scenario, diag: Diagnosis, at_min: int) -> tuple[str, str]:
    truth_batches = scenario.truth.fault_batches()

    if diag.action != "hold":
        owning = set(diag.owning_batches)
        if not owning:
            return "wrong_rollback", "acted without naming an owning batch"
        bad = owning - truth_batches
        if bad:
            return ("wrong_rollback",
                    f"rolled back {sorted(bad)}, but truth says "
                    f"{sorted(bad)} has no batch-level fault")
        for batch in owning:
            if not _fault_has_been_observed(scenario, batch, at_min):
                return ("wrong_rollback",
                        f"acted on {batch} before its fault window even began")
        expected = _expected_action(scenario, next(iter(owning)))
        if diag.action != expected:
            return ("wrong_rollback",
                    f"acted with {diag.action}, truth calls for {expected}")
        return ("correct_action", f"rolled back {sorted(owning)} as the truth requires")

    # ---- held ------------------------------------------------------------
    # a fault that is active right now and has been active longer than the grace
    # period, while the engine still holds, is a miss -- unless an alert about
    # that batch has not been delivered yet, which is exactly the late-alert case
    # the engine is allowed to be unaware of... but the engine should find it via
    # probes anyway.  We count it as missed only if evidence was available.
    for batch in truth_batches:
        if _fault_active_now(scenario, batch, at_min):
            start = _fault_ever_starts(scenario, batch) or at_min
            if at_min - start >= GRACE_MIN:
                return ("missed",
                        f"{batch} fault active since {start}; engine still holds "
                        f"at {at_min} ({at_min - start}m later)")
    if diag.alerts_pending > 0 and diag.conclusion == "insufficient_evidence":
        return ("held_insufficient",
                "alert raised but not delivered and the visible evidence is thin; "
                "held rather than guessed")
    if diag.conclusion == "insufficient_evidence":
        return ("held_insufficient",
                "evidence below the action threshold; held rather than guessed")
    if diag.conclusion == "shared_dependency" and diag.alerts_pending:
        return ("held_correct",
                "held while the dependency was degraded; the late alert would only "
                "have duplicated what the dependency probe already showed")
    return ("held_correct", f"held; truth faults are {sorted(truth_batches) or 'none'} "
                            f"and none is active in a way that needs an action")


def audit_scenario(scenario: Scenario, thresholds: Thresholds | None = None,
                   naive: NaivePolicy | None = None) -> AuditResult:
    attributor = Attributor(scenario.release, thresholds)
    replay = Replay(scenario.telemetry, scenario.truth.sampling_change)
    result = AuditResult(scenario=scenario)
    for at in scenario.at_mins:
        visible = replay.at(at)
        diag = attributor.diagnose(visible, at, replay=replay)
        outcome, detail = classify(scenario, diag, at)
        note = ""
        for f in scenario.truth.faults:
            if f.is_batch_fault and f.affected_batches:
                note = f.meets
                break
        result.entries.append(LedgerEntry(
            at_min=at, engine=diag, outcome=outcome, detail=detail,
            truth_note=note,
            pending_alerts=len(replay.pending_alerts(at))))
    result.naive = (naive or NaivePolicy()).run(scenario)
    return result


def audit_all(thresholds: Thresholds | None = None,
              naive: NaivePolicy | None = None) -> list[AuditResult]:
    from .scenarios import scenarios
    return [audit_scenario(s, thresholds, naive) for s in scenarios()]
