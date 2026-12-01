"""Tests for the release diagnosis toolkit (stdlib ``unittest`` only).

Run:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from release_diag.attribution import Attributor
from release_diag.audit import audit_all
from release_diag.config_diff import build_footprint, classify_path, flatten, state_diff
from release_diag.fake_cluster import ClusterServer, ClusterSpec
from release_diag.live_demo import run_live, version_by_batch
from release_diag.model import (
    Alert, Batch, DeployStep, GoodWindow, MetricSample, ProbeObservation,
    Release, SamplingChange, Service, Telemetry,
)
from release_diag.probe import ProbeClient
from release_diag.replay import Replay, coverage_of
from release_diag.scenarios import scenarios, scenario_by_id


class TestConfigDiff(unittest.TestCase):
    def test_flatten_nested(self):
        cfg = {"dep": {"timeout_ms": 3000}, "telemetry": {"scope": "all"}}
        flat = flatten(cfg)
        self.assertEqual(flat["dep.timeout_ms"], 3000)
        self.assertEqual(flat["telemetry.scope"], "all")

    def test_state_diff_reports_change_and_unset(self):
        a = {"dep.timeout_ms": 3000}
        b = {"dep.timeout_ms": 250, "new.key": 1}
        rows = state_diff(a, b)
        paths = {r[0] for r in rows}
        self.assertIn("dep.timeout_ms", paths)
        self.assertIn("new.key", paths)

    def test_sampling_scope_never_classified_as_failure_knob(self):
        kind, metrics, _ = classify_path("telemetry.sampling_scope")
        self.assertEqual(kind, "sampling_scope")
        self.assertEqual(metrics, ("sample_count",))

    def test_timeout_is_failure_relevant(self):
        kind, metrics, _ = classify_path("dep.timeout_ms")
        self.assertEqual(kind, "timeout")
        self.assertIn("error_rate", metrics)

    def test_footprint_finds_only_changed_batch(self):
        release = scenario_by_id("S3-config-regression").release
        fp = build_footprint(release)
        batches = fp.batches_with_failure_relevant_deltas()
        self.assertEqual(batches, {"B2"})
        deltas = fp.for_batch("B2")
        self.assertEqual(deltas[0].path, "dep.timeout_ms")
        self.assertEqual(deltas[0].introduced_at_min, 42)
        self.assertEqual(deltas[0].introduced_version, "v1.2")

    def test_footprint_sampling_not_failure_relevant(self):
        release = scenario_by_id("S4-sampling-scope").release
        fp = build_footprint(release)
        self.assertEqual(fp.batches_with_failure_relevant_deltas(), set())
        self.assertEqual(fp.batches_with_any_delta(), {"B2"})


class TestReplayVisibility(unittest.TestCase):
    def _tel(self):
        return Telemetry(
            metric_samples=[
                MetricSample(minute=m, value=0.1, labels={"metric": "x", "batch": "b"})
                for m in range(10)],
            probes=[ProbeObservation(minute=5, instance="i", batch="b", service="s",
                                     ok=False, latency_ms=100, status=500)],
            alerts=[Alert(raised_minute=3, received_minute=9, source="mon",
                          metric="x", text="late")])

    def test_metric_sample_hidden_until_next_minute(self):
        tel = self._tel().truncate(4)
        self.assertEqual([s.minute for s in tel.series("x", "b")], [0, 1, 2, 3])

    def test_probe_visible_at_its_minute(self):
        tel = self._tel().truncate(5)
        self.assertEqual(len(tel.probes), 1)

    def test_late_alert_not_visible_before_receipt(self):
        tel = self._tel().truncate(8)
        self.assertEqual(tel.visible_alerts(8), [])
        tel9 = self._tel().truncate(9)
        self.assertEqual(len(tel9.visible_alerts(9)), 1)

    def test_pending_alert_reported(self):
        replay = Replay(self._tel())
        pending = replay.pending_alerts(8)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0].delay, 6)
        self.assertEqual(replay.pending_alerts(9), [])

    def test_coverage_flags_mixed_scope(self):
        samples = [MetricSample(minute=m, value=1, labels={"metric": "e", "batch": "B2"})
                   for m in range(30, 40)]
        change = SamplingChange(minute=35, batch="B2", old_scope="a", new_scope="b")
        cov = coverage_of(samples, 1, 10, "b", change)
        self.assertIn("sampling scope changed inside window", " ".join(cov.warnings))


class TestAttribution(unittest.TestCase):
    def test_s1_should_not_blame_a_batch(self):
        sc = scenario_by_id("S1-shared-dependency")
        a = Attributor(sc.release)
        replay = Replay(sc.telemetry, sc.truth.sampling_change)
        for at in (26, 54):
            d = a.diagnose(replay.at(at), at, replay=replay)
            self.assertEqual(d.conclusion, "shared_dependency")
            self.assertEqual(d.action, "hold")
            self.assertEqual(d.owning_batches, ())
            self.assertTrue(d.dependency_degraded)

    def test_s2_should_blame_a2_release(self):
        sc = scenario_by_id("S2-release-regression")
        a = Attributor(sc.release)
        replay = Replay(sc.telemetry, sc.truth.sampling_change)
        d = a.diagnose(replay.at(50), 50, replay=replay)
        self.assertEqual(d.conclusion, "release_regression")
        self.assertEqual(d.action, "rollback")
        self.assertEqual(d.owning_batches, ("A2",))
        self.assertEqual(d.version, "v1.2")

    def test_s3_should_roll_back_config_not_code(self):
        sc = scenario_by_id("S3-config-regression")
        a = Attributor(sc.release)
        replay = Replay(sc.telemetry, sc.truth.sampling_change)
        d = a.diagnose(replay.at(52), 52, replay=replay)
        self.assertEqual(d.conclusion, "config_regression")
        self.assertEqual(d.action, "rollback_config")
        self.assertEqual(d.owning_batches, ("B2",))
        self.assertEqual(d.config_path, "dep.timeout_ms")

    def test_s4_sampling_scope_is_not_a_rollback(self):
        sc = scenario_by_id("S4-sampling-scope")
        a = Attributor(sc.release)
        replay = Replay(sc.telemetry, sc.truth.sampling_change)
        d = a.diagnose(replay.at(48), 48, replay=replay)
        self.assertEqual(d.conclusion, "sampling_scope")
        self.assertEqual(d.action, "hold")
        self.assertEqual(d.owning_batches, ())
        self.assertTrue(d.sampling_scope_visible)

    def test_s5_holds_while_alert_pending_then_acts(self):
        sc = scenario_by_id("S5-late-alert")
        a = Attributor(sc.release)
        replay = Replay(sc.telemetry, sc.truth.sampling_change)
        at46 = a.diagnose(replay.at(46), 46, replay=replay)
        self.assertEqual(at46.conclusion, "insufficient_evidence")
        self.assertEqual(at46.action, "hold")
        self.assertEqual(at46.alerts_pending, 1)
        at52 = a.diagnose(replay.at(52), 52, replay=replay)
        self.assertEqual(at52.conclusion, "release_regression")
        self.assertEqual(at52.owning_batches, ("A2",))
        # acting at 52 does not depend on the alert, which arrives at 60
        self.assertEqual(at52.alerts_delivered, 0)
        self.assertEqual(at52.alerts_pending, 1)

    def test_s6_does_not_roll_back_latest_deploy(self):
        sc = scenario_by_id("S6-wrong-rollback-trap")
        a = Attributor(sc.release)
        replay = Replay(sc.telemetry, sc.truth.sampling_change)
        for at in (48, 56):
            d = a.diagnose(replay.at(at), at, replay=replay)
            self.assertEqual(d.action, "hold")
            self.assertNotIn("B2", d.owning_batches)
            self.assertEqual(d.conclusion, "shared_dependency")

    def test_every_diagnosis_has_a_rationale(self):
        for sc in scenarios():
            attributor = Attributor(sc.release)
            replay = Replay(sc.telemetry, sc.truth.sampling_change)
            for at in sc.at_mins:
                d = attributor.diagnose(replay.at(at), at, replay=replay)
                self.assertTrue(d.rationale, f"{sc.id}@{at} produced no rationale")
                self.assertGreaterEqual(d.confidence, 0.0)
                self.assertLessEqual(d.confidence, 1.0)


class TestAudit(unittest.TestCase):
    def test_no_wrong_rollbacks_by_engine(self):
        for result in audit_all():
            self.assertEqual(result.count("wrong_rollback"), 0,
                             f"{result.scenario.id} produced a wrong rollback")

    def test_no_missed_active_faults(self):
        for result in audit_all():
            self.assertEqual(result.count("missed"), 0,
                             f"{result.scenario.id} missed an active fault")

    def test_naive_policy_does_make_wrong_rollbacks(self):
        tot = sum(len(r.naive_wrong_rollbacks()) for r in audit_all())
        self.assertGreaterEqual(tot, 5,
                                "the naive baseline should be demonstrably worse")

    def test_every_scenario_has_a_ledger(self):
        results = audit_all()
        self.assertEqual(len(results), len(scenarios()))
        for r in results:
            self.assertTrue(r.entries)
            for e in r.entries:
                self.assertIn(e.outcome, {
                    "correct_action", "wrong_rollback", "missed",
                    "held_insufficient", "held_correct"})


class TestLiveHttp(unittest.TestCase):
    """Real sockets. One accelerated run serves the whole class."""

    _cache = None

    @classmethod
    def setUpClass(cls):
        if TestLiveHttp._cache is None:
            TestLiveHttp._cache = run_live(minutes=tuple(range(2, 84, 2)),
                                          probes_per_instance=10, max_workers=48)
        cls.live, cls.spec, cls.release, cls.truth = TestLiveHttp._cache

    def test_probes_are_real_http(self):
        self.assertGreater(len(self.live.probes), 500)
        # a healthy probe carries JSON served by the cluster
        ok = [p for p in self.live.probes if p.ok and p.batch != "shared-dependency"]
        self.assertTrue(ok)
        self.assertTrue(all(p.body and '"ok"' in p.body for p in ok[:20]))

    def test_version_identified_per_batch_from_responses(self):
        versions = version_by_batch(self.live)
        self.assertEqual(versions["A1"]["latest_version"], "v1.1")
        self.assertEqual(versions["A2"]["latest_version"], "v1.2")
        self.assertEqual(versions["B1"]["latest_version"], "v1.1")
        self.assertEqual(versions["B2"]["latest_version"], "v1.2")
        # B2's versions changed twice during the run
        self.assertGreaterEqual(len(versions["B2"]["version_timeline"]), 3)

    def test_attribution_on_live_data(self):
        tel = self.live.telemetry()
        a = Attributor(self.release)
        at54 = a.diagnose(tel.truncate(54), 54)
        self.assertEqual(at54.conclusion, "release_regression")
        self.assertEqual(at54.owning_batches, ("A2",))
        at74 = a.diagnose(tel.truncate(74), 74)
        self.assertEqual(at74.conclusion, "config_regression")
        self.assertEqual(at74.owning_batches, ("B2",))
        self.assertEqual(at74.config_path, "dep.timeout_ms")

    def test_dependency_window_is_not_a_rollback(self):
        tel = self.live.telemetry()
        a = Attributor(self.release)
        at24 = a.diagnose(tel.truncate(24), 24)
        self.assertEqual(at24.action, "hold")


class TestLiveClusterInjection(unittest.TestCase):
    """Fault injection at the server level, independent of the engine."""

    def test_bad_timeout_only_fails_under_degraded_dependency(self):
        spec = ClusterSpec(
            services={"s": {"batches": {"b": [{"at_min": 0, "version": "v1",
                                              "config": {"dep": {"timeout_ms": 150}}}],
                            },
                            "instances": {"b": ["i1"]}}},
            dep_windows=[{"lo": 10, "hi": 20}],
            bad_timeouts=[{"batch": "b", "timeout_ms": 150, "versions": ["v1"]}],
            seed=3)
        clock = {"m": 0}
        server = ClusterServer(spec, minute_fn=lambda: clock["m"]).start()
        client = ProbeClient(server.base_url, timeout_s=3.0)
        try:
            clock["m"] = 5        # dependency healthy
            healthy = [client.probe_instance("i1", "b", "s", 5) for _ in range(20)]
            clock["m"] = 15       # dependency degraded, 150 ms timeout
            degraded = [client.probe_instance("i1", "b", "s", 15) for _ in range(20)]
        finally:
            server.stop()
        self.assertLessEqual(sum(1 for p in healthy if not p.ok), 6)
        self.assertGreaterEqual(sum(1 for p in degraded if not p.ok), 10)
        self.assertTrue(all(p.status == 504 for p in degraded if not p.ok))

    def test_release_bug_gated_on_dependency(self):
        spec = ClusterSpec(
            services={"s": {"batches": {"good": [{"at_min": 0, "version": "v1", "config": {}}],
                                        "buggy": [{"at_min": 0, "version": "v2", "config": {}}]},
                            "instances": {"good": ["g"], "buggy": ["b"]}}},
            dep_windows=[{"lo": 10, "hi": 20}],
            release_bugs=[{"batch": "buggy"}],
            seed=5)
        clock = {"m": 0}
        server = ClusterServer(spec, minute_fn=lambda: clock["m"]).start()
        client = ProbeClient(server.base_url, timeout_s=3.0)
        try:
            clock["m"] = 5
            g_healthy = [client.probe_instance("g", "good", "s", 5) for _ in range(20)]
            b_healthy = [client.probe_instance("b", "buggy", "s", 5) for _ in range(20)]
            clock["m"] = 15
            g_deg = [client.probe_instance("g", "good", "s", 15) for _ in range(20)]
            b_deg = [client.probe_instance("b", "buggy", "s", 15) for _ in range(20)]
        finally:
            server.stop()
        # buggy is innocent while the dependency is healthy
        self.assertLessEqual(sum(1 for p in b_healthy if not p.ok), 4)
        # under degradation, buggy is clearly worse than good
        bug_rate = sum(1 for p in b_deg if not p.ok) / len(b_deg)
        good_rate = sum(1 for p in g_deg if not p.ok) / len(g_deg)
        self.assertGreater(bug_rate, good_rate + 0.15)


class TestScenarioIntegrity(unittest.TestCase):
    def test_scenarios_have_injected_truth(self):
        for sc in scenarios():
            self.assertTrue(sc.truth.faults or sc.truth.sampling_change
                            or sc.id.startswith("S4"),
                            f"{sc.id} has neither a fault nor a sampling change")

    def test_checkpoints_are_sorted(self):
        for sc in scenarios():
            self.assertEqual(list(sc.at_mins), sorted(sc.at_mins))


if __name__ == "__main__":
    unittest.main()
