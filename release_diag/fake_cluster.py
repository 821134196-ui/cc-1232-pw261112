"""A local fake cluster that really serves HTTP.

Two services run on one process; every instance is addressable by host label.
The cluster is built from a *cluster spec* that is written independently of the
diagnosis: it contains the release timeline, the pre-injected faults, and the
dependency's degradation windows. This is the "预先注入的故障来源" that the
inference is later checked against.

The app handler is deliberately dependent on a shared upstream: every request
to ``/app/query`` is served by calling ``/dep/query``. That is how an
intermittently failing shared dependency makes *both* services falter, including
batches that were never touched by either release.

Failure modes the spec can inject (each keyed to a batch or to the dependency):

* ``dep_windows``      - the shared dependency is degraded (slow + 5xx occasionally)
                         in the given minute windows (minute = wall clock since start).
* ``release_bug``      - a batch turns the dependency's *occasional* error into a
                         hard error and multiplies latency. Damage is gated on the
                         dependency being degraded, so it only shows during dep
                         degradation: this is the "release regression hiding behind
                         shared flakiness" case.
* ``config_bad_timeout`` - a batch lowered its dependency timeout below the
                         dependency's degraded latency, so only that batch fails.
                         This is a *config* fault, not a code regression.
* ``sampling_scope``   - the dependency's collector changes its scope at a minute.
                         Visible on ``/dep/metrics`` as a different sample scope and
                         a different sample count. Should never be read as errors.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse


@dataclass
class Instance:
    id: str
    batch: str
    service: str
    # runtime
    version: str = "v0"
    config: dict[str, Any] = field(default_factory=dict)
    release_bug: bool = False
    bug_windows: list[tuple[int, int]] | None = None
    bad_timeout_ms: int | None = None
    bad_timeout_versions: tuple[str, ...] | None = None
    recovery_minute: int | None = None

    def bug_active(self, minute: int) -> bool:
        if not self.release_bug:
            return False
        if self.recovery_minute is not None and minute >= self.recovery_minute:
            return False
        if self.bug_windows is None:
            return True
        return any(lo <= minute < hi for lo, hi in self.bug_windows)

    def timeout_active(self, minute: int) -> bool:
        if self.bad_timeout_ms is None:
            return False
        if self.recovery_minute is not None and minute >= self.recovery_minute:
            return False
        if self.bad_timeout_versions is None:
            return True
        return self.version in self.bad_timeout_versions


@dataclass
class ClusterSpec:
    """Everything the cluster needs.  Written by the scenario builder."""

    services: dict[str, dict[str, Any]] = field(default_factory=dict)
    # services[name] = {"batches": {batch_id: [{"at_min":..,"version":..,"config":{..}}, ...]},
    #                   "instances": {batch_id: [instance_id, ...]}}
    dep_windows: list[dict[str, Any]] = field(default_factory=list)
    release_bugs: list[dict[str, Any]] = field(default_factory=list)      # {"batch": id}
    bad_timeouts: list[dict[str, Any]] = field(default_factory=list)      # {"batch": id, "timeout_ms": n}
    dep_latency_ms: float = 8.0
    dep_error_rate: float = 0.02
    dep_degraded_latency_ms: float = 140.0
    dep_degraded_error_rate: float = 0.25
    sampling_scope_change: dict[str, Any] | None = None  # {"at_min", "scope_before", "scope_after", "count_before", "count_after"}
    seed: int = 7
    sleep_scale: float = 1.0      # <1 accelerates the emulated latency without changing it

    def as_dict(self) -> dict[str, Any]:
        return {
            "services": self.services,
            "dep_windows": self.dep_windows,
            "release_bugs": self.release_bugs,
            "bad_timeouts": self.bad_timeouts,
            "dep_latency_ms": self.dep_latency_ms,
            "dep_error_rate": self.dep_error_rate,
            "dep_degraded_latency_ms": self.dep_degraded_latency_ms,
            "dep_degraded_error_rate": self.dep_degraded_error_rate,
            "sampling_scope_change": self.sampling_scope_change,
            "seed": self.seed,
            "sleep_scale": self.sleep_scale,
        }


def _minute_now(started: float) -> int:
    return int((time.monotonic() - started) // 60.0)


class Cluster:
    """Runs the HTTP server and owns mutable instance state.

    ``minute_fn`` overrides the wall clock; tests use it to move the release
    timeline forward while still making real HTTP calls at each minute.

    ``recovery_minute`` is when a batch's injected fault is cleared. It models
    the operator rolling the bad batch back: after that minute the batch serves
    healthy traffic again. This keeps a later segment of the run attributable to
    a different batch and simulates the *outcome* of a correct action.
    """

    def __init__(self, spec: ClusterSpec, started: float | None = None,
                 minute_fn=None) -> None:
        self.spec = spec
        self.started = started if started is not None else time.monotonic()
        self._minute_fn = minute_fn
        self.lock = threading.Lock()
        # Per-request RNGs are derived from (seed, minute, instance, per-minute
        # counter).  The counter is keyed by (instance, minute), so each probe
        # minute's multiset of behaviour draws is independent of how many probes
        # earlier minutes issued or in what order threads ran. That makes a replay
        # reproducible without assuming one thread schedule.
        self._request_seq: dict[tuple[str, int], int] = {}
        self._dep_seq: dict[tuple[int, str], int] = {}
        self.instances: dict[str, Instance] = {}
        for svc_name, svc in spec.services.items():
            for batch_id, steps in svc["batches"].items():
                for inst_id in svc["instances"][batch_id]:
                    inst = Instance(id=inst_id, batch=batch_id, service=svc_name)
                    self.instances[inst_id] = inst
        for bug in spec.release_bugs:
            windows = bug.get("windows")
            for inst in self._batch_instances(bug["batch"]):
                inst.release_bug = True
                inst.bug_windows = None if windows is None else [
                    (int(w["lo"]), int(w["hi"])) for w in windows]
                inst.recovery_minute = bug.get("recovery_minute")
        for bad in spec.bad_timeouts:
            versions = bad.get("versions")
            for inst in self._batch_instances(bad["batch"]):
                inst.bad_timeout_ms = int(bad["timeout_ms"])
                inst.bad_timeout_versions = (None if versions is None
                                             else tuple(versions))
                inst.recovery_minute = bad.get("recovery_minute")
        self._refresh()
        self.server: ThreadingHTTPServer | None = None

    def _batch_instances(self, batch_id: str) -> list[Instance]:
        return [i for i in self.instances.values() if i.batch == batch_id]

    def minute_now(self) -> int:
        if self._minute_fn is not None:
            return int(self._minute_fn())
        return _minute_now(self.started)

    def dep_degraded(self, minute: int) -> bool:
        return any(w["lo"] <= minute < w["hi"] for w in self.spec.dep_windows)

    def dep_params(self, minute: int) -> tuple[float, float]:
        if self.dep_degraded(minute):
            return self.spec.dep_degraded_latency_ms, self.spec.dep_degraded_error_rate
        return self.spec.dep_latency_ms, self.spec.dep_error_rate

    def scope_at(self, minute: int) -> tuple[str, int]:
        ch = self.spec.sampling_scope_change
        if ch and minute >= ch["at_min"]:
            return ch["scope_after"], int(ch["count_after"])
        if ch:
            return ch["scope_before"], int(ch["count_before"])
        return "all", 100

    def _refresh(self) -> None:
        """Apply the deploy timeline for the current minute."""
        m = self.minute_now()
        for svc_name, svc in self.spec.services.items():
            for batch_id, steps in svc["batches"].items():
                chosen = steps[0]
                for s in steps:
                    if s["at_min"] <= m:
                        chosen = s
                for inst in self._batch_instances(batch_id):
                    inst.version = chosen["version"]
                    inst.config = dict(chosen["config"])

    # ---- deterministic randomness ---------------------------------------
    def _rng_for(self, *parts: object) -> random.Random:
        key = "|".join(str(p) for p in (self.spec.seed,) + parts)
        return random.Random(key)

    def _dep_rng(self, minute: int, part: str = "behaviour") -> random.Random:
        with self.lock:
            key = (minute, part)
            i = self._dep_seq.get(key, 0)
            self._dep_seq[key] = i + 1
        return self._rng_for("dep", part, minute, i)

    def _app_rngs(self, inst: "Instance", minute: int) -> tuple[random.Random, random.Random, random.Random]:
        """Latency/dependency, user-visibility and release-bug draws for one call.

        All three are derived from one per-minute index, so the behaviour of the
        i-th probe of an instance in a minute is stable across replays while the
        three concerns stay statistically independent.
        """
        with self.lock:
            key = (inst.id, minute)
            i = self._request_seq.get(key, 0)
            self._request_seq[key] = i + 1
        base = self._rng_for("app", inst.id, minute, i)
        return (random.Random(base.randrange(2**32)),
                random.Random(base.randrange(2**32)),
                random.Random(base.randrange(2**32)))

    # ---- behaviors -------------------------------------------------------
    def dep_call(self, rng: random.Random, minute: int) -> tuple[bool, float, int]:
        """Simulate one call to the shared dependency."""
        lat, err = self.dep_params(minute)
        jitter = rng.uniform(-0.15, 0.25) * lat
        latency = max(1.0, lat + jitter)
        ok = rng.random() >= err
        return ok, latency, (200 if ok else 503)

    def app_query(self, inst: Instance, rng: random.Random, minute: int,
                  ui_rng: random.Random | None = None,
                  app_rng: random.Random | None = None) -> tuple[bool, float, int, str | None]:
        """Serve one app request; it always goes through the shared dependency.

        ``rng`` drives latency jitter and the dependency's own error draw;
        ``ui_rng`` (if given) drives user-request failures downstream of the
        dependency; ``app_rng`` drives the release bug's 35% trigger. The
        dependency's error draw comes first so a failed call fails deterministically
        for ``ok`` before jitter hits ``rng``.
        """
        dep_ok, dep_lat, dep_status = self.dep_call(rng, minute)
        degraded = self.dep_degraded(minute)
        user_rng = ui_rng or rng
        bug_rng = app_rng or rng

        # config fault: timeout below degraded latency -> caller-side timeout
        if inst.timeout_active(minute) and degraded and not dep_ok:
            return False, float(inst.bad_timeout_ms), 504, "dependency timeout"
        if inst.timeout_active(minute) and degraded and dep_lat > inst.bad_timeout_ms:
            return False, float(inst.bad_timeout_ms), 504, "dependency timeout"

        if inst.release_bug and degraded and inst.bug_active(minute):
            # the regression turns shared flakiness into hard failures
            if not dep_ok or bug_rng.random() < 0.35:
                return False, dep_lat * 1.4, 500, "retry loop exhausted"
            return True, dep_lat * 1.4, 200, None

        if not dep_ok and degraded:
            return False, dep_lat, 502, "upstream unavailable"
        return True, dep_lat, 200, None


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # silence
        pass

    @property
    def cluster(self) -> Cluster:
        return self.server.cluster  # type: ignore[attr-defined]

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        cl = self.cluster
        minute = cl.minute_now()
        path = parsed.path
        if path == "/health":
            self._send(200, {"ok": True})
            return
        if path == "/dep/health":
            ok, lat, status = cl.dep_call(cl._dep_rng(minute, "health"), minute)
            time.sleep(min(lat, 200.0) / 1000.0 * cl.spec.sleep_scale)
            self._send(status, {"ok": ok, "latency_ms": lat, "minute": minute})
            return
        if path == "/dep/metrics":
            scope, count = cl.scope_at(minute)
            _, err = cl.dep_params(minute)
            self._send(200, {"scope": scope, "sample_count": count,
                             "error_rate": round(err, 3), "minute": minute})
            return
        if path == "/app/query":
            inst_id = qs.get("instance", [""])[0]
            inst = cl.instances.get(inst_id)
            if inst is None:
                self._send(404, {"ok": False, "error": "unknown instance"})
                return
            with cl.lock:
                cl._refresh()
            rngs = cl._app_rngs(inst, minute)
            ok, lat, status, err = cl.app_query(
                inst, rngs[0], minute, ui_rng=rngs[1], app_rng=rngs[2])
            # emulate the dependency's latency on the wire
            time.sleep(min(lat, 400.0) / 1000.0 * cl.spec.sleep_scale)
            payload = {"ok": ok, "status": status, "error": err,
                       "latency_ms": round(lat, 1), "minute": minute,
                       "instance": inst.id, "batch": inst.batch, "service": inst.service,
                       "version": inst.version, "config": inst.config,
                       "dep_degraded": cl.dep_degraded(minute)}
            self._send(status, payload)
            return
        if path == "/instances":
            self._send(200, {"instances": sorted(cl.instances)})
            return
        self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):  # noqa: N802
        self._send(405, {"ok": False, "error": "read-only cluster"})


class ClusterServer:
    def __init__(self, spec: ClusterSpec, host: str = "127.0.0.1", port: int = 0,
                 started: float | None = None, minute_fn=None) -> None:
        self.cluster = Cluster(spec, started=started, minute_fn=minute_fn)
        self.httpd = ThreadingHTTPServer((host, port), _Handler)
        self.httpd.cluster = self.cluster  # type: ignore[attr-defined]
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "ClusterServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def __enter__(self) -> "ClusterServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
