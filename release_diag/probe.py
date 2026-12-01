"""Real-HTTP probe client.

Probes a batch's instances and the shared dependency over the network and turns
responses into ``ProbeObservation`` records. Labels come from the *response*,
so a probe cannot accidentally attribute a failure to the wrong batch. Failures
are recorded, never raised: the point is evidence.

The observation also records the clock (``observed_at``) -- the minute the
client believes it is -- separately from the request/response timing, because
the two can disagree when the cluster's clock is authoritatively set by the
harness.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .model import ProbeObservation


@dataclass
class ProbeResult:
    ok: bool
    status: int | None
    latency_ms: float
    body: dict[str, Any] | None
    error: str | None


class ProbeClient:
    def __init__(self, base_url: str, timeout_s: float = 2.5,
                 clock=None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._clock = clock or (lambda: 0)

    def _get(self, path: str) -> ProbeResult:
        url = f"{self.base_url}{path}"
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                raw = resp.read()
                latency = (time.monotonic() - t0) * 1000.0
                try:
                    body = json.loads(raw.decode())
                except Exception:
                    body = {"raw": raw.decode(errors="replace")}
                return ProbeResult(resp.status < 400, resp.status, latency, body, None)
        except urllib.error.HTTPError as exc:
            latency = (time.monotonic() - t0) * 1000.0
            try:
                raw = exc.read().decode()
                body = json.loads(raw)
            except Exception:
                body = None
            err = (body or {}).get("error") if body else str(exc)
            return ProbeResult(False, exc.code, latency, body, err)
        except Exception as exc:  # refused / timed out / reset
            return ProbeResult(False, None, (time.monotonic() - t0) * 1000.0, None, str(exc))

    def probe_instance(self, instance: str, batch: str, service: str,
                       minute: int | None = None) -> ProbeObservation:
        if minute is None:
            minute = int(self._clock())
        res = self._get(f"/app/query?instance={instance}")
        body = res.body or {}
        return ProbeObservation(
            minute=minute,
            instance=str(body.get("instance", instance)),
            batch=str(body.get("batch", batch)),
            service=str(body.get("service", service)),
            ok=res.ok,
            latency_ms=round(res.latency_ms, 1),
            status=res.status,
            version=body.get("version") if body else None,
            error=res.error if not res.ok else None,
            body=json.dumps(body) if body else None,
        )

    def probe_dependency(self, minute: int | None = None) -> ProbeObservation:
        if minute is None:
            minute = int(self._clock())
        res = self._get("/dep/health")
        body = res.body or {}
        return ProbeObservation(
            minute=minute,
            instance="shared-dependency",
            batch="shared-dependency",
            service="dependency",
            ok=res.ok,
            latency_ms=round(res.latency_ms, 1),
            status=res.status,
            version=None,
            error=res.error if not res.ok else None,
            body=json.dumps(body) if body else None,
        )

    def probe_all(self, instances: dict[str, tuple[str, str]],
                  minute: int | None = None) -> list[ProbeObservation]:
        """``instances`` maps instance id -> (batch, service)."""
        out = [self.probe_instance(iid, batch, service, minute)
               for iid, (batch, service) in instances.items()]
        out.append(self.probe_dependency(minute))
        return out
