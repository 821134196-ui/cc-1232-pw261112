# Local release diagnosis toolkit

Two services are being rolled out in batches while a **shared dependency** fails
intermittently. This toolkit answers three questions from local evidence alone:

1. **Whose problem is it?** the shared dependency, one specific batch (release
   regression), or one specific batch's *config*?
2. **Does a metric jump mean a bad deploy?** (usually not: coverage changes,
   late alerts, or common-cause flakiness look exactly like regressions).
3. **When is there not enough evidence to act?** and what should be recorded
   while you wait?

It is stdlib-only Python 3.9+, with a real local HTTP cluster for the live run
and an injected-fault ground truth used only to *verify* the inference.

```
release_diag/
  model.py         release / batch / deploy-step / telemetry / ground-truth model
  config_diff.py   config flatten + diff + "footprint" classification per knob
  replay.py        time-cursor: what was observable at each diagnosis minute
  attribution.py   the decision engine (evidence -> conclusion + action)
  audit.py         decision ledger + naive "roll back the latest deploy" baseline
  fake_cluster.py  local HTTP cluster with injectable faults
  probe.py         real HTTP probe client
  live_demo.py     end-to-end live run: real bytes on a socket -> ledger
  scenarios.py     six synthetic replays built from injected truth
  cli.py           `python3 -m release_diag diagnose|ledger|truth|live`
tests/
  test_release_diag.py   30 tests (unittest; no third-party deps)
```

## Quick start

```bash
python3 -m release_diag diagnose                  # all six scenarios + summary
python3 -m release_diag diagnose S5-late-alert -v  # one scenario, full evidence
python3 -m release_diag ledger S5-late-alert       # every checkpoint, every rationale
python3 -m release_diag truth S3-config-regression # the injected ground truth
python3 -m release_diag live                       # real HTTP probe demo (~90s)
python3 -m unittest discover -s tests -v           # full test suite
```

## What the engine does

Every diagnosis is a three-step argument, in this order:

### 1. Is the shared dependency itself degraded?

Evidence: the dependency's own error/latency metrics **and** direct probes of it.
If degraded, all batches are expected to wobble together. This is a
**common cause**: rolling back a service cannot fix it.

### 2. After subtracting that common share, does any batch carry a *differential* excess?

The only batch-level evidence that counts is a batch being worse **than its
peers in the same minutes**:

- error rate vs. the median of the *other* batches;
- latency vs. the same median;
- probe failure rate vs. the same median.

Correlation in time is not evidence. §S6 is the trap: a deploy and a dependency
window coincide, all batches worsen equally, and the engine holds.

When the dependency is degraded the engine raises its required margin
(`dep_context_multiplier`), because flakiness inflates the noise floor: a
differential that would be decisive on a healthy dependency is
**insufficient evidence** when the dependency is on fire.

### 3. Is the evidence sufficient, and what kind of fault is it?

- **Failure-relevant config delta already in force** (timeout, endpoint, retry,
  pool — *not* sampling) with a footprint matching the metric that moved →
  `config_regression`, action `rollback_config`.
- **No such config delta** →
  `release_regression`, action `rollback` of the owning batch/version.
- **Coverage change on the batch that jumped**, with healthy probes →
  `sampling_scope`, action `hold`.
- **Probe-only suspicion**, thin coverage, or a raised-but-undelivered alert →
  `insufficient_evidence`, action `hold`.

Every diagnosis carries `ruled_out` entries: each batch considered and the
reason it was cleared. That is the record you need *after* an incident to
justify why nothing was rolled back.

## The four things this tool is built to get right

### Config diff and per-batch version identification

`config_diff` flattens both the baseline config and each deploy step and records
the **delta's footprint**: which metric a changed knob is allowed to move.

| knob | kind | expected footprint |
|---|---|---|
| `telemetry.sampling_scope`, `.sampler.*`, `.scrape.*` | `sampling_scope` | `sample_count` **only** |
| `dep.timeout_ms` | `timeout` | `error_rate`, `p99_latency_ms` |
| `dep.endpoint`, `.host`, `.dsn` | `endpoint` | `error_rate` |
| `pool.max_conn` | `capacity` | `p99_latency_ms` |

A sampling-scope change is therefore never allowed to explain an error-rate
jump. A `timeout` change is — and it yields a **config** rollback, not a code
rollback (S3 vs. S2: identical symptoms, different remedy).

Version identification per batch comes from the **HTTP response body**, not the
probe's assumption; `live` prints the version timeline per batch
(`v1.0 (0->38), v1.2 (40->84)`).

Deltas are gated on `introduced_at_min <= at_min`: a config change that ships
*after* the incident cannot be used to explain it (that would be future
information leaking into a retrospective diagnosis).

### Late alerts replayed honestly

An alert raised at minute `r` is delivered at `r + lag`. At any diagnosis
minute before delivery it is **pending**: `Replay.pending_alerts()` reports it,
and the diagnosis says

> `n alert(s) raised but not yet delivered; the signal is late, not absent`

A pending alert also forbids a `healthy` verdict — late is not the same as
absent. Acting does **not** wait for the alert: in S5 the engine rolls back A2
at minute 52 on probe+metric evidence, eight minutes before the alert arrives,
and records that the action never depended on it.

### Sampling-scope changes

`Replay.coverage()` tracks how many samples a window actually contains and flags
a window whose scope changed inside it. When a batch's metric jumps but its
**direct probes are healthy**, the engine attributes the jump to coverage:

> `B2: metrics exceed peers by +0.138 but direct probes fail 0.29 (no worse
> than peers) and its sampling scope changed -> coverage artifact, not a
> regression`

S4 is the canonical case, and the naive policy never fires there because the
fleet-wide average is unchanged.

### Injected fault sources verify the inference

Each scenario carries a `GroundTruth` (fault kind, affected batches, active
windows, whether it is gated on the dependency). The engine **never receives**
it. `audit.py` compares the conclusion to it per checkpoint and classifies:

`correct_action`, `wrong_rollback`, `missed`, `held_insufficient`, `held_correct`.

The live run's cluster spec is written from the same truth but the probes are
real HTTP; version, failure status, and latency all come back over the wire.

## The comparison the task asks for

Against **"metrics got worse → roll back the latest deploy"**:

| | engine | naive "roll back latest deploy" |
|---|---|---|
| checkpoints audited | 36 | — |
| wrong rollbacks | **0** | **10** |
| missed active faults | **0** | — |
| late-alert checkpoints handled | 8 | ignored |

The naive policy's ten wrong rollbacks fall into the three categories this tool
records rather than guesses:

- **wrong rollback** — rolls back an innocent batch because it was newest, while
  every batch degrades together (S1, S2, S3, S5, S6);
- **late alert** — acts or holds on aggregate numbers whose context arrives
  minutes later (S5's alert is 16 minutes late);
- **insufficient evidence** — holds, but logs what it ruled out and why, so the
  hold is auditable instead of silent (S4 at minute 40, S5 at minute 46).

## Scenarios

| id | injected truth | what the engine must conclude |
|---|---|---|
| S1 | shared dependency flaps in two windows, no batch fault | `shared_dependency` / hold in every window |
| S2 | A2 v1.2 release regression, gated on the dependency | `release_regression` / rollback A2 |
| S3 | B2 lowered dependency timeout to 250 ms | `config_regression` / rollback the config, not code |
| S4 | no fault; B2 widened sampling scope at 38 | `sampling_scope` / hold |
| S5 | A2 v1.2 real regression; alert 16 min late | hold at 46, act at 52 without the alert |
| S6 | dependency window coincides with B2 rollout | `shared_dependency` / hold, never blame B2 |

The engine produces **0 wrong rollbacks and 0 missed faults** across all six;
the naive policy produces **10 wrong rollbacks**.

## Limits (stated on purpose)

- Thresholds (`Thresholds`) are absolute units of the environment. The live
  cluster emulates ~150 ms degraded latency while the synthetic replays emulate
  620 ms, so `live_demo.live_thresholds()` calibrates for the live scale. A real
  deployment would calibrate against its historical baselines.
- The peer baseline is the median across the release's batches. With fewer than
  four batches the median is noisy; the engine falls back to `insufficient_evidence`
  rather than guessing.
- A pending alert is treated as *not evidence*, only as a reason not to call the
  fleet healthy. The engine is designed to act on probes and metrics, so a late
  alert cannot delay a correct rollback.
- The live cluster's randomness is derived from `(seed, minute, instance,
  per-minute counter)`, so a run is reproducible independent of thread
  scheduling; the emulated latency's wall-clock sleep is scaled down, but the
  reported latency values are the real ones.
