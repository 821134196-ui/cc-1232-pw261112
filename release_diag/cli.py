"""Command-line entry point for the release diagnosis toolkit.

    python3 -m release_diag diagnose               # all synthetic scenarios
    python3 -m release_diag diagnose S5-late-alert --verbose
    python3 -m release_diag ledger S1-shared-dependency
    python3 -m release_diag live                   # real HTTP probe demo
    python3 -m release_diag truth S3-config-regression
"""

from __future__ import annotations

import argparse
import json
import sys

from .audit import audit_scenario
from .scenarios import scenarios, scenario_by_id


def _fmt_ratio(name: str, value: float) -> str:
    return f"{value:.3f}"


def _print_scenario_header(sc) -> None:
    print(f"\n=== {sc.id} ===")
    print(f"title:   {sc.title}")
    print(f"story:   {sc.description}")
    print(f"faults:  {sc.truth.as_dict()['faults'] if sc.truth.faults else 'none'}")
    if sc.truth.sampling_change:
        c = sc.truth.sampling_change
        print(f"sampling: {c.batch} at minute {c.minute}: "
              f"{c.old_scope} -> {c.new_scope} ({c.note})")
    else:
        print("sampling: no scope change")


def _print_ledger(result, verbose: bool) -> None:
    print(f"--- attribution ledger ({len(result.entries)} checkpoints) ---")
    for e in result.entries:
        marker = {"correct_action": "ACT ", "wrong_rollback": "WRONG",
                  "missed": "MISS", "held_insufficient": "HOLD?",
                  "held_correct": "HOLD "}[e.outcome]
        print(f"  t={e.at_min:>2} {marker}  {e.engine.conclusion:<20} "
              f"conf={e.engine.confidence:.2f}  {e.engine.action}")
        print(f"             {e.detail}")
        if e.engine.alerts_pending:
            print(f"             pending (late) alerts: {e.engine.alerts_pending}")
        if verbose:
            for r in e.engine.rationale:
                print(f"             · {r}")
            for ev in e.engine.evidence:
                print(f"             evidence {ev.batch}: excess=+{ev.excess:.3f} "
                      f"probes={ev.probe_count} fail="
                      f"{'n/a' if ev.probe_fail_rate is None else f'{ev.probe_fail_rate:.2f}'}")
            for ro in e.engine.ruled_out:
                print(f"             ruled out {ro.batch}: {ro.reason}")


def _print_naive(result) -> None:
    print(f"--- naive 'roll back the latest deploy' policy ---")
    if not result.naive:
        print("  (no action taken)")
    truth_batches = result.scenario.truth.fault_batches()
    for a in result.naive:
        verdict = "WRONG ROLLBACK" if a.batch not in truth_batches else "ok"
        print(f"  t={a.at_min:>2} rollback {a.batch}  [{verdict}]  ({a.reason})")
    print(f"  wrong rollbacks: {len(result.naive_wrong_rollbacks())}"
          f" / {len(result.naive)}")


def _summary_line(result) -> str:
    s = result.summary()
    return (f"{s['scenario']:<24} ok={s['correct_action']} "
            f"wrong={s['wrong_rollback']} missed={s['missed']} "
            f"held_thin={s['held_insufficient']} held_ok={s['held_correct']} "
            f"late_alert_cp={s['late_alert_checkpoints']} | "
            f"naive={s['naive_actions']} naive_wrong={s['naive_wrong_rollbacks']}")


def cmd_diagnose(args: argparse.Namespace) -> int:
    if args.scenario:
        targets = [scenario_by_id(args.scenario)]
    else:
        targets = scenarios()
    results = [audit_scenario(sc) for sc in targets]
    for result in results:
        _print_scenario_header(result.scenario)
        _print_ledger(result, args.verbose)
        _print_naive(result)
    print("\n--- summary ---")
    for result in results:
        print("  " + _summary_line(result))
    total_engine_wrong = sum(r.count("wrong_rollback") for r in results)
    total_naive_wrong = sum(len(r.naive_wrong_rollbacks()) for r in results)
    print(f"\nengine wrong rollbacks: {total_engine_wrong}")
    print(f"naive  wrong rollbacks: {total_naive_wrong}")
    return 0


def cmd_ledger(args: argparse.Namespace) -> int:
    sc = scenario_by_id(args.scenario)
    result = audit_scenario(sc)
    _print_scenario_header(sc)
    _print_ledger(result, verbose=True)
    _print_naive(result)
    if args.json:
        print(json.dumps([e.as_dict() for e in result.entries], indent=2))
    return 0


def cmd_truth(args: argparse.Namespace) -> int:
    sc = scenario_by_id(args.scenario)
    print(json.dumps(sc.truth.as_dict(), indent=2))
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    from .live_demo import live_report
    report = live_report()
    print("=== live HTTP run ===")
    print(f"minutes:        {report['minutes'][0]}..{report['minutes'][-1]} "
          f"({len(report['minutes'])} probe minutes)")
    print(f"probes:         {report['probe_count']} "
          f"({report['probes_ok']} ok)")
    print("versions identified from probe responses:")
    for batch, info in report["versions"].items():
        span = ", ".join(f"{v} ({a}->{b})" for v, (a, b) in
                         _pairs(info["version_timeline"]))
        print(f"  {batch} ({info['service']}, {info['instances']}): {span}")
    print("\nledger (no alert feed in a live run; evidence only):")
    for d in report["diagnoses"]:
        print(f"  t={d['at_min']:>2} {d['conclusion']:<20} "
              f"conf={d['confidence']:.2f} {d['action']:<15} "
              f"owning={d['owning_batches'] or '-'} dep={d['dependency_degraded']}")
        if d["config_path"]:
            print(f"             config: {d['config_path']}")
    print("\ninjected truth (for verification only):")
    print(json.dumps(report["truth"], indent=2))
    return 0


def _pairs(timeline: dict[str, dict[str, int]]):
    for ver, span in timeline.items():
        yield ver, (span["from"], span["to"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="release_diag",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("diagnose", help="replay synthetic scenarios and audit the inference")
    d.add_argument("scenario", nargs="?", help="scenario id; omit for all")
    d.add_argument("-v", "--verbose", action="store_true")
    d.set_defaults(func=cmd_diagnose)

    l = sub.add_parser("ledger", help="full decision ledger for one scenario")
    l.add_argument("scenario")
    l.add_argument("--json", action="store_true")
    l.set_defaults(func=cmd_ledger)

    t = sub.add_parser("truth", help="print a scenario's injected ground truth")
    t.add_argument("scenario")
    t.set_defaults(func=cmd_truth)

    live = sub.add_parser("live", help="probe a local fake cluster over real HTTP")
    live.set_defaults(func=cmd_live)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
