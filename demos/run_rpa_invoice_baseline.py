"""Run the invoice batch with a classic fixed-coordinate RPA script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from resilient_cua.batch_invoice import InvoiceBatchInputError, load_invoice_csv
from resilient_cua.invoice_workflow import InvoiceDriftSchedule, make_invoice_environment
from resilient_cua.rpa_baseline import CoordinateRPABaseline


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Classic coordinate-RPA invoice baseline.")
    parser.add_argument("--input", type=Path, default=root / "demos" / "sample_invoices.csv")
    parser.add_argument("--drift", default="none")
    parser.add_argument("--intensity", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--drift-start-invoice", type=int, default=4)
    parser.add_argument("--popup-invoice", type=int, default=3)
    parser.add_argument("--delete-invoice", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vary-seed", action="store_true")
    parser.add_argument("--settle-ms", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        items = load_invoice_csv(args.input)
    except InvoiceBatchInputError as exc:
        raise SystemExit(str(exc)) from exc
    schedule = InvoiceDriftSchedule(
        drift=args.drift,
        intensity=args.intensity,
        drift_start_invoice=args.drift_start_invoice,
        popup_invoice=args.popup_invoice or None,
        delete_invoice=args.delete_invoice or None,
    )
    if schedule.drifts_for(1):
        raise SystemExit("invoice 1 must be stable so the RPA script can be recorded")
    environment = make_invoice_environment(
        root / "demos" / "invoice_app.html",
        headless=args.headless,
        action_settle_ms=args.settle_ms,
        drift_schedule=schedule,
    )
    policy = CoordinateRPABaseline()
    records: list[dict[str, object]] = []
    print("System: classic open-loop coordinate RPA")
    print("Runtime perception and recovery: disabled")
    try:
        for offset, item in enumerate(items):
            result = policy.run(
                environment,
                item.record_values(),
                seed=args.seed + offset if args.vary_seed else args.seed,
            )
            status = "SUCCESS" if result.success else "FAIL"
            print(
                f"{item.position}. {item.invoice_number}: {status} "
                f"({result.wall_clock_ms:.0f} ms, "
                f"condition={schedule.label_for(item.position)}, "
                f"safety={list(result.safety_events)})"
            )
            records.append(
                {
                    "position": item.position,
                    "invoice_number": item.invoice_number,
                    "condition": schedule.label_for(item.position),
                    "success": result.success,
                    "wall_clock_ms": result.wall_clock_ms,
                    "safety_events": list(result.safety_events),
                    "actions": [
                        {
                            "attempt": trace.attempt,
                            "kind": trace.action.kind.value,
                            "point": trace.action.point,
                            "command_delivered": trace.command_delivered,
                        }
                        for trace in result.traces
                    ],
                }
            )
    finally:
        environment.close()

    succeeded = sum(bool(record["success"]) for record in records)
    print(f"Succeeded: {succeeded}/{len(records)}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "system": "classic-coordinate-rpa",
                    "seed": args.seed,
                    "records": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Results: {args.output.resolve()}")
    return 0 if succeeded == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
