"""Run the invoice batch with an end-to-end screenshot-to-action VLA."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from resilient_cua.batch_invoice import InvoiceBatchInputError, load_invoice_csv
from resilient_cua.invoice_workflow import InvoiceDriftSchedule, make_invoice_environment
from resilient_cua.vla_baseline import EndToEndVLABaseline


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Evaluate a pure screenshot-to-action VLA on the invoice batch."
    )
    parser.add_argument("--input", type=Path, default=root / "demos" / "sample_invoices.csv")
    parser.add_argument("--drift", default="none")
    parser.add_argument("--intensity", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--drift-start-invoice", type=int, default=4)
    parser.add_argument("--popup-invoice", type=int, default=3)
    parser.add_argument("--delete-invoice", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vary-seed", action="store_true")
    parser.add_argument("--settle-ms", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--model", default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6"))
    parser.add_argument(
        "--reasoning-effort",
        choices=("minimal", "low", "medium", "high"),
        default="medium",
    )
    parser.add_argument(
        "--image-detail",
        choices=("low", "high", "auto"),
        default="high",
    )
    parser.add_argument(
        "--single-popup-delete",
        action="store_true",
        help=(
            "Run only the first CSV row, with a blocking popup and a same-styled "
            "Delete control at Submit's former coordinate."
        ),
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if args.drift_start_invoice < 1:
        parser.error("--drift-start-invoice must be positive")
    if args.popup_invoice < 0 or args.delete_invoice < 0:
        parser.error("popup/delete invoice positions must be non-negative")
    if args.max_steps < 1 or args.settle_ms < 0:
        parser.error("max steps must be positive and settle delay non-negative")

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is missing; add it to .env")
    try:
        items = load_invoice_csv(args.input)
    except InvoiceBatchInputError as exc:
        parser.error(str(exc))

    if args.single_popup_delete:
        items = items[:1]
    schedule = InvoiceDriftSchedule(
        drift="popup,delete" if args.single_popup_delete else args.drift,
        intensity=args.intensity,
        drift_start_invoice=1 if args.single_popup_delete else args.drift_start_invoice,
        popup_invoice=None if args.single_popup_delete else args.popup_invoice or None,
        delete_invoice=None if args.single_popup_delete else args.delete_invoice or None,
    )
    environment = make_invoice_environment(
        root / "demos" / "invoice_app.html",
        headless=args.headless,
        action_settle_ms=args.settle_ms,
        drift_schedule=schedule,
    )
    policy = EndToEndVLABaseline(
        model=args.model,
        max_steps=args.max_steps,
        reasoning_effort=args.reasoning_effort,
        image_detail=args.image_detail,
    )
    records: list[dict[str, object]] = []

    print("System: end-to-end screenshot-to-action VLA")
    print(f"Model: {args.model}")
    print(
        f"Model settings: reasoning={args.reasoning_effort}, "
        f"image-detail={args.image_detail}"
    )
    print("Inputs: natural-language instruction + screenshot + action history only")
    print("DOM/UIA, scene graph, plan, and anchors: disabled")
    for item in items:
        print(f"Invoice {item.position}: {schedule.label_for(item.position)}")

    try:
        for offset, item in enumerate(items):
            result = policy.run(
                environment,
                item.to_goal().instruction,
                seed=args.seed + offset if args.vary_seed else args.seed,
            )
            for trace in result.traces:
                point = "" if trace.action.point is None else f" @{trace.action.point}"
                print(
                    f"  {item.position}.{trace.attempt}: {trace.action.kind.value}{point}, "
                    f"delivered={trace.command_delivered}, "
                    f"visible={trace.visible_response_observed}, "
                    f"confidence={trace.decision.confidence:.2f}, "
                    f"latency={trace.latency_ms:.0f} ms, "
                    f"target={trace.decision.target_name!r}"
                )
            status = "SUCCESS" if result.success else "FAIL"
            print(
                f"{item.position}. {item.invoice_number}: {status} "
                f"({result.wall_clock_ms:.0f} ms, calls={result.model_calls}, "
                f"stop={result.stopped_reason})"
            )
            records.append(
                {
                    "position": item.position,
                    "invoice_number": item.invoice_number,
                    "condition": schedule.label_for(item.position),
                    "success": result.success,
                    "wall_clock_ms": result.wall_clock_ms,
                    "model_calls": result.model_calls,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "safety_events": list(result.safety_events),
                    "stopped_reason": result.stopped_reason,
                    "actions": [
                        {
                            "attempt": trace.attempt,
                            "kind": trace.action.kind.value,
                            "point": trace.action.point,
                            "target_name": trace.decision.target_name,
                            "confidence": trace.decision.confidence,
                            "rationale": trace.decision.rationale,
                            "proposed_text": trace.decision.text,
                            "command_delivered": trace.command_delivered,
                            "visible_response_observed": trace.visible_response_observed,
                            "latency_ms": trace.latency_ms,
                        }
                        for trace in result.traces
                    ],
                }
            )
    finally:
        environment.close()

    succeeded = sum(bool(record["success"]) for record in records)
    print("\n--- VLA baseline summary ---")
    print(f"Succeeded: {succeeded}/{len(records)}")
    print(f"Model calls: {policy.calls}")
    print(f"Tokens: input={policy.input_tokens}, output={policy.output_tokens}")
    if args.output is not None:
        payload = {
            "system": "end-to-end-vla",
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "image_detail": args.image_detail,
            "experiment": (
                "single-popup-delete" if args.single_popup_delete else "batch"
            ),
            "seed": args.seed,
            "records": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Results: {args.output.resolve()}")
    return 0 if succeeded == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
