"""Process a CSV batch through one warm hybrid controller."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import (
    HybridAffordanceIntegrator,
    SensorUnavailable,
    build_hybrid_sensor_suite,
)
from resilient_cua.batch_invoice import (
    InvoiceBatchInputError,
    InvoiceBatchItem,
    InvoiceBatchProcessor,
    load_invoice_csv,
)
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.invoice_planner import InvoicePlanner
from resilient_cua.invoice_workflow import (
    make_invoice_environment,
    unsupported_bootstrap_drifts,
)
from resilient_cua.planning import Plan
from resilient_cua.reasoning import OpenAIVisionReasoner
from resilient_cua.world_model import StructuralMediator


class BatchConsoleObserver:
    def __init__(self, item: InvoiceBatchItem) -> None:
        self.item = item

    def plan_created(self, revision: int, plan: Plan) -> None:
        steps = " -> ".join(step.step_id for step in plan.steps) or "complete"
        print(f"  plan {revision}: {steps}", flush=True)

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        state = "verified" if trace.accepted else "not verified"
        anchor = (
            f"anchor=v{trace.anchor_version}"
            if trace.anchor_version is not None
            else "anchor=unchanged"
        )
        print(
            f"    {trace.plan_step_id}: {trace.path}, {state}, "
            f"grounding={trace.action.rationale or 'n/a'}, {anchor}",
            flush=True,
        )


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Process a validated CSV invoice batch with one warm CUA."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "demos" / "sample_invoices.csv",
    )
    parser.add_argument("--drift", default="relocation,style")
    parser.add_argument("--intensity", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vary-seed", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--settle-ms",
        type=int,
        default=0,
        help="Optional fixed browser delay; ActionMonitor handles normal settling.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6"),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use structural bootstrap and make no API calls.",
    )
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="Ablation: bypass screenshot UI-object detection and OCR.",
    )
    parser.add_argument(
        "--ui-detector",
        choices=("edge", "omniparser"),
        default=os.getenv("RESILIENT_CUA_UI_DETECTOR", "edge"),
        help="Screenshot UI-object detector used during cold/uncertain perception.",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=("rapidocr", "tesseract"),
        default=os.getenv("RESILIENT_CUA_OCR_BACKEND", "rapidocr"),
        help="Screenshot OCR used during cold/uncertain perception.",
    )
    parser.add_argument(
        "--omniparser-endpoint",
        default=os.getenv("RESILIENT_CUA_OMNIPARSER_ENDPOINT", ""),
        help="Gradio endpoint used only with --ui-detector omniparser.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop instead of recording and continuing after a row-level exception.",
    )
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    unsupported = unsupported_bootstrap_drifts(args.drift)
    if args.settle_ms < 0:
        parser.error("--settle-ms must be non-negative")
    if args.offline and unsupported:
        parser.error(
            "offline mode cannot recover these drift modes: "
            + ", ".join(sorted(unsupported))
        )

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    if not args.offline and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is missing; add it to .env or use --offline")
    try:
        items = load_invoice_csv(args.input)
    except InvoiceBatchInputError as exc:
        parser.error(str(exc))

    reasoner = None if args.offline else OpenAIVisionReasoner(model=args.model)
    threshold = args.threshold
    if threshold is None:
        threshold = 0.25 if args.offline else 0.72
    try:
        perception_sensors = build_hybrid_sensor_suite(
            structural_only=args.structural_only,
            ui_detector=args.ui_detector,
            ocr_backend=args.ocr_backend,
            omniparser_endpoint=args.omniparser_endpoint,
        )
    except (SensorUnavailable, ValueError) as exc:
        parser.error(str(exc))
    paper_faithful_anchors = not args.offline and not args.structural_only
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=threshold,
            require_visual_anchor_for_fast_path=paper_faithful_anchors,
        ),
        reasoner=reasoner,
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                perception_sensors,
                parallel=True,
                # Static structural-only is an explicit ablation. Normal runs
                # use ExecutionCoordinator's cold/full -> warm/cheap schedule.
                prefer_structural_fast_path=args.structural_only,
            )
        ),
    )
    coordinator = ExecutionCoordinator(InvoicePlanner(), controller)
    processor = InvoiceBatchProcessor(
        coordinator,
        continue_on_error=not args.fail_fast,
    )
    environment = make_invoice_environment(
        root / "demos" / "invoice_app.html",
        drift=args.drift,
        intensity=args.intensity,
        headless=args.headless,
        action_settle_ms=args.settle_ms,
    )

    print(f"Batch: {args.input.resolve()}")
    print(f"Invoices: {len(items)}")
    print(f"Drift: {args.drift}")
    print(f"Threshold tau: {threshold:.2f}")
    print(
        "Reflex eligibility: ",
        "verified visual anchor required"
        if paper_faithful_anchors
        else "structural bootstrap ablation",
        sep="",
    )
    print(
        "Perception sensors: "
        + " + ".join(sensor.name for sensor in perception_sensors)
        + (" (ablation)" if args.structural_only else " (adaptive)")
    )
    print(
        "Mode:",
        "offline structural bootstrap" if args.offline else "OpenAI recovery",
    )

    try:
        result = processor.process(
            environment,
            items,
            seed=args.seed,
            vary_seed=args.vary_seed,
            observer_factory=lambda item: BatchConsoleObserver(item),
        )
    finally:
        environment.close()

    print("\n--- Batch summary ---")
    for entry in result.entries:
        status = "SUCCESS" if entry.success else "FAILED"
        detail = f" | {entry.error}" if entry.error else ""
        print(
            f"{entry.item.position}. {entry.item.invoice_number}: {status} "
            f"({entry.wall_clock_ms:.0f} ms){detail}"
        )
        if entry.execution and entry.execution.loop_metrics:
            loops = entry.execution.loop_metrics
            print(
                "   loops: "
                f"reflex={loops.reflex_cycles}, "
                f"structural={loops.structural_updates}, "
                f"supervisor={loops.supervisor_jobs}, "
                f"parallel-perception={'yes' if loops.parallel_perception else 'no'}"
            )
    print(f"Succeeded: {result.succeeded}/{result.total}")
    print(f"Failed: {result.failed}/{result.total}")
    print(f"Total wall-clock time: {result.wall_clock_ms:.0f} ms")
    if isinstance(reasoner, OpenAIVisionReasoner):
        print(
            f"VLM recovery calls: {reasoner.calls} "
            f"(input tokens={reasoner.input_tokens}, output tokens={reasoner.output_tokens})"
        )
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
