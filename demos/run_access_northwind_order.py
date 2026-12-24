"""Create a real order in a disposable copy of a user-supplied Northwind database."""

from __future__ import annotations

import argparse
from pathlib import Path

from resilient_cua.access_drift import AccessDriftConfig
from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import HybridAffordanceIntegrator
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.northwind_order import (
    NorthwindOrderEnvironment,
    NorthwindOrderPlanner,
    NorthwindOrderRequest,
)
from resilient_cua.planning import Plan
from resilient_cua.reasoning import OpenAIVisionReasoner
from resilient_cua.world_model import StructuralMediator


class ConsoleObserver:
    def plan_created(self, revision: int, plan: Plan) -> None:
        steps = " -> ".join(step.step_id for step in plan.steps) or "complete"
        print(f"Plan {revision}: {steps}", flush=True)

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        print(
            f"  {trace.plan_step_id}: grounded={trace.semantic_grounding_source}"
            f"({trace.semantic_grounding_evidence!r}, "
            f"{trace.semantic_grounding_confidence:.2f}), path={trace.path}, "
            f"fused={trace.confidence:.3f}, "
            f"anchor-confidence={trace.visual_anchor_confidence:.3f}, "
            f"grounding-path={trace.grounding_reason}, "
            f"point={trace.action.point}, "
            f"command={trace.command_delivered}, visual={trace.visual_response_observed}, "
            f"semantic={trace.semantic_effect_observed}, accepted={trace.accepted}, "
            f"anchor={trace.anchor_version}",
            flush=True,
        )


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Create one verified Northwind order.")
    parser.add_argument("--database", type=Path, required=True, help="Path to your own compatible Northwind database")
    parser.add_argument("--working-copy", type=Path)
    parser.add_argument("--customer-id", default="ALFKI")
    parser.add_argument("--employee-id", default="1")
    parser.add_argument("--shipper-id", default="1")
    parser.add_argument("--product-id", default="1")
    parser.add_argument("--quantity", default="5")
    parser.add_argument("--unit-price", default="18")
    parser.add_argument("--settle-ms", type=int, default=400)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
        help="Minimum cached visual-anchor confidence required by the reflex path.",
    )
    parser.add_argument(
        "--drift",
        default="none",
        help=(
            "Comma-separated Access drift: relocation, label, column-reorder, "
            "extra-row, resize, or all."
        ),
    )
    parser.add_argument("--drift-seed", type=int, default=17)
    parser.add_argument("--drift-intensity", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="Disable visual UI-object detection for an ablation run.",
    )
    parser.add_argument(
        "--expose-control-identity",
        action="store_true",
        help="Expose Access control names instead of the unknown-interface benchmark mode.",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="OpenAI vision model used only for ambiguous or failed grounding.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        drift = AccessDriftConfig.parse(
            args.drift,
            seed=args.drift_seed,
            intensity=args.drift_intensity,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    request = NorthwindOrderRequest(
        customer_id=args.customer_id,
        employee_id=args.employee_id,
        shipper_id=args.shipper_id,
        product_id=args.product_id,
        quantity=args.quantity,
        unit_price=args.unit_price,
        customer_name="Alfreds Futterkiste" if args.customer_id == "ALFKI" else "",
        employee_name="Nancy Davolio" if args.employee_id == "1" else "",
        shipper_name="Speedy Express" if args.shipper_id == "1" else "",
        product_name="Chai" if args.product_id == "1" else "",
    )
    planner = NorthwindOrderPlanner()
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=args.threshold,
            require_visual_anchor_for_fast_path=True,
            max_steps=30,
        ),
        reasoner=OpenAIVisionReasoner(model=args.vlm_model),
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                prefer_structural_fast_path=args.structural_only
            )
        ),
    )
    environment = NorthwindOrderEnvironment(
        args.database,
        request=request,
        working_database=args.working_copy,
        action_settle_ms=args.settle_ms,
        mask_control_identity=not args.expose_control_identity,
        expose_database_state=True,
        drift=drift,
    )
    print(f"Source database (never modified): {args.database.resolve()}")
    print(f"Goal: {planner.goal(request).instruction}")
    print(f"Recovery reasoner: OpenAI vision ({controller.reasoner.model})")
    print(
        f"Reflex policy: cached visual anchor confidence >= {args.threshold:.2f}"
    )
    print(
        "Access drift: "
        + (" + ".join(drift.names) if drift.enabled else "none")
        + f" (seed={drift.seed}, intensity={drift.intensity})"
    )
    print(
        "Perception: "
        + ("UI Automation only" if args.structural_only else "UIA + visual UI objects")
    )
    print(
        "Interface knowledge: "
        + (
            "Access control identities exposed"
            if args.expose_control_identity
            else "unknown-interface mode (control identities masked)"
        )
    )
    try:
        result = ExecutionCoordinator(planner, controller).run(
            environment,
            planner.goal(request),
            observer=ConsoleObserver(),
        )
        print(f"Working copy: {environment.working_database}")
        print(f"Verified database state: {dict(environment.order_state())}")
        print(f"Result: {'SUCCESS' if result.success else 'FAILED'}")
        return 0 if result.success else 1
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
