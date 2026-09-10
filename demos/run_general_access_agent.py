"""Run an instruction-only general planner in the controlled Access fixture."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from resilient_cua.access_drift import AccessDriftConfig
from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import HybridAffordanceIntegrator
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.general_planner import (
    GeneralPlannerConfig,
    GeneralPlanningError,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
)
from resilient_cua.northwind_order import (
    NorthwindOrderEnvironment,
    NorthwindOrderEvaluator,
)
from resilient_cua.planning import Plan
from resilient_cua.reasoning import OpenAIVisionReasoner
from resilient_cua.world_model import StructuralMediator


DEFAULT_INSTRUCTION = (
    "Create a Northwind order for customer ALFKI, handled by employee 1, "
    "shipped with shipper 1, containing 5 units of product 1 at 18 per unit."
)
DEFAULT_EXPECTED = {
    "CustomerID": "ALFKI",
    "EmployeeID": "1",
    "ShipVia": "1",
    "ProductID": "1",
    "UnitPrice": "18",
    "Quantity": "5",
}


class ConsoleObserver:
    def plan_created(self, revision: int, plan: Plan) -> None:
        print(f"Plan {revision} ({plan.planner_name}):", flush=True)
        for index, step in enumerate(plan.steps, start=1):
            contexts = " > ".join(
                context.display_name for context in step.target.contexts
            )
            location = f" within {contexts}" if contexts else ""
            print(
                f"  {index}. {step.action.value} {step.target.display_name!r}"
                f"{location} [anchor={step.target.anchor_key}]",
                flush=True,
            )

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        print(
            f"  {trace.plan_step_id}: grounding={trace.semantic_grounding_source} "
            f"evidence={trace.semantic_grounding_evidence!r}, "
            f"confidence={trace.confidence:.3f}, "
            f"preconditions={trace.preconditions_satisfied}, path={trace.path}, "
            f"delivered={trace.command_delivered}, "
            f"visual={trace.visual_response_observed}, "
            f"semantic={trace.semantic_effect_observed}, "
            f"failure={trace.failure_category}, "
            f"accepted={trace.accepted}, anchor={trace.anchor_version}",
            flush=True,
        )


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Give a general planner only an instruction and an unknown Access UI."
        )
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--database", type=Path, default=root / "demos" / "Northwind.MDB")
    parser.add_argument("--working-copy", type=Path)
    parser.add_argument("--model", default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6"))
    parser.add_argument("--planner-model", default=os.getenv("RESILIENT_CUA_PLANNER_MODEL"))
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--settle-ms", type=int, default=100)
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
        "--expected-order-json",
        default=json.dumps(DEFAULT_EXPECTED),
        help=(
            "Private benchmark oracle values. They are never passed to the agent, "
            "planner, environment observations, or action monitor."
        ),
    )
    parser.add_argument(
        "--expose-control-identity",
        action="store_true",
        help="Ablation: reveal Access control names and automation IDs.",
    )
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="Ablation: disable screenshot-based UI-object detection.",
    )
    return parser


def _expected_order(payload: str) -> dict[str, str]:
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--expected-order-json is invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit("--expected-order-json must be a JSON object")
    return {str(key): str(value) for key, value in parsed.items()}


def main() -> int:
    args = _parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing; add it to .env")
    try:
        drift = AccessDriftConfig.parse(
            args.drift,
            seed=args.drift_seed,
            intensity=args.drift_intensity,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    # This is the complete agent input. The benchmark oracle below is kept out
    # of both the Goal and the Environment observation stream.
    goal = NaturalLanguageGoalInterpreter().interpret(args.instruction)
    planner = OpenAIGeneralPlanner(
        model=args.planner_model or args.model,
        config=GeneralPlannerConfig(validation_retries=2),
    )
    controller = HierarchicalHybridAgent(
        AgentConfig(confidence_threshold=args.threshold, max_steps=40),
        reasoner=OpenAIVisionReasoner(model=args.model),
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                prefer_structural_fast_path=args.structural_only
            )
        ),
    )
    environment = NorthwindOrderEnvironment(
        args.database,
        request=None,
        working_database=args.working_copy,
        action_settle_ms=args.settle_ms,
        mask_control_identity=not args.expose_control_identity,
        expose_database_state=False,
        drift=drift,
    )
    expected = _expected_order(args.expected_order_json)

    print("Agent instruction:", goal.instruction)
    print("Agent goal parameters:", dict(goal.parameters))
    print("Agent-visible database oracle: disabled")
    print("Application-specific planner: disabled")
    print("Planner: general whole-plan planner")
    print(
        "Access drift: "
        + (" + ".join(drift.names) if drift.enabled else "none")
        + f" (seed={drift.seed}, intensity={drift.intensity})"
    )
    print(
        "Interface identity: "
        + ("exposed (ablation)" if args.expose_control_identity else "masked")
    )

    try:
        result = ExecutionCoordinator(planner, controller).run(
            environment,
            goal,
            observer=ConsoleObserver(),
        )
        durable_state = dict(environment.order_state())
        oracle = NorthwindOrderEvaluator().evaluate(durable_state, expected)
        print("Agent scene-graph result:", "SUCCESS" if result.success else "FAILED")
        print("Durable database state:", durable_state)
        print("Private benchmark oracle:", "PASS" if oracle.success else "FAIL")
        if oracle.mismatches:
            print("Oracle mismatches:", dict(oracle.mismatches))
        print(f"Planner calls: {planner.calls}")
        print(f"Vision recovery calls: {controller.reasoner.calls}")
        return 0 if result.success and oracle.success else 1
    except GeneralPlanningError as exc:
        print(f"Planning stopped safely: {exc}")
        return 2
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
