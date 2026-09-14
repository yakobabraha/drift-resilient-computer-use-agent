"""Run one resilient CUA task in the real Microsoft Access desktop app."""

from __future__ import annotations

import argparse
from pathlib import Path

from resilient_cua.access_environment import (
    NorthwindCustomerEnvironment,
    NorthwindCustomerPlanner,
)
from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import HybridAffordanceIntegrator
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.planning import Plan
from resilient_cua.world_model import StructuralMediator


class ConsoleObserver:
    def plan_created(self, revision: int, plan: Plan) -> None:
        steps = " -> ".join(step.step_id for step in plan.steps) or "complete"
        print(f"Plan {revision}: {steps}", flush=True)

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        print(
            f"  {trace.plan_step_id}: path={trace.path}, "
            f"point={trace.action.point}, observed={trace.action.observed_target!r}, "
            f"grounding={trace.action.rationale!r}, "
            f"command={trace.command_delivered}, visual={trace.visual_response_observed}, "
            f"database-postcondition={trace.semantic_effect_observed}, "
            f"accepted={trace.accepted}, anchor={trace.anchor_version}",
            flush=True,
        )


def _default_database(root: Path) -> Path | None:
    candidates = (
        root / "demos" / "northwind" / "sample_northwind.accdb",
        root.parent
        / "private-upstream"
        / "ufo"
        / "agents"
        / "planning"
        / "access"
        / "sample_data"
        / "sample_northwind.accdb",
    )
    return next((item for item in candidates if item.is_file()), None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Update one customer city in a disposable Access/Northwind copy."
    )
    parser.add_argument("--database", type=Path)
    parser.add_argument("--working-copy", type=Path)
    parser.add_argument("--customer", default="Alice Johnson")
    parser.add_argument("--city", default="Munich")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--settle-ms", type=int, default=400)
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    database = args.database or _default_database(root)
    if database is None:
        raise SystemExit(
            "Northwind database not found. Pass --database path\\to\\sample_northwind.accdb"
        )

    planner = NorthwindCustomerPlanner()
    goal = planner.goal(args.customer, args.city)
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=args.threshold,
            require_visual_anchor_for_fast_path=False,
            max_steps=6,
        ),
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                prefer_structural_fast_path=True
            )
        ),
    )
    coordinator = ExecutionCoordinator(planner, controller)
    environment = NorthwindCustomerEnvironment(
        database,
        customer_name=args.customer,
        target_city=args.city,
        working_database=args.working_copy,
        action_settle_ms=args.settle_ms,
    )

    print(f"Source database (read-only): {Path(database).resolve()}")
    print(f"Customer: {args.customer}")
    print(f"Requested city: {args.city}")
    try:
        result = coordinator.run(
            environment,
            goal,
            observer=ConsoleObserver(),
        )
        final_state = environment.customer_state()
        print(f"Working copy: {environment.working_database}")
        print(f"Final database state: {dict(final_state or {})}")
        print(f"Result: {'SUCCESS' if result.success else 'FAILED'}")
        return 0 if result.success else 1
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
