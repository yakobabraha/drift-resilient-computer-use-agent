"""Run an instruction-driven, planning-based invoice agent visibly."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.evaluation import aggregate
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.goal_interpreter import (
    GoalInterpretationError,
    OpenAIInvoiceGoalInterpreter,
    RuleBasedInvoiceGoalInterpreter,
)
from resilient_cua.invoice_planner import InvoicePlanner
from resilient_cua.invoice_workflow import (
    invoice_task_for_goal,
    make_invoice_environment,
    unsupported_bootstrap_drifts,
)
from resilient_cua.planning import Plan
from resilient_cua.reasoning import OpenAIVisionReasoner


DEFAULT_INSTRUCTION = (
    "Create an invoice for ACME GmbH, invoice number INV-2026-0042, "
    "amount 1499.00 euros, due on 2026-09-30, and submit it."
)


class ConsoleObserver:
    """Print the architecture's decisions while the browser remains visible."""

    def __init__(self, episode: int) -> None:
        self.episode = episode

    def plan_created(self, revision: int, plan: Plan) -> None:
        if plan.complete:
            print(
                f"[episode {self.episode} | plan {revision}] goal satisfied",
                flush=True,
            )
            return
        remaining = " -> ".join(step.step_id for step in plan.steps)
        print(
            f"[episode {self.episode} | plan {revision}] remaining: {remaining}",
            flush=True,
        )

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        if trace.epistemic_action:
            verification = (
                "information gained"
                if trace.information_gain_observed
                else "no information gained"
            )
        else:
            verification = "verified" if trace.accepted else "not verified"
        anchor = ""
        if trace.anchor_invalidated:
            anchor = " | stale anchor invalidated"
        elif trace.anchor_updated:
            anchor = f" | anchor learned v{trace.anchor_version}"
        print(
            f"  attempt {trace.attempt}: {trace.plan_step_id} | "
            f"{trace.path} | {trace.action.kind.value} | {verification} | "
            f"command={'yes' if trace.command_delivered else 'no'} | "
            f"visual={'yes' if trace.visual_response_observed else 'no'} "
            f"({trace.visual_change_score:.4f}) | "
            f"semantic={'yes' if trace.semantic_effect_observed else 'no'} | "
            f"monitor={trace.monitor_observations}x/{trace.monitor_latency_ms:.0f}ms | "
            f"confidence={trace.confidence:.3f}"
            f"{' | reason=' + trace.active_perception_reason if trace.active_perception_reason else ''}"
            f"{anchor}",
            flush=True,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Interpret a natural-language invoice request, plan from the "
            "Semantic Scene Graph, and execute it in the controlled browser."
        )
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--drift", default="relocation,style")
    parser.add_argument("--intensity", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument(
        "--vary-seed",
        action="store_true",
        help="Use a new layout seed per episode instead of showing warm-cache reuse.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Confidence threshold tau (online: 0.72; offline: 0.25).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6"),
        help="Vision model used by the recovery supervisor.",
    )
    parser.add_argument(
        "--goal-model",
        default=os.getenv("RESILIENT_CUA_GOAL_MODEL"),
        help="Text model used once to interpret the instruction (defaults to --model).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use the narrow local goal parser and structural bootstrap without API calls.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Hide the browser; by default the demonstration is visible.",
    )
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    unsupported = unsupported_bootstrap_drifts(args.drift)
    if args.offline and unsupported:
        parser.error(
            "offline mode cannot recover these drift modes: "
            + ", ".join(sorted(unsupported))
        )

    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    if not args.offline and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is missing; add it to .env or use --offline")

    if args.offline:
        interpreter = RuleBasedInvoiceGoalInterpreter()
        reasoner = None
    else:
        interpreter = OpenAIInvoiceGoalInterpreter(
            model=args.goal_model or args.model
        )
        reasoner = OpenAIVisionReasoner(model=args.model)

    try:
        goal = interpreter.interpret(args.instruction)
    except (GoalInterpretationError, ValueError) as exc:
        parser.error(f"could not interpret instruction: {exc}")

    bootstrap_task = invoice_task_for_goal(goal)
    threshold = args.threshold
    if threshold is None:
        threshold = 0.25 if args.offline else 0.72

    print("Instruction:", args.instruction)
    print("Validated goal:", dict(goal.parameters))
    print(
        "Mode:",
        "offline deterministic bootstrap" if args.offline else "OpenAI supervision",
    )
    print(f"Threshold tau: {threshold:.2f}\n", flush=True)

    page = project_root / "demos" / "invoice_app.html"
    environment = make_invoice_environment(
        page,
        drift=args.drift,
        intensity=args.intensity,
        headless=args.headless,
    )
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=threshold,
            require_visual_anchor_for_fast_path=not args.offline,
        ),
        reasoner=reasoner,
    )
    coordinator = ExecutionCoordinator(InvoicePlanner(), controller)
    results = []
    wall_clock_ms: list[float] = []
    try:
        for episode_index in range(args.episodes):
            episode_number = episode_index + 1
            episode_seed = args.seed + episode_index if args.vary_seed else args.seed
            print(f"--- Episode {episode_number} (seed {episode_seed}) ---", flush=True)
            started = time.perf_counter()
            result = coordinator.run(
                environment,
                goal,
                seed=episode_seed,
                bootstrap_task=bootstrap_task,
                observer=ConsoleObserver(episode_number),
            )
            wall_clock_ms.append((time.perf_counter() - started) * 1000.0)
            results.append(result.as_episode_result())
            print(
                f"Episode {episode_number}: {'SUCCESS' if result.success else 'FAILED'} "
                f"({wall_clock_ms[-1]:.0f} ms)\n",
                flush=True,
            )
    finally:
        environment.close()

    metrics = aggregate(results)
    print("--- Summary ---")
    print(f"Task success rate: {metrics.task_success_rate:.1%}")
    print(f"Fallback rate: {metrics.fallback_rate:.1%}")
    print(f"Mean recorded action latency: {metrics.amortized_latency_ms:.1f} ms")
    print(f"Mean wall-clock episode time: {sum(wall_clock_ms) / len(wall_clock_ms):.1f} ms")
    if isinstance(reasoner, OpenAIVisionReasoner):
        print(
            "VLM grounding calls: "
            f"{reasoner.calls} (input tokens={reasoner.input_tokens}, "
            f"output tokens={reasoner.output_tokens})"
        )
    if isinstance(interpreter, OpenAIInvoiceGoalInterpreter):
        print(
            "Goal interpretation calls: "
            f"{interpreter.calls} (input tokens={interpreter.input_tokens}, "
            f"output tokens={interpreter.output_tokens})"
        )
    return 0 if all(result.success for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
