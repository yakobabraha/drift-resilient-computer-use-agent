"""Run the application-independent planner on a web page or PiP desktop."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.general_planner import (
    GeneralPlanningError,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
)
from resilient_cua.pip_session import PipDesktopEnvironment
from resilient_cua.planning import Plan
from resilient_cua.playwright_environment import PlaywrightEnvironment
from resilient_cua.reasoning import OpenAIVisionReasoner


DEFAULT_INSTRUCTION = (
    "Create an invoice for ACME GmbH, invoice number INV-2026-0042, "
    "amount 1499.00 euros, due on 2026-09-30, and submit it."
)


class ConsoleObserver:
    def plan_created(self, revision: int, plan: Plan) -> None:
        if plan.complete:
            print(f"[plan {revision}] goal satisfied", flush=True)
            return
        print(f"[plan {revision}] {len(plan.steps)} stored steps", flush=True)
        for index, step in enumerate(plan.steps, start=1):
            print(
                f"  {index}. {step.action.value} {step.target.display_name!r} "
                f"[anchor={step.target.semantic_name}] "
                f"(confidence={step.planner_confidence:.2f})",
                flush=True,
            )

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        verdict = "accepted" if trace.accepted else "not accepted"
        if trace.epistemic_action:
            verdict = (
                "information gained"
                if trace.information_gain_observed
                else "no information gained"
            )
        print(
            f"  execution: {trace.path} / {trace.action.kind.value} / {verdict} "
            f"/ grounding={trace.action.rationale or 'n/a'}"
            + (
                f" / anchor=v{trace.anchor_version}"
                if trace.anchor_version is not None
                else ""
            ),
            flush=True,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plan directly from a natural-language goal and the current "
            "Semantic Scene Graph, without an application-specific planner."
        )
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument(
        "--page",
        help=(
            "Local HTML path or URL. Defaults to the controlled invoice page "
            "only as an example; the planner contains no invoice schema."
        ),
    )
    parser.add_argument(
        "--pip-mode",
        choices=("local", "coordinator"),
        help="Use a real Windows desktop/PiP session instead of Playwright.",
    )
    parser.add_argument("--target", default="desktop")
    parser.add_argument(
        "--model", default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6")
    )
    parser.add_argument(
        "--planner-model", default=os.getenv("RESILIENT_CUA_PLANNER_MODEL")
    )
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drift",
        default="none",
        help="Drift query for the controlled invoice page, e.g. popup or relocation,style.",
    )
    parser.add_argument("--intensity", type=int, default=2)
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Reuse one controller and anchor cache across this many runs.",
    )
    parser.add_argument("--headless", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes must be positive")
    if args.intensity < 1:
        raise SystemExit("--intensity must be positive")
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing; add it to .env")

    goal = NaturalLanguageGoalInterpreter().interpret(args.instruction)
    planner = OpenAIGeneralPlanner(model=args.planner_model or args.model)
    reasoner = OpenAIVisionReasoner(model=args.model)
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=args.threshold,
            require_visual_anchor_for_fast_path=True,
        ),
        reasoner=reasoner,
    )
    if args.pip_mode:
        environment = PipDesktopEnvironment(args.pip_mode, target=args.target)
        environment_name = f"PiP desktop ({args.pip_mode})"
    else:
        page = args.page or str(root / "demos" / "invoice_app.html")
        if args.drift != "none":
            raw = str(page)
            if not raw.startswith(("http://", "https://", "file://")):
                raw = Path(raw).expanduser().resolve().as_uri()
            parts = urlsplit(raw)
            query = dict(parse_qsl(parts.query, keep_blank_values=True))
            query.update(drift=args.drift, intensity=str(args.intensity))
            page = urlunsplit(
                (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
            )
        environment = PlaywrightEnvironment(page, headless=args.headless)
        environment_name = page

    print("Instruction:", goal.instruction)
    print("Environment:", environment_name)
    print("Planner: application-independent scene-graph planner\n")
    coordinator = ExecutionCoordinator(planner, controller)
    all_succeeded = True
    try:
        for episode in range(1, args.episodes + 1):
            print(f"\n=== Episode {episode}/{args.episodes} ===")
            planner_calls_before = planner.calls
            supervisor_calls_before = reasoner.calls
            started = time.perf_counter()
            result = coordinator.run(
                environment,
                goal,
                seed=args.seed,
                observer=ConsoleObserver(),
            )
            print("Result:", "SUCCESS" if result.success else "FAILED")
            print(f"Plans created this episode: {result.plans_created}")
            print(f"Executed attempts: {len(result.traces)}")
            print(f"Planner calls this episode: {planner.calls - planner_calls_before}")
            print(
                "Supervisor calls this episode: "
                f"{reasoner.calls - supervisor_calls_before}"
            )
            print(f"Wall-clock time: {(time.perf_counter() - started):.2f} s")
            print(f"Controller decision latency: {result.latency_ms:.1f} ms")
            print(f"Action-monitor latency: {result.monitor_latency_ms:.1f} ms")
            all_succeeded = all_succeeded and result.success
    except GeneralPlanningError as exc:
        print(f"Planning stopped safely: {exc}")
        return 2
    finally:
        environment.close()

    print(
        f"\nTotal planner calls: {planner.calls} "
        f"(validation rejections={planner.validation_failures})"
    )
    return 0 if all_succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
