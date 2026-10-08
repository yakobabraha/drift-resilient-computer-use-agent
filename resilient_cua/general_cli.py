"""Command-line entry point for the application-independent agent pipeline."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .agent import HierarchicalHybridAgent
from .config import AgentConfig
from .execution import ExecutionCoordinator, PlanExecutionTrace
from .general_planner import (
    GeneralPlanningError,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
)
from .planning import Plan
from .reasoning import OpenAIVisionReasoner


DEFAULT_INSTRUCTION = (
    "Create an invoice for ACME GmbH, invoice number INV-2026-0042, "
    "amount 1499.00 euros, due on 2026-09-30, and submit it."
)


class ConsoleObserver:
    """Print plans and monitored attempts without affecting agent control."""

    def plan_created(self, revision: int, plan: Plan) -> None:
        """Report the newly accepted plan through the command-line observer."""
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
        """Report one monitored execution attempt through the command-line observer."""
        verdict = "accepted" if trace.accepted else "not accepted"
        if trace.epistemic_action:
            verdict = (
                "information gained"
                if trace.information_gain_observed
                else "no information gained"
            )
        anchor = (
            f" / anchor=v{trace.anchor_version}"
            if trace.anchor_version is not None
            else ""
        )
        print(
            f"  execution: {trace.path} / {trace.action.kind.value} / {verdict} "
            f"/ grounding={trace.action.rationale or 'n/a'}{anchor}",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    """Define the supported command-line interface for the general agent runner."""
    parser = argparse.ArgumentParser(
        prog="resilient-cua",
        description=(
            "Run the general hierarchical hybrid CUA: natural-language goal, "
            "hybrid perception, Semantic Scene Graph, whole-plan reasoning, "
            "monitored execution, and VLM recovery."
        ),
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument(
        "--page",
        help=(
            "Local HTML path or URL. In a source checkout, the controlled "
            "invoice page is used as the default example."
        ),
    )
    parser.add_argument(
        "--pip-mode",
        choices=("local", "coordinator"),
        help="Use a Windows desktop/PiP session instead of Playwright.",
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
        help=(
            "Drift query for the controlled invoice page, for example "
            "popup or relocation,style."
        ),
    )
    parser.add_argument("--intensity", type=int, default=2)
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Reuse one controller and visual-anchor cache across N runs.",
    )
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--headless", action="store_true")
    return parser


def _source_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_dotenv_if_available(root: Path) -> None:
    """Load optional local credentials without making dotenv a core dependency."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    candidates = (Path.cwd() / ".env", root / ".env")
    for candidate in dict.fromkeys(path.resolve() for path in candidates):
        if candidate.is_file():
            load_dotenv(candidate, override=False)


def _default_example_page(root: Path) -> Path | None:
    """Return the controlled invoice page used by the default CLI example."""
    candidates = (
        Path.cwd() / "demos" / "invoice_app.html",
        root / "demos" / "invoice_app.html",
    )
    return next((path.resolve() for path in candidates if path.is_file()), None)


def page_with_drift(page: str | Path, drift: str, intensity: int) -> str:
    """Encode the selected deterministic drift settings into the demo URL."""
    raw = str(page)
    if not raw.startswith(("http://", "https://", "file://")):
        raw = Path(raw).expanduser().resolve().as_uri()
    if drift == "none":
        return raw
    parts = urlsplit(raw)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.update(drift=drift, intensity=str(intensity))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


def _environment(args: argparse.Namespace, root: Path):
    """Construct the environment selected by the validated CLI arguments."""
    if args.pip_mode:
        from .pip_session import PipDesktopEnvironment

        return (
            PipDesktopEnvironment(args.pip_mode, target=args.target),
            f"PiP desktop ({args.pip_mode})",
        )

    try:
        from .playwright_environment import PlaywrightEnvironment
    except ImportError as exc:
        raise SystemExit(
            'Playwright support is missing; install pip install -e ".[browser]"'
        ) from exc

    page: str | Path | None = args.page or _default_example_page(root)
    if page is None:
        raise SystemExit(
            "--page is required outside a source checkout because the example "
            "invoice page is not installed as package data"
        )
    page = page_with_drift(page, args.drift, args.intensity)
    return PlaywrightEnvironment(page, headless=args.headless), page


def main(argv: Sequence[str] | None = None) -> int:
    """Validate command-line arguments and run the selected experiment."""
    args = build_parser().parse_args(argv)
    if args.episodes < 1:
        raise SystemExit("--episodes must be positive")
    if args.intensity < 1:
        raise SystemExit("--intensity must be positive")
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be positive")

    root = _source_root()
    _load_dotenv_if_available(root)
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing; set it or add it to .env")

    goal = NaturalLanguageGoalInterpreter().interpret(args.instruction)
    planner = OpenAIGeneralPlanner(model=args.planner_model or args.model)
    reasoner = OpenAIVisionReasoner(model=args.model)
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=args.threshold,
            require_visual_anchor_for_fast_path=True,
            max_steps=args.max_steps,
        ),
        reasoner=reasoner,
    )
    environment, environment_name = _environment(args, root)

    print("Instruction:", goal.instruction)
    print("Environment:", environment_name)
    print("Planner: application-independent scene-graph planner")
    print("Reflex eligibility: verified visual anchor required")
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
