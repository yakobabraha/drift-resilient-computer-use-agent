"""Run the hybrid agent against the real Playwright browser environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.models import ActionType, Task, TaskStep
from resilient_cua.playwright_environment import PlaywrightEnvironment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--alternative",
        action="store_true",
        help="Use the page containing a misleading distractor button.",
    )
    args = parser.parse_args()

    filename = "test_page_alternative.html" if args.alternative else "test_page.html"
    target = "Click This Button" if args.alternative else "Click Me"
    page = Path(__file__).resolve().parent / filename
    task = Task("real-browser-click", (TaskStep(target, ActionType.CLICK),))
    environment = PlaywrightEnvironment(
        page,
        headless=args.headless,
        completion_selector="#status",
        completion_text="Success",
    )
    try:
        agent = HierarchicalHybridAgent(
            AgentConfig(
                confidence_threshold=0.25,
                # This smoke test deliberately validates structural bootstrap.
                require_visual_anchor_for_fast_path=False,
            )
        )
        result = agent.run(environment, task)
        trace = result.traces[0] if result.traces else None
        print(f"Page: {filename}")
        print(f"Task success: {result.success}")
        if trace:
            print(f"Path: {trace.path}")
            print(f"Point: {trace.action.point}")
            print(f"Confidence: {trace.confidence:.4f}")
        return 0 if result.success else 1
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
