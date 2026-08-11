"""Exercise a complete invoice workflow in the controlled browser fixture."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlencode

from resilient_cua.models import Action, ActionType, DOMNode, Task, TaskStep
from resilient_cua.playwright_environment import PlaywrightEnvironment


TASK = Task(
    "controlled-invoice-entry",
    (
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        TaskStep("Invoice number", ActionType.TYPE, "INV-2026-0042"),
        TaskStep("Amount", ActionType.TYPE, "1499.00"),
        TaskStep("Due date", ActionType.TYPE, "2026-09-30"),
        TaskStep("Submit invoice", ActionType.CLICK),
    ),
)


def _node(nodes: tuple[DOMNode, ...], name: str) -> DOMNode:
    exact = [node for node in nodes if node.name.casefold() == name.casefold()]
    if not exact:
        raise RuntimeError(f"Could not find {name!r}; visible controls: {[node.name for node in nodes]}")
    return exact[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drift",
        default="none",
        help="none, relocation, style, dom-id, popup, async, distractor, label, or comma-separated",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intensity", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    page = Path(__file__).resolve().parent / "invoice_app.html"
    query = urlencode({"drift": args.drift, "intensity": args.intensity})
    environment = PlaywrightEnvironment(
        f"{page.as_uri()}?{query}",
        headless=args.headless,
        completion_selector='[data-testid="invoice-status"]',
        completion_text="Invoice saved",
        action_settle_ms=180,
    )
    try:
        observation = environment.reset(TASK, seed=args.seed)

        # Pop-up is a recovery action, not an invoice task step.
        popup = [node for node in observation.dom if node.name == "Dismiss popup"]
        if popup:
            if not environment.execute(
                Action(ActionType.CLICK, "Dismiss popup", popup[0].bounds.center)
            ):
                raise RuntimeError("Popup dismissal failed")

        # Async drift deliberately hides controls during the first observation.
        for _ in range(8):
            observation = environment.observe()
            if any(node.name == "Vendor" for node in observation.dom):
                break
            environment.execute(Action(ActionType.WAIT))

        for step in TASK.steps:
            observation = environment.observe()
            target = _node(observation.dom, step.target)
            action = Action(step.action, step.target, target.bounds.center, step.value)
            if not environment.execute(action):
                raise RuntimeError(f"Action failed: {step.target}")

        observation = environment.observe()
        print(f"Drift: {args.drift}")
        print(f"Seed: {args.seed}")
        print(f"Perturbed: {observation.metadata['perturbed']}")
        print(f"Task success: {environment.is_complete()}")
        print(f"Submitted: {environment.page.evaluate('window.invoiceBenchmark.lastSubmission')}")
        return 0 if environment.is_complete() else 1
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
