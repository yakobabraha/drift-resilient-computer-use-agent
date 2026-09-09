"""Shared task and environment factory for the controlled invoice workflow."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode

from .models import ActionType, Task, TaskStep
from .planning import Goal
from .playwright_environment import PlaywrightEnvironment


INVOICE_GOAL = Goal(
    "invoice_saved",
    {
        "vendor": "ACME GmbH",
        "invoice_number": "INV-2026-0042",
        "amount": "1499.00",
        "due_date": "2026-09-30",
    },
)

_REQUIRED_GOAL_PARAMETERS = ("vendor", "invoice_number", "amount", "due_date")


def invoice_task_for_goal(goal: Goal) -> Task:
    """Adapt a semantic invoice Goal to the environment's legacy Task API.

    The returned task is not used for planning. It only lets environments
    that still track expected actions verify cursor progress and completion.
    """
    if goal.name != "invoice_saved":
        raise ValueError(f"unsupported invoice goal: {goal.name!r}")
    missing = [key for key in _REQUIRED_GOAL_PARAMETERS if key not in goal.parameters]
    if missing:
        raise ValueError("invoice goal is missing parameters: " + ", ".join(missing))
    return Task(
        "controlled-invoice-entry",
        (
            TaskStep("Vendor", ActionType.TYPE, goal.parameters["vendor"]),
            TaskStep(
                "Invoice number",
                ActionType.TYPE,
                goal.parameters["invoice_number"],
            ),
            TaskStep("Amount", ActionType.TYPE, goal.parameters["amount"]),
            TaskStep("Due date", ActionType.TYPE, goal.parameters["due_date"]),
            TaskStep("Submit invoice", ActionType.CLICK),
        ),
    )


INVOICE_TASK = invoice_task_for_goal(INVOICE_GOAL)

# These modes preserve the task's accessible semantics and are executable in
# the API-free bootstrap mode. Popup, async, and label drift require a real
# deliberative reasoner.
STRUCTURAL_BOOTSTRAP_DRIFTS = frozenset(
    {"none", "relocation", "style", "dom-id", "distractor"}
)


def invoice_page_url(
    page: str | Path,
    *,
    drift: str = "none",
    intensity: int = 1,
) -> str:
    path = Path(page).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    query = urlencode({"drift": drift, "intensity": intensity})
    return f"{path.as_uri()}?{query}"


def make_invoice_environment(
    page: str | Path,
    *,
    drift: str = "none",
    intensity: int = 1,
    headless: bool = True,
    action_settle_ms: int = 180,
) -> PlaywrightEnvironment:
    return PlaywrightEnvironment(
        invoice_page_url(page, drift=drift, intensity=intensity),
        headless=headless,
        completion_selector='[data-testid="invoice-status"]',
        completion_text="Invoice saved",
        action_settle_ms=action_settle_ms,
    )


def unsupported_bootstrap_drifts(drift: str) -> set[str]:
    requested = {
        item.strip().lower().replace("_", "-")
        for item in drift.split(",")
        if item.strip() and item.strip().lower() != "none"
    }
    return requested - STRUCTURAL_BOOTSTRAP_DRIFTS
