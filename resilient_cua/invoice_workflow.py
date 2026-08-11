"""Shared task and environment factory for the controlled invoice workflow."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode

from .models import ActionType, Task, TaskStep
from .playwright_environment import PlaywrightEnvironment


INVOICE_TASK = Task(
    "controlled-invoice-entry",
    (
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        TaskStep("Invoice number", ActionType.TYPE, "INV-2026-0042"),
        TaskStep("Amount", ActionType.TYPE, "1499.00"),
        TaskStep("Due date", ActionType.TYPE, "2026-09-30"),
        TaskStep("Submit invoice", ActionType.CLICK),
    ),
)

# These modes preserve the task's accessible semantics and are therefore
# executable before a real deliberative reasoner is connected. Popup, async,
# and label drift intentionally belong to the next recovery/VLM milestone.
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
) -> PlaywrightEnvironment:
    return PlaywrightEnvironment(
        invoice_page_url(page, drift=drift, intensity=intensity),
        headless=headless,
        completion_selector='[data-testid="invoice-status"]',
        completion_text="Invoice saved",
        action_settle_ms=180,
    )


def unsupported_bootstrap_drifts(drift: str) -> set[str]:
    requested = {
        item.strip().lower().replace("_", "-")
        for item in drift.split(",")
        if item.strip() and item.strip().lower() != "none"
    }
    return requested - STRUCTURAL_BOOTSTRAP_DRIFTS
