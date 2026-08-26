from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.invoice_workflow import INVOICE_TASK, make_invoice_environment
from resilient_cua.models import Action, ActionType


ROOT = Path(__file__).resolve().parents[1]
INVOICE_PAGE = ROOT / "demos" / "invoice_app.html"


ALIASES = {
    "Vendor": "Supplier organisation",
    "Invoice number": "Invoice reference",
    "Amount": "Invoice total",
    "Due date": "Pay by",
    "Submit invoice": "Send for approval",
}


class ScriptedNonOracleReasoner:
    """Deterministic stand-in that exercises the real reasoner action contract."""

    last_latency_ms = 11.0

    def reason(self, observation, step):
        popup = next((node for node in observation.dom if node.name == "Dismiss popup"), None)
        if popup is not None:
            return Action(
                ActionType.CLICK,
                "Dismiss popup",
                popup.bounds.center,
                rationale="scripted-popup-recovery",
                observed_target=popup.name,
            )

        names = (step.target, ALIASES.get(step.target, step.target))
        node = next((item for item in observation.dom if item.name in names), None)
        if node is None:
            return Action(ActionType.WAIT, rationale="scripted-wait-for-controls")
        return Action(
            step.action,
            step.target,
            node.bounds.center,
            step.value,
            rationale="scripted-deliberation",
            observed_target=node.name,
        )


@pytest.mark.parametrize("drift", ["popup", "async", "label"])
def test_deliberative_contract_recovers_real_browser_drift(drift: str) -> None:
    environment = make_invoice_environment(
        INVOICE_PAGE, drift=drift, intensity=2, headless=True
    )
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        agent = HierarchicalHybridAgent(
            AgentConfig(confidence_threshold=0.72, max_steps=16),
            reasoner=ScriptedNonOracleReasoner(),
        )
        result = agent.run(environment, INVOICE_TASK, seed=19)
    finally:
        environment.close()

    assert result.success
    assert any(trace.path == "deliberate" for trace in result.traces)
    assert all(
        trace.latency_ms == 11.0
        for trace in result.traces
        if trace.path in {"deliberate", "recover"}
    )
    if drift == "popup":
        assert result.traces[0].action.target_id == "Dismiss popup"
    if drift == "async":
        assert any(trace.action.kind == ActionType.WAIT for trace in result.traces)
    if drift == "label":
        assert any(
            trace.action.target_id == "Vendor"
            and trace.action.observed_target == "Supplier organisation"
            for trace in result.traces
        )
