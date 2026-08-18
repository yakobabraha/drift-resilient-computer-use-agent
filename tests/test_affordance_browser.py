from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.affordance_integration import (
    HybridAffordanceIntegrator,
    PerceptModality,
)
from resilient_cua.invoice_workflow import INVOICE_TASK, make_invoice_environment
from resilient_cua.world_model import StructuralMediator


ROOT = Path(__file__).resolve().parents[1]
INVOICE_PAGE = ROOT / "demos" / "invoice_app.html"


def test_real_invoice_screenshot_and_structure_share_affordance_interface() -> None:
    environment = make_invoice_environment(INVOICE_PAGE, headless=True)
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        observation = environment.reset(INVOICE_TASK, seed=17)
        integrator = HybridAffordanceIntegrator()
        integration = integrator.integrate(observation)
        world = StructuralMediator(
            affordance_integrator=integrator
        ).analyze(observation)
    finally:
        environment.close()

    assert any(
        percept.modality == PerceptModality.VISUAL
        for percept in integration.percepts
    )
    assert any(
        percept.modality == PerceptModality.STRUCTURAL
        for percept in integration.percepts
    )
    submit = next(
        item for item in integration.affordances if item.name == "Submit invoice"
    )
    assert "dom-uia" in submit.sources
    assert "edge-ui-detector" in submit.sources
    assert world.affordances is integration.affordances
    assert [
        entity.name
        for entity in world.scene_graph.find(role="button", name="Submit invoice")
    ] == ["Submit invoice"]
