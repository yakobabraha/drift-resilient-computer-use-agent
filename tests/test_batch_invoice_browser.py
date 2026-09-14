from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import HybridAffordanceIntegrator
from resilient_cua.batch_invoice import InvoiceBatchItem, InvoiceBatchProcessor
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.invoice_planner import InvoicePlanner
from resilient_cua.invoice_workflow import make_invoice_environment
from resilient_cua.world_model import StructuralMediator


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "demos" / "invoice_app.html"


def test_batch_reuses_verified_anchors_across_invoice_rows() -> None:
    items = (
        InvoiceBatchItem(1, "ACME GmbH", "INV-BATCH-1", "125.50", "2026-09-30"),
        InvoiceBatchItem(2, "Contoso Ltd", "INV-BATCH-2", "90.00", "2026-10-15"),
    )
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        ),
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                prefer_structural_fast_path=True
            )
        ),
    )
    processor = InvoiceBatchProcessor(
        ExecutionCoordinator(InvoicePlanner(), controller)
    )
    environment = make_invoice_environment(
        PAGE,
        drift="relocation,style",
        intensity=2,
        headless=True,
        action_settle_ms=0,
    )
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        result = processor.process(environment, items, seed=42)
    finally:
        environment.close()

    assert result.success
    assert result.succeeded == 2
    first = result.entries[0].execution
    second = result.entries[1].execution
    assert first is not None and second is not None
    assert first.plans_created == second.plans_created == 1
    assert len(first.traces) == len(second.traces) == 5
    assert all(trace.accepted for trace in second.traces)
    assert all(trace.path == "fast_path" for trace in second.traces)
    assert all(
        trace.action.rationale == "visual-structural-fusion"
        for trace in second.traces
    )
    assert all(trace.anchor_version == 2 for trace in second.traces)
