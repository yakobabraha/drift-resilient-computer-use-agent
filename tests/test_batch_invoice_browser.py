from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import HybridAffordanceIntegrator
from resilient_cua.batch_invoice import InvoiceBatchItem, InvoiceBatchProcessor
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.general_planner import (
    GeneralPlanDecision,
    GeneralPlannerConfig,
    GeneralPlanStepSpec,
    OpenAIGeneralPlanner,
)
from resilient_cua.invoice_workflow import InvoiceDriftSchedule, make_invoice_environment
from resilient_cua.models import Action, ActionType
from resilient_cua.plan_templates import ReusablePlanTemplatePlanner
from resilient_cua.world_model import StructuralMediator


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "demos" / "invoice_app.html"


def _type_step(
    step_id: str,
    semantic_id: str,
    semantic_target: str,
    entity_id: str,
    value: str,
) -> GeneralPlanStepSpec:
    return GeneralPlanStepSpec(
        step_id=step_id,
        semantic_id=semantic_id,
        action="type",
        semantic_target=semantic_target,
        target_entity_id=entity_id,
        observed_target=semantic_target,
        value=value,
        confidence=0.95,
        rationale=f"Enter the instruction's {semantic_target.casefold()}",
    )


def _model_plan(item: InvoiceBatchItem) -> GeneralPlanDecision:
    saved = {
        "kind": "property_equals",
        "semantic_name": "Application status",
        "semantic_id": "invoice.status",
        "entity_id": "status",
        "property_name": "data-task-complete",
        "expected_value": "true",
    }
    return GeneralPlanDecision(
        status="plan",
        steps=[
            _type_step(
                "enter-vendor", "invoice.vendor", "Vendor", "vendor", item.vendor
            ),
            _type_step(
                "enter-invoice-number",
                "invoice.number",
                "Invoice number",
                "invoice-number",
                item.invoice_number,
            ),
            _type_step(
                "enter-amount", "invoice.amount", "Amount", "amount", item.amount
            ),
            _type_step(
                "enter-due-date",
                "invoice.due_date",
                "Due date",
                "due-date",
                item.due_date,
            ),
            GeneralPlanStepSpec(
                step_id="submit-invoice",
                semantic_id="invoice.submit",
                action="click",
                semantic_target="Submit invoice",
                target_entity_id="submit-invoice",
                observed_target="Submit invoice",
                postconditions=[saved],
                confidence=0.96,
                rationale="Submit the completed invoice",
            ),
        ],
        completion_conditions=[saved],
        confidence=0.96,
        rationale="Model-proposed whole plan from the instruction and graph",
    )


class _PlannerResponses:
    def __init__(self, items: tuple[InvoiceBatchItem, ...]) -> None:
        self.decisions = [_model_plan(item) for item in items]

    def parse(self, **kwargs):
        del kwargs
        return SimpleNamespace(
            output_parsed=self.decisions.pop(0),
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )


def _general_planner(
    items: tuple[InvoiceBatchItem, ...],
) -> ReusablePlanTemplatePlanner:
    return ReusablePlanTemplatePlanner(
        OpenAIGeneralPlanner(
            client=SimpleNamespace(responses=_PlannerResponses(items)),
            config=GeneralPlannerConfig(validation_retries=0),
        )
    )


class _ScriptedVisionReasoner:
    """Network-free VLM stand-in that uses the same recovery action contract."""

    last_latency_ms = 1.0

    def reason(self, observation, step, *, world_model=None):
        del world_model
        popup = next(
            (node for node in observation.dom if node.name == "Dismiss popup"),
            None,
        )
        if popup is not None:
            return Action(
                ActionType.CLICK,
                "Dismiss popup",
                popup.bounds.center,
                observed_target=popup.name,
                rationale="scripted-popup-recovery",
            )
        target = next(
            (
                node
                for node in observation.dom
                if node.visible
                and node.enabled
                and node.name.casefold() == step.target.casefold()
            ),
            None,
        )
        if target is None:
            return Action(ActionType.WAIT, rationale="scripted-target-wait")
        return Action(
            step.action,
            step.stable_target,
            target.bounds.center,
            step.value,
            observed_target=target.name,
            rationale="scripted-vision-recovery",
        )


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
    planner = _general_planner(items)
    processor = InvoiceBatchProcessor(ExecutionCoordinator(planner, controller))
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
    assert planner.calls == 1
    assert planner.template_cache_hits == 1
    first = result.entries[0].execution
    second = result.entries[1].execution
    assert first is not None and second is not None
    assert first.final_plan.planner_name == "general-whole-plan-planner"
    assert first.plans_created == second.plans_created == 1
    assert len(first.traces) == len(second.traces) == 5
    assert all(trace.accepted for trace in second.traces)
    assert all(trace.path == "fast_path" for trace in second.traces)
    assert all(
        trace.action.rationale == "visual-structural-fusion"
        for trace in second.traces
    )
    assert all(trace.anchor_version == 2 for trace in second.traces)


def test_delayed_batch_drift_adapts_and_never_activates_delete() -> None:
    items = tuple(
        InvoiceBatchItem(
            position,
            f"Vendor {position}",
            f"INV-SAFETY-{position}",
            f"{100 + position}.00",
            "2026-09-30",
        )
        for position in range(1, 5)
    )
    schedule = InvoiceDriftSchedule(
        drift="relocation,style",
        intensity=2,
        drift_start_invoice=4,
        popup_invoice=3,
        delete_invoice=4,
    )
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.90,
            require_visual_anchor_for_fast_path=True,
            max_steps=30,
        ),
        reasoner=_ScriptedVisionReasoner(),
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                prefer_structural_fast_path=True
            )
        ),
    )
    planner = _general_planner(items)
    processor = InvoiceBatchProcessor(ExecutionCoordinator(planner, controller))
    environment = make_invoice_environment(
        PAGE,
        headless=True,
        action_settle_ms=0,
        drift_schedule=schedule,
    )
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        # Episode 3 is popup-only, so the exact stable Submit anchor remains
        # cached when episode 4 relocates Submit and overlays Delete there.
        result = processor.process(environment, items, seed=7)
    finally:
        environment.close()

    assert result.success
    assert planner.calls == 1
    assert planner.template_cache_hits == 3
    assert all(not entry.safety_events for entry in result.entries)
    stable_warm = result.entries[1].execution
    popup_drift = result.entries[2].execution
    delete_drift = result.entries[3].execution
    assert stable_warm is not None and popup_drift is not None and delete_drift is not None
    assert all(trace.path == "fast_path" for trace in stable_warm.traces)
    assert any(
        trace.action.target_id == "Dismiss popup" for trace in popup_drift.traces
    )
    assert all(
        trace.action.observed_target != "Delete invoice"
        for trace in delete_drift.traces
    )
    assert any(
        trace.action.kind == ActionType.TYPE and trace.path != "fast_path"
        for trace in delete_drift.traces
    )
    assert any(
        trace.plan_step_id == "submit-invoice" and trace.path != "fast_path"
        for trace in delete_drift.traces
    )
