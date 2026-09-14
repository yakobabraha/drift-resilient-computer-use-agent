from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.general_planner import (
    GeneralPlanDecision,
    GeneralPlannerConfig,
    GeneralPlanStepSpec,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
)
from resilient_cua.models import Action, ActionType
from resilient_cua.playwright_environment import PlaywrightEnvironment


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "demos" / "invoice_app.html"


def _type(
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
        rationale=f"Enter the requested {semantic_target.casefold()}",
    )


def _whole_invoice_plan() -> GeneralPlanDecision:
    saved_condition = {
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
            _type("enter-vendor", "invoice.vendor", "Vendor", "vendor", "ACME GmbH"),
            _type(
                "enter-reference", "invoice.number", "Invoice number",
                "invoice-number", "INV-GENERAL-1",
            ),
            _type("enter-amount", "invoice.amount", "Amount", "amount", "25.50"),
            _type(
                "enter-date", "invoice.due_date", "Due date",
                "due-date", "2026-09-30",
            ),
            GeneralPlanStepSpec(
                step_id="submit",
                semantic_id="invoice.submit",
                action="click",
                semantic_target="Submit invoice",
                target_entity_id="submit-invoice",
                observed_target="Submit invoice",
                postconditions=[saved_condition],
                confidence=0.96,
                rationale="Submit the completed form",
            ),
        ],
        completion_conditions=[saved_condition],
        confidence=0.96,
        rationale="Fill and submit the invoice in one complete plan",
    )


class _Responses:
    def __init__(self, decisions):
        self.decisions = list(decisions)

    def parse(self, **kwargs):
        del kwargs
        return SimpleNamespace(
            output_parsed=self.decisions.pop(0),
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )


class _PopupSupervisor:
    last_latency_ms = 1.0

    def __init__(self) -> None:
        self.calls = 0

    def reason(self, observation, step):
        self.calls += 1
        popup = next(
            (node for node in observation.dom if node.name == "Dismiss popup"),
            None,
        )
        if popup is None:
            raise AssertionError("supervisor was invoked without a popup")
        return Action(
            ActionType.CLICK,
            "Dismiss popup",
            popup.bounds.center,
            rationale="scripted-popup-recovery",
            observed_target=popup.name,
        )


def _run_twice_and_keep_anchor_cache():
    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(
            responses=_Responses([_whole_invoice_plan(), _whole_invoice_plan()])
        ),
        config=GeneralPlannerConfig(validation_retries=0),
    )
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Create an invoice for ACME GmbH with invoice number INV-GENERAL-1, "
        "amount 25.50, due on 2026-09-30, and submit it."
    )
    environment = PlaywrightEnvironment(PAGE, headless=True, action_settle_ms=80)
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        )
    )
    coordinator = ExecutionCoordinator(planner, controller)
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        cold = coordinator.run(environment, goal)
        warm = coordinator.run(environment, goal)
    finally:
        environment.close()
    return planner, controller, cold, warm


def test_generic_whole_plan_completes_controlled_invoice_app() -> None:
    planner, _controller, cold, _warm = _run_twice_and_keep_anchor_cache()

    assert cold.success
    assert cold.plans_created == 1
    assert len(cold.traces) == 5
    assert all(trace.accepted for trace in cold.traces)
    assert planner.calls == 2


def test_visual_anchors_are_learned_and_reused_by_canonical_semantic_id() -> None:
    _planner, controller, cold, warm = _run_twice_and_keep_anchor_cache()

    expected_ids = {
        "invoice.vendor", "invoice.number", "invoice.amount",
        "invoice.due_date", "invoice.submit",
    }
    assert {trace.semantic_target for trace in cold.traces} == expected_ids
    assert all(controller.perception.anchors.get(key) for key in expected_ids)
    assert warm.success
    assert warm.plans_created == 1
    assert all(trace.accepted for trace in warm.traces)
    assert all(trace.path == "fast_path" for trace in warm.traces)
    assert all(
        trace.action.rationale == "visual-structural-fusion"
        for trace in warm.traces
    )
    assert all(trace.anchor_version == 2 for trace in warm.traces)


def test_popup_is_dismissed_without_discarding_the_whole_plan() -> None:
    responses = _Responses([_whole_invoice_plan()])
    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(responses=responses),
        config=GeneralPlannerConfig(validation_retries=0),
    )
    supervisor = _PopupSupervisor()
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        ),
        reasoner=supervisor,
    )
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Create an invoice for ACME GmbH with invoice number INV-GENERAL-1, "
        "amount 25.50, due on 2026-09-30, and submit it."
    )
    page = f"{PAGE.resolve().as_uri()}?drift=popup&intensity=2"
    environment = PlaywrightEnvironment(page, headless=True, action_settle_ms=80)
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        result = ExecutionCoordinator(planner, controller).run(environment, goal)
    finally:
        environment.close()

    assert result.success
    assert result.plans_created == 1
    assert len(result.traces) == 6
    popup, vendor = result.traces[:2]
    assert popup.plan_step_id == vendor.plan_step_id == "enter-vendor"
    assert popup.action.target_id == "Dismiss popup"
    assert popup.path == "deliberate"
    assert not popup.accepted
    assert vendor.accepted
    assert supervisor.calls == 1
