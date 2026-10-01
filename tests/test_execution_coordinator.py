from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import ActionDecision, HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.invoice_planner import InvoicePlanner
from resilient_cua.invoice_workflow import (
    INVOICE_GOAL,
    INVOICE_TASK,
    make_invoice_environment,
)
from resilient_cua.models import Action, ActionType, GroundingRepair, Rect


ROOT = Path(__file__).resolve().parents[1]
INVOICE_PAGE = ROOT / "demos" / "invoice_app.html"

ALIASES = {
    "Vendor": "Supplier organisation",
    "Invoice number": "Invoice reference",
    "Amount": "Invoice total",
    "Due date": "Pay by",
    "Submit invoice": "Send for approval",
}


class ScriptedSupervisor:
    """Local stand-in for the VLM; it uses the same action contract."""

    last_latency_ms = 13.0

    def __init__(self):
        self.calls = 0

    def reason(self, observation, step):
        self.calls += 1
        popup = next(
            (node for node in observation.dom if node.name == "Dismiss popup"),
            None,
        )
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
            return Action(ActionType.WAIT, rationale="scripted-wait")
        return Action(
            step.action,
            step.target,
            node.bounds.center,
            step.value,
            rationale="scripted-supervision",
            observed_target=node.name,
        )


def _environment(drift: str = "none"):
    environment = make_invoice_environment(
        INVOICE_PAGE,
        drift=drift,
        intensity=2,
        headless=True,
    )
    try:
        environment._start()
    except Exception as exc:
        environment.close()
        pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
    return environment


def _coordinator(*, threshold: float = 0.25, max_steps: int = 20):
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=threshold,
            require_visual_anchor_for_fast_path=False,
            max_steps=max_steps,
        ),
        reasoner=ScriptedSupervisor(),
    )
    return ExecutionCoordinator(InvoicePlanner(), controller)


def test_monitor_observes_deliberatively_repaired_control_not_query_container() -> None:
    container = Rect(20, 30, 240, 28)
    control = Rect(160, 32, 96, 24)
    action = Action(
        ActionType.TYPE,
        "order.lines.product",
        control.center,
        text="1",
        grounding_repair=GroundingRepair(
            semantic_target="order.lines.product",
            observed_target="Product ID",
            bounds=control,
            confidence=0.94,
            source="vlm-supervisor",
        ),
    )
    decision = ActionDecision(
        action=action,
        confidence=0.4,
        path="deliberate",
        latency_ms=10.0,
        bounds=container,
        structural_confidence=0.4,
        visual_anchor_confidence=0.0,
        grounding_reason="semantic-container",
    )

    assert ExecutionCoordinator._action_observation_bounds(decision) == control


def test_coordinator_executes_and_verifies_each_planned_step() -> None:
    environment = _environment()
    try:
        result = _coordinator().run(
            environment,
            INVOICE_GOAL,
            seed=31,
            bootstrap_task=INVOICE_TASK,
        )
    finally:
        environment.close()

    assert result.success
    assert result.final_plan.complete
    assert result.plans_created == 1
    assert [trace.plan_step_id for trace in result.traces] == [
        "enter-vendor",
        "enter-invoice-number",
        "enter-amount",
        "enter-due-date",
        "submit-invoice",
    ]
    assert all(trace.preconditions_satisfied for trace in result.traces)
    assert all(trace.action_succeeded for trace in result.traces)
    assert all(trace.command_delivered for trace in result.traces)
    assert all(trace.visual_response_observed for trace in result.traces)
    assert all(trace.postconditions_satisfied for trace in result.traces)
    assert all(trace.semantic_effect_observed for trace in result.traces)
    assert all(trace.accepted for trace in result.traces)
    assert all(trace.path == "fast_path" for trace in result.traces)
    assert all(trace.plan_revision == 1 for trace in result.traces)
    assert result.loop_metrics is not None
    assert result.loop_metrics.reflex_cycles == len(result.traces)
    assert result.loop_metrics.structural_updates >= len(result.traces) + 1
    assert result.loop_metrics.supervisor_jobs >= 1
    assert result.loop_metrics.structural_threads
    assert all(
        name.startswith("cua-structural-loop")
        for name in result.loop_metrics.structural_threads
    )
    assert result.loop_metrics.supervisor_threads
    assert all(
        name.startswith("cua-supervisor-loop")
        for name in result.loop_metrics.supervisor_threads
    )
    assert result.loop_metrics.parallel_perception
    assert result.as_episode_result().success


def test_scene_graph_grounding_survives_label_drift() -> None:
    environment = _environment("label")
    try:
        result = _coordinator().run(
            environment,
            INVOICE_GOAL,
            seed=5,
            bootstrap_task=INVOICE_TASK,
        )
    finally:
        environment.close()

    assert result.success
    inspection, vendor = result.traces[:2]
    assert inspection.semantic_target == "Vendor"
    assert inspection.action.kind == ActionType.HOVER
    assert inspection.path == "active_perception"
    assert inspection.epistemic_action
    assert not inspection.accepted
    assert not inspection.anchor_updated

    assert vendor.semantic_target == "Vendor"
    assert vendor.action.target_id == "Vendor"
    assert vendor.action.observed_target == "Supplier organisation"
    assert vendor.path == "fast_path"
    assert vendor.accepted


def test_popup_invokes_supervisor_without_discarding_stored_plan() -> None:
    environment = _environment("popup")
    coordinator = _coordinator()
    try:
        result = coordinator.run(
            environment,
            INVOICE_GOAL,
            seed=19,
            bootstrap_task=INVOICE_TASK,
        )
    finally:
        environment.close()

    assert result.success
    recovery = result.traces[0]
    assert recovery.plan_step_id == "enter-vendor"
    assert not recovery.preconditions_satisfied
    assert recovery.action.target_id == "Dismiss popup"
    assert recovery.action_succeeded
    assert not recovery.postconditions_satisfied
    assert not recovery.accepted
    assert recovery.epistemic_action
    assert recovery.information_gain_observed
    assert recovery.path == "deliberate"
    assert result.loop_metrics is not None
    assert "vlm-repair-action" in result.loop_metrics.supervisor_operations
    assert result.traces[1].plan_step_id == "enter-vendor"
    assert result.traces[1].accepted
    assert coordinator.controller.reasoner.calls == 1
    assert result.plans_created == 1
    assert all(trace.plan_revision == 1 for trace in result.traces)


def test_reported_action_success_is_rejected_when_postcondition_fails() -> None:
    environment = _environment()
    real_execute = environment.execute
    dropped = False

    def drop_first_action(action):
        nonlocal dropped
        if not dropped:
            dropped = True
            return True
        return real_execute(action)

    environment.execute = drop_first_action
    try:
        result = _coordinator().run(
            environment,
            INVOICE_GOAL,
            seed=7,
            bootstrap_task=INVOICE_TASK,
        )
    finally:
        environment.close()

    assert result.success
    rejected, repaired = result.traces[:2]
    assert rejected.path == "fast_path"
    assert rejected.action_succeeded
    assert not rejected.visual_response_observed
    assert not rejected.postconditions_satisfied
    assert not rejected.accepted
    assert rejected.failure_category == "no-visible-ui-response"
    assert repaired.plan_step_id == rejected.plan_step_id == "enter-vendor"
    assert repaired.path == "recover"
    assert repaired.accepted
    assert result.loop_metrics is not None
    assert "vlm-repair-action" in result.loop_metrics.supervisor_operations
    assert (
        "commit-verified-anchor-repair"
        in result.loop_metrics.supervisor_operations
    )
    assert result.plans_created == 1


def test_async_absence_causes_wait_and_exception_replanning() -> None:
    environment = _environment("async")
    try:
        result = _coordinator(max_steps=24).run(
            environment,
            INVOICE_GOAL,
            seed=23,
            bootstrap_task=INVOICE_TASK,
        )
    finally:
        environment.close()

    assert result.success
    waits = [trace for trace in result.traces if trace.action.kind == ActionType.WAIT]
    assert waits
    assert all(not trace.preconditions_satisfied for trace in waits)
    assert all(not trace.accepted for trace in waits)
    assert any(trace.path == "active_perception" for trace in waits)
    assert result.traces[-1].plan_step_id == "submit-invoice"
    assert result.traces[-1].accepted
