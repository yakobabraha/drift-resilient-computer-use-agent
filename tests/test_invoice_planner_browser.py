from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.invoice_planner import InvoicePlanner
from resilient_cua.invoice_workflow import (
    INVOICE_GOAL,
    INVOICE_TASK,
    make_invoice_environment,
)
from resilient_cua.models import Action
from resilient_cua.world_model import StructuralMediator


ROOT = Path(__file__).resolve().parents[1]
INVOICE_PAGE = ROOT / "demos" / "invoice_app.html"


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


def _world(mediator: StructuralMediator, observation):
    return mediator.analyze(observation).scene_graph


def test_real_invoice_plan_shrinks_as_postconditions_become_true() -> None:
    environment = _environment()
    mediator = StructuralMediator()
    planner = InvoicePlanner()
    try:
        observation = environment.reset(INVOICE_TASK, seed=41)
        initial_graph = _world(mediator, observation)
        initial_plan = planner.create_plan(INVOICE_GOAL, initial_graph)
        vendor_step = initial_plan.steps[0]

        assert [step.step_id for step in initial_plan.steps] == [
            "enter-vendor",
            "enter-invoice-number",
            "enter-amount",
            "enter-due-date",
            "submit-invoice",
        ]
        assert vendor_step.preconditions_satisfied(initial_graph)

        vendor = vendor_step.target.resolve(initial_graph)[0]
        assert environment.execute(
            Action(
                vendor_step.action,
                vendor_step.target.semantic_name,
                vendor.bounds.center,
                vendor_step.value,
                observed_target=vendor.name,
            )
        )
        after_vendor = _world(mediator, environment.observe())
        assert vendor_step.postconditions_satisfied(after_vendor)
        assert [
            step.step_id for step in planner.create_plan(INVOICE_GOAL, after_vendor).steps
        ] == [
            "enter-invoice-number",
            "enter-amount",
            "enter-due-date",
            "submit-invoice",
        ]

        for task_step in INVOICE_TASK.steps[1:]:
            current = environment.observe()
            node = next(item for item in current.dom if item.name == task_step.target)
            assert environment.execute(
                Action(
                    task_step.action,
                    task_step.target,
                    node.bounds.center,
                    task_step.value,
                )
            )

        completed_graph = _world(mediator, environment.observe())
        completed = planner.create_plan(INVOICE_GOAL, completed_graph)
        assert completed.complete
    finally:
        environment.close()


def test_real_popup_makes_planned_field_precondition_unsatisfied() -> None:
    environment = _environment("popup")
    try:
        graph = _world(
            StructuralMediator(), environment.reset(INVOICE_TASK, seed=19)
        )
        first = InvoicePlanner().create_plan(INVOICE_GOAL, graph).steps[0]
        assert first.target.semantic_name == "Vendor"
        assert not first.preconditions_satisfied(graph)
        assert graph.blockers_of(first.target.resolve(graph)[0].entity_id)
    finally:
        environment.close()


def test_label_drift_keeps_semantic_plan_target_separate_from_observed_name() -> None:
    environment = _environment("label")
    try:
        graph = _world(
            StructuralMediator(), environment.reset(INVOICE_TASK, seed=5)
        )
        first = InvoicePlanner().create_plan(INVOICE_GOAL, graph).steps[0]
        resolved = first.target.resolve(graph)
    finally:
        environment.close()

    assert first.target.semantic_name == "Vendor"
    assert [entity.name for entity in resolved] == ["Supplier organisation"]
