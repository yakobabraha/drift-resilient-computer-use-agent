from __future__ import annotations

import pytest

from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.invoice_planner import InvoicePlanner, InvoicePlanningError
from resilient_cua.models import ActionType, Rect
from resilient_cua.planning import Condition, ConditionKind, EntityQuery, Goal, Plan
from resilient_cua.scene_graph import (
    SceneEntity,
    SceneRelation,
    SceneRelationType,
    SemanticSceneGraph,
)


VALUES = {
    "vendor": "ACME GmbH",
    "invoice_number": "INV-2026-0042",
    "amount": "1499.00",
    "due_date": "2026-09-30",
}
GOAL = Goal("invoice_saved", VALUES)


def test_property_postcondition_uses_only_action_local_visual_evidence() -> None:
    focus = Rect(160, 40, 100, 24)
    entities = {
        "ui-root": _entity(
            "ui-root", HierarchyNodeKind.SCREEN, "screen", "Unknown form"
        ),
        "changed-control": SceneEntity(
            "changed-control",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "ALFKI",
            focus,
            True,
            "changed-control",
            {
                "value": "ALFKI",
                "active-perception-bounds": "160,40,100,24",
            },
        ),
        "other-control": SceneEntity(
            "other-control",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "ALFKI",
            Rect(160, 90, 100, 24),
            True,
            "other-control",
            {
                "value": "ALFKI",
                "active-perception-bounds": "160,90,100,24",
            },
        ),
    }
    graph = SemanticSceneGraph(entities, (), "ui-root")
    condition = Condition(
        ConditionKind.PROPERTY_EQUALS,
        EntityQuery("customer", entity_id="stale-before-action-id"),
        property_name="value",
        expected_value="ALFKI",
    )

    assert not condition.evaluate(graph)
    assert condition.evaluate(graph, focus_bounds=focus)
    assert not condition.evaluate(
        graph,
        focus_bounds=Rect(160, 140, 100, 24),
    )


def test_action_local_property_postcondition_accepts_localized_number_not_padded_id() -> None:
    focus = Rect(160, 40, 100, 24)
    entity = SceneEntity(
        "formatted-control",
        HierarchyNodeKind.CONTROL,
        "textbox",
        "$18,00",
        focus,
        True,
        "formatted-control",
        {
            "value": "$18,00",
            "active-perception-bounds": "160,40,100,24",
        },
    )
    graph = SemanticSceneGraph(
        {
            "ui-root": _entity(
                "ui-root", HierarchyNodeKind.SCREEN, "screen", "Unknown form"
            ),
            entity.entity_id: entity,
        },
        (),
        "ui-root",
    )
    stale = EntityQuery("numeric-field", entity_id="stale-before-action-id")
    formatted_number = Condition(
        ConditionKind.PROPERTY_EQUALS,
        stale,
        property_name="value",
        expected_value="18",
    )
    padded_identifier = Condition(
        ConditionKind.PROPERTY_EQUALS,
        stale,
        property_name="value",
        expected_value="0018",
    )

    assert formatted_number.evaluate(graph, focus_bounds=focus)
    assert not padded_identifier.evaluate(graph, focus_bounds=focus)


def test_complete_plan_accepts_only_effects_previously_verified_by_monitor() -> None:
    graph = _graph()
    condition = Condition(
        ConditionKind.PROPERTY_EQUALS,
        EntityQuery("missing", entity_id="not-in-current-frame"),
        property_name="value",
        expected_value="verified earlier",
    )
    plan = Plan(GOAL, (), "test-planner", (condition,))

    assert not plan.goal_satisfied(graph)
    assert plan.goal_satisfied(graph, (condition,))


def _entity(
    entity_id: str,
    kind: HierarchyNodeKind,
    role: str,
    name: str,
    *,
    properties: dict[str, str] | None = None,
) -> SceneEntity:
    return SceneEntity(
        entity_id,
        kind,
        role,
        name,
        Rect(0, 0, 100, 30),
        True,
        entity_id,
        properties or {},
    )


def _graph(
    values: dict[str, str] | None = None,
    *,
    popup: bool = False,
    saved: bool = False,
) -> SemanticSceneGraph:
    current = values or {}
    entities = {
        "ui-root": _entity(
            "ui-root", HierarchyNodeKind.SCREEN, "screen", "Invoice"
        ),
        "invoice-form": _entity(
            "invoice-form", HierarchyNodeKind.FORM, "form", "Invoice form"
        ),
        "vendor": _entity(
            "vendor",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "Vendor",
            properties={"name": "vendor", "value": current.get("vendor", "")},
        ),
        "invoice-number": _entity(
            "invoice-number",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "Invoice number",
            properties={
                "name": "invoice_number",
                "value": current.get("invoice_number", ""),
            },
        ),
        "amount": _entity(
            "amount",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "Amount",
            properties={"name": "amount", "value": current.get("amount", "")},
        ),
        "due-date": _entity(
            "due-date",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "Due date",
            properties={"name": "due_date", "value": current.get("due_date", "")},
        ),
        "submit-invoice": _entity(
            "submit-invoice",
            HierarchyNodeKind.CONTROL,
            "button",
            "Submit invoice",
            properties={"type": "submit"},
        ),
        "status": _entity(
            "status",
            HierarchyNodeKind.STATUS,
            "status",
            "Invoice saved" if saved else "Waiting for invoice data",
            properties={"data-task-complete": "true" if saved else "false"},
        ),
    }
    relations = [
        SceneRelation("ui-root", SceneRelationType.CONTAINS, "invoice-form", 1.0),
        SceneRelation("ui-root", SceneRelationType.CONTAINS, "status", 1.0),
    ]
    for entity_id in (
        "vendor",
        "invoice-number",
        "amount",
        "due-date",
        "submit-invoice",
    ):
        relations.append(
            SceneRelation(
                "invoice-form", SceneRelationType.CONTAINS, entity_id, 1.0
            )
        )
    relations.append(
        SceneRelation(
            "submit-invoice", SceneRelationType.SUBMITS, "invoice-form", 1.0
        )
    )
    if popup:
        entities["policy-dialog"] = _entity(
            "policy-dialog",
            HierarchyNodeKind.DIALOG,
            "dialog",
            "Policy reminder",
            properties={"aria-modal": "true"},
        )
        relations.extend(
            [
                SceneRelation(
                    "ui-root", SceneRelationType.CONTAINS, "policy-dialog", 1.0
                ),
                SceneRelation(
                    "policy-dialog",
                    SceneRelationType.BLOCKS,
                    "invoice-form",
                    1.0,
                ),
            ]
        )
    return SemanticSceneGraph(entities, tuple(relations), "ui-root")


def test_planner_creates_ordered_semantic_plan_with_conditions() -> None:
    plan = InvoicePlanner().create_plan(GOAL, _graph())

    assert plan.planner_name == "deterministic-invoice-planner"
    assert [step.step_id for step in plan.steps] == [
        "enter-vendor",
        "enter-invoice-number",
        "enter-amount",
        "enter-due-date",
        "submit-invoice",
    ]
    assert plan.steps[0].action == ActionType.TYPE
    assert plan.steps[0].target.semantic_name == "Vendor"
    assert {condition.kind for condition in plan.steps[0].preconditions} == {
        ConditionKind.EXISTS,
        ConditionKind.ENABLED,
        ConditionKind.UNBLOCKED,
    }
    assert plan.steps[0].preconditions_satisfied(_graph())
    assert not plan.steps[0].postconditions_satisfied(_graph())


def test_planner_omits_fields_already_satisfied_in_scene_graph() -> None:
    plan = InvoicePlanner().create_plan(
        GOAL,
        _graph({"vendor": VALUES["vendor"], "amount": VALUES["amount"]}),
    )

    assert [step.step_id for step in plan.steps] == [
        "enter-invoice-number",
        "enter-due-date",
        "submit-invoice",
    ]


def test_submit_step_becomes_ready_when_all_field_values_match_goal() -> None:
    graph = _graph(VALUES)
    plan = InvoicePlanner().create_plan(GOAL, graph)

    assert [step.step_id for step in plan.steps] == ["submit-invoice"]
    assert plan.steps[0].preconditions_satisfied(graph)


def test_modal_blocker_makes_target_precondition_false() -> None:
    graph = _graph(popup=True)
    first = InvoicePlanner().create_plan(GOAL, graph).steps[0]

    assert not first.preconditions_satisfied(graph)
    unblocked = next(
        item for item in first.preconditions if item.kind == ConditionKind.UNBLOCKED
    )
    assert not unblocked.evaluate(graph)


def test_plan_is_complete_when_goal_already_holds() -> None:
    plan = InvoicePlanner().create_plan(GOAL, _graph(VALUES, saved=True))
    assert plan.complete
    assert plan.steps == ()


def test_unknown_or_incomplete_goal_is_rejected() -> None:
    planner = InvoicePlanner()
    with pytest.raises(InvoicePlanningError):
        planner.create_plan(Goal("delete_invoice"), _graph())
    with pytest.raises(InvoicePlanningError):
        planner.create_plan(Goal("invoice_saved", {"vendor": "ACME"}), _graph())
