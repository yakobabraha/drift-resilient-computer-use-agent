from __future__ import annotations

import pytest

from resilient_cua.access_environment import AccessDesktopEnvironment
from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.models import ActionType, DOMNode, Rect
from resilient_cua.planning import ConditionKind
from resilient_cua.northwind_order import (
    NorthwindOrderEnvironment,
    NorthwindOrderEvaluator,
    NorthwindOrderPlanner,
    NorthwindOrderRequest,
)
from resilient_cua.scene_graph import (
    SceneEntity,
    SceneRelation,
    SceneRelationType,
    SemanticSceneGraph,
)


REQUEST = NorthwindOrderRequest(
    customer_id="ALFKI",
    employee_id="1",
    shipper_id="1",
    product_id="1",
    quantity="5",
    unit_price="18",
    customer_name="Alfreds Futterkiste",
    employee_name="Nancy Davolio",
    shipper_name="Speedy Express",
    product_name="Chai",
)


def _entity(
    entity_id: str,
    kind: HierarchyNodeKind,
    role: str,
    name: str,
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


def _graph(*, complete: bool = False, entered_fields: int = 0) -> SemanticSceneGraph:
    controls = (
        ("field-a", "Input 17", "Customer ID"),
        ("field-b", "Input 29", "Employee ID"),
        ("field-c", "Input 31", "Shipper ID"),
        ("field-d", "Input 44", "Product ID"),
        ("field-e", "Input 52", "Unit price"),
        ("field-f", "Input 68", "Quantity"),
    )
    entities = {
        "ui-root": _entity(
            "ui-root", HierarchyNodeKind.SCREEN, "screen", "Northwind"
        ),
        "order-form": _entity(
            "order-form",
            HierarchyNodeKind.FORM,
            "form",
            "Resilient Northwind Order Entry",
        ),
        "line-form": _entity(
            "line-form", HierarchyNodeKind.FORM, "form", "Order line"
        ),
        "line-row": _entity(
            "line-row",
            HierarchyNodeKind.ROW,
            "row",
            "Row 1 in Order line",
            {"row-index": "0"},
        ),
    }
    expected_values = ("ALFKI", "1", "1", "1", "18", "5")
    for index, (entity_id, accessible_name, label_text) in enumerate(controls):
        entities[entity_id] = _entity(
            entity_id,
            HierarchyNodeKind.CONTROL,
            "textbox",
            accessible_name,
            {"value": expected_values[index] if index < entered_fields else ""},
        )
        entities[f"label-{index}"] = _entity(
            f"label-{index}",
            HierarchyNodeKind.LABEL,
            "text",
            label_text,
        )
        entities[f"group-{index}"] = _entity(
            f"group-{index}",
            HierarchyNodeKind.FIELD_GROUP,
            "fieldgroup",
            label_text,
            {"semantic-label": label_text},
        )
    state = {
        "order_exists": "true" if complete else "false",
        "customerid": REQUEST.customer_id if complete else "",
        "employeeid": REQUEST.employee_id if complete else "",
        "shipvia": REQUEST.shipper_id if complete else "",
        "productid": REQUEST.product_id if complete else "",
        "unitprice": REQUEST.unit_price if complete else "",
        "quantity": REQUEST.quantity if complete else "",
    }
    entities[NorthwindOrderEnvironment.STATE_NODE_ID] = _entity(
        NorthwindOrderEnvironment.STATE_NODE_ID,
        HierarchyNodeKind.STATUS,
        "status",
        "Northwind order database state",
        state,
    )
    containment = [
        SceneRelation("ui-root", SceneRelationType.CONTAINS, "order-form", 1.0),
        SceneRelation("order-form", SceneRelationType.CONTAINS, "line-form", 1.0),
        SceneRelation("line-form", SceneRelationType.CONTAINS, "line-row", 1.0),
        SceneRelation(
            "ui-root",
            SceneRelationType.CONTAINS,
            NorthwindOrderEnvironment.STATE_NODE_ID,
            1.0,
        ),
    ]
    for index, (entity_id, _accessible_name, _label_text) in enumerate(controls):
        group_id = f"group-{index}"
        parent_id = "order-form" if index < 3 else "line-row"
        containment.extend(
            (
                SceneRelation(parent_id, SceneRelationType.CONTAINS, group_id, 1.0),
                SceneRelation(group_id, SceneRelationType.CONTAINS, f"label-{index}", 1.0),
                SceneRelation(group_id, SceneRelationType.CONTAINS, entity_id, 1.0),
            )
        )
    labels = tuple(
        SceneRelation(f"label-{index}", SceneRelationType.LABELS, entity_id, 1.0)
        for index, (entity_id, _accessible_name, _label_text) in enumerate(controls)
    )
    return SemanticSceneGraph(entities, tuple(containment) + labels, "ui-root")


def test_order_planner_creates_complete_six_step_plan() -> None:
    planner = NorthwindOrderPlanner()
    plan = planner.create_plan(planner.goal(REQUEST), _graph())

    assert plan.planner_name == "deterministic-northwind-order-planner"
    assert [step.step_id for step in plan.steps] == [
        "enter-customer",
        "enter-employee",
        "enter-shipper",
        "enter-product",
        "enter-unit-price",
        "enter-quantity",
    ]
    assert all(step.action == ActionType.TYPE for step in plan.steps)
    assert all(step.target.observed_name is None for step in plan.steps)
    assert plan.steps[0].target.anchor_key.startswith("northwind.order-entry/")
    assert "northwind.current-order-line[0]" in plan.steps[3].target.anchor_key
    assert [step.value for step in plan.steps] == ["ALFKI", "1", "1", "1", "18", "5"]
    assert len(plan.steps[-1].postconditions) == 6


def test_order_planner_resumes_after_completed_visible_fields() -> None:
    planner = NorthwindOrderPlanner()
    plan = planner.create_plan(planner.goal(REQUEST), _graph(entered_fields=3))

    assert [step.step_id for step in plan.steps] == [
        "enter-product",
        "enter-unit-price",
        "enter-quantity",
    ]
    assert len(plan.steps[1].postconditions) == 1
    assert plan.steps[1].postconditions[0].kind == ConditionKind.NUMERIC_EQUALS


def test_currency_postcondition_accepts_localized_access_value() -> None:
    planner = NorthwindOrderPlanner()
    graph = _graph(entered_fields=4)
    unit_price = graph.entities["field-e"]
    graph.entities["field-e"] = SceneEntity(
        unit_price.entity_id,
        unit_price.kind,
        unit_price.role,
        unit_price.name,
        unit_price.bounds,
        unit_price.enabled,
        unit_price.source_id,
        {"value": "18,00 €"},
    )
    plan = planner.create_plan(planner.goal(REQUEST), graph)

    assert [step.step_id for step in plan.steps] == ["enter-quantity"]


def test_order_planner_recognizes_verified_completion() -> None:
    planner = NorthwindOrderPlanner()
    graph = _graph(complete=True)
    plan = planner.create_plan(planner.goal(REQUEST), graph)

    assert plan.complete
    assert plan.goal_satisfied(graph)


def test_order_request_rejects_invalid_quantity_or_price() -> None:
    with pytest.raises(ValueError):
        NorthwindOrderRequest("ALFKI", "1", "1", "1", "0", "18")
    with pytest.raises(ValueError):
        NorthwindOrderRequest("ALFKI", "1", "1", "1", "5", "-1")


def test_unknown_interface_mode_masks_input_identity_and_parent_hint(monkeypatch) -> None:
    nodes = (
        DOMNode(
            "txtCustomerID",
            "control",
            "textbox",
            "Customer ID",
            Rect(100, 40, 180, 24),
            attributes={"automation_id": "txtCustomerID"},
            parent_id="order-form",
        ),
        DOMNode(
            "customer-label",
            "text",
            "text",
            "Customer ID",
            Rect(10, 40, 80, 24),
            parent_id="order-form",
        ),
    )
    monkeypatch.setattr(
        AccessDesktopEnvironment,
        "_uia_nodes",
        lambda self, origin, size: nodes,
    )
    environment = object.__new__(NorthwindOrderEnvironment)
    environment.mask_control_identity = True

    masked = environment._uia_nodes((0, 0), (400, 300))

    input_node = next(node for node in masked if node.role == "textbox")
    assert input_node.node_id == "access-opaque-input-1"
    assert input_node.name == "Input 1"
    assert input_node.attributes["automation_id"] == ""
    assert input_node.parent_id is None
    assert next(node for node in masked if node.role == "text") == nodes[1]


def test_instruction_only_environment_exposes_no_database_state(tmp_path) -> None:
    source = tmp_path / "Northwind.mdb"
    source.write_bytes(b"benchmark fixture placeholder")
    environment = NorthwindOrderEnvironment(source, request=None)
    try:
        assert environment.request is None
        assert environment.state_provider is None
        assert environment.completion_check is None
    finally:
        environment.close()


def test_private_order_evaluator_accepts_numeric_database_formatting() -> None:
    expected = {
        "CustomerID": "ALFKI",
        "EmployeeID": "1",
        "ShipVia": "1",
        "ProductID": "1",
        "UnitPrice": "18",
        "Quantity": "5",
    }
    actual = {**expected, "OrderID": "11078", "UnitPrice": "18.00"}

    evaluation = NorthwindOrderEvaluator().evaluate(actual, expected)

    assert evaluation.success
    assert not evaluation.mismatches


def test_form_creation_retries_transient_access_server_fault(monkeypatch) -> None:
    class TransientAccess:
        def __init__(self) -> None:
            self.calls = 0

        def CreateForm(self):
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("transient RPC server fault")
            return "created-form"

    access = TransientAccess()
    monkeypatch.setattr("resilient_cua.northwind_order.time.sleep", lambda _: None)

    assert NorthwindOrderEnvironment._create_form(access) == "created-form"
    assert access.calls == 3
