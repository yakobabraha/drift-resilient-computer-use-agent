from __future__ import annotations

from dataclasses import replace

import numpy as np

from resilient_cua.hierarchy import HierarchyNodeKind, VisualHierarchySynthesizer
from resilient_cua.models import DOMNode, Observation, Rect
from resilient_cua.planning import ContextQuery, EntityQuery
from resilient_cua.scene_graph import (
    SceneRelationType,
    SemanticSceneGraph,
    SemanticSceneGraphBuilder,
)
from resilient_cua.semantic_grounding import SemanticEntityResolver


def _opaque_form_observation(*, duplicate_customer: bool = False) -> Observation:
    nodes = [
        DOMNode("form", "window", "form", "Order entry", Rect(0, 0, 700, 400)),
        DOMNode(
            "customer-label",
            "text",
            "text",
            "Customer ID",
            Rect(30, 60, 120, 30),
            parent_id="form",
        ),
        DOMNode(
            "opaque-17",
            "edit",
            "textbox",
            "Input 17",
            Rect(170, 60, 220, 30),
            parent_id="form",
        ),
        DOMNode(
            "employee-label",
            "text",
            "text",
            "Employee ID",
            Rect(30, 110, 120, 30),
            parent_id="form",
        ),
        DOMNode(
            "opaque-29",
            "edit",
            "textbox",
            "Input 29",
            Rect(170, 110, 220, 30),
            parent_id="form",
        ),
    ]
    if duplicate_customer:
        nodes.extend(
            [
                DOMNode(
                    "other-customer-label",
                    "text",
                    "text",
                    "Customer ID",
                    Rect(30, 160, 120, 30),
                    parent_id="form",
                ),
                DOMNode(
                    "opaque-41",
                    "edit",
                    "textbox",
                    "Input 41",
                    Rect(170, 160, 220, 30),
                    parent_id="form",
                ),
            ]
        )
    return Observation(
        np.zeros((400, 700, 3), dtype=np.uint8),
        tuple(nodes),
        timestamp=0.0,
        step_index=0,
        metadata={"backend": "test-uia"},
    )


def _graph(*, duplicate_customer: bool = False):
    observation = _opaque_form_observation(duplicate_customer=duplicate_customer)
    hierarchy = VisualHierarchySynthesizer().synthesize(observation)
    return SemanticSceneGraphBuilder().build(hierarchy)


def test_label_relation_uncertainty_attenuates_semantic_grounding() -> None:
    graph = _graph()
    original_edge = next(
        edge
        for edge in graph.relations
        if edge.relation == SceneRelationType.LABELS
        and edge.target_id == "opaque-17"
    )
    uncertain = SemanticSceneGraph(
        graph.entities,
        tuple(
            replace(edge, confidence=0.4, evidence="uncertain-test-label")
            if edge is original_edge
            else edge
            for edge in graph.relations
        ),
        graph.root_id,
    )
    # Disable the independent ambiguity guard so this test isolates relation
    # confidence propagation rather than intentionally failing closed.
    resolver = SemanticEntityResolver(threshold=0.1, ambiguity_margin=0.0)

    trusted_match = resolver.resolve(
        graph,
        intent="Customer",
        role="textbox",
        enabled=True,
    )[0]
    uncertain_match = resolver.resolve(
        uncertain,
        intent="Customer",
        role="textbox",
        enabled=True,
    )[0]

    assert uncertain_match.confidence < trusted_match.confidence
    assert "relation=0.400" in uncertain_match.evidence


def _order_grid_observation() -> Observation:
    nodes = [
        DOMNode("main", "window", "form", "Orders", Rect(0, 0, 700, 360)),
        DOMNode(
            "details",
            "window",
            "form",
            "Order details",
            Rect(20, 30, 650, 280),
            parent_id="main",
        ),
    ]
    for row, y in enumerate((80, 150)):
        nodes.extend(
            (
                DOMNode(
                    f"product-label-{row}",
                    "text",
                    "text",
                    "Product ID",
                    Rect(40, y, 85, 30),
                    parent_id="details",
                ),
                DOMNode(
                    f"product-input-{row}",
                    "edit",
                    "textbox",
                    f"Input {10 + row}",
                    Rect(135, y, 110, 30),
                    parent_id="details",
                ),
                DOMNode(
                    f"quantity-label-{row}",
                    "text",
                    "text",
                    "Quantity",
                    Rect(280, y, 70, 30),
                    parent_id="details",
                ),
                DOMNode(
                    f"quantity-input-{row}",
                    "edit",
                    "textbox",
                    f"Input {20 + row}",
                    Rect(360, y, 100, 30),
                    parent_id="details",
                ),
            )
        )
    return Observation(
        np.zeros((360, 700, 3), dtype=np.uint8),
        tuple(nodes),
        timestamp=0.0,
        step_index=0,
        metadata={"backend": "test-uia"},
    )


def test_scene_graph_infers_desktop_label_relation_from_geometry() -> None:
    graph = _graph()

    assert [
        entity.entity_id
        for entity in graph.related("customer-label", SceneRelationType.LABELS)
    ] == ["opaque-17"]


def test_visual_hierarchy_synthesizes_field_groups_and_aligned_rows() -> None:
    hierarchy = VisualHierarchySynthesizer().synthesize(_order_grid_observation())
    product = hierarchy.get("product-input-0")

    field_group = hierarchy.get(product.parent_id)
    row = hierarchy.get(field_group.parent_id)
    assert field_group.kind == HierarchyNodeKind.FIELD_GROUP
    assert field_group.name == "Product ID"
    assert field_group.attributes["grouping-rule"] == "same-row-proximity"
    assert row.kind == HierarchyNodeKind.ROW
    assert row.attributes["row-index"] == "0"
    assert {hierarchy.get(child).name for child in row.child_ids} == {
        "Product ID",
        "Quantity",
    }


def test_entity_query_resolves_intent_without_control_name() -> None:
    query = EntityQuery(
        "order.customer",
        role="textbox",
        description="Customer ID",
    )

    matches = query.resolve_matches(_graph())

    assert [match.entity.entity_id for match in matches] == ["opaque-17"]
    assert matches[0].source == "graph-label"
    assert matches[0].confidence > 0.9


def test_ambiguous_semantic_fields_fail_closed_for_supervisor_recovery() -> None:
    query = EntityQuery(
        "order.customer",
        role="textbox",
        description="Customer ID",
    )

    assert query.resolve(_graph(duplicate_customer=True)) == ()


def test_context_query_distinguishes_identical_fields_in_different_rows() -> None:
    observation = _order_grid_observation()
    hierarchy = VisualHierarchySynthesizer().synthesize(observation)
    graph = SemanticSceneGraphBuilder().build(hierarchy)
    query = EntityQuery(
        "order.product",
        role="textbox",
        description="Product ID",
        contexts=(
            ContextQuery(
                "order-details",
                kind=HierarchyNodeKind.FORM,
                description="Order details",
            ),
            ContextQuery("second-line", kind=HierarchyNodeKind.ROW, ordinal=1),
        ),
    )

    matches = query.resolve_matches(graph)

    assert [match.entity.entity_id for match in matches] == ["product-input-1"]
    assert matches[0].source == "graph-label+context"
    assert "Row 2" in matches[0].evidence


def test_verbose_planner_phrase_matches_concise_label_with_row_context() -> None:
    observation = _order_grid_observation()
    hierarchy = VisualHierarchySynthesizer().synthesize(observation)
    graph = SemanticSceneGraphBuilder().build(hierarchy)
    query = EntityQuery(
        "order.product",
        role="textbox",
        description="Product ID field for row 1 in the order line",
        contexts=(
            ContextQuery(
                "order-details",
                kind=HierarchyNodeKind.FORM,
                description="Order details",
            ),
            ContextQuery("first-line", kind=HierarchyNodeKind.ROW, ordinal=0),
        ),
    )

    matches = query.resolve_matches(graph)

    assert [match.entity.entity_id for match in matches] == ["product-input-0"]
    assert matches[0].source == "graph-label+context"
    assert matches[0].evidence.startswith("Product ID")


def test_stale_observed_name_and_context_relax_only_for_unique_label() -> None:
    query = EntityQuery(
        "order.customer",
        role="textbox",
        observed_name="Input 999",
        description="Customer ID field in the order form",
        contexts=(
            ContextQuery(
                "missing-pane",
                kind=HierarchyNodeKind.FORM,
                description="Unknown pane",
            ),
        ),
    )

    matches = query.resolve_matches(_graph())

    assert [match.entity.entity_id for match in matches] == ["opaque-17"]
    assert matches[0].source == "graph-label"
    assert query.resolve_matches(_graph(duplicate_customer=True)) == ()


def test_runtime_repair_retains_row_context_when_group_hint_is_stale() -> None:
    hierarchy = VisualHierarchySynthesizer().synthesize(_order_grid_observation())
    graph = SemanticSceneGraphBuilder().build(hierarchy)
    query = EntityQuery(
        "order.quantity",
        role="textbox",
        description="Quantity field for row 1 in the order line group",
        contexts=(
            ContextQuery(
                "stale-group",
                kind=HierarchyNodeKind.GROUP,
                description="Order line",
                ordinal=0,
            ),
            ContextQuery("first-line", kind=HierarchyNodeKind.ROW, ordinal=0),
        ),
    )

    matches = query.resolve_matches(graph)

    assert [match.entity.entity_id for match in matches] == ["quantity-input-0"]
    assert matches[0].source == "graph-label+context"
    assert "Row 1" in matches[0].evidence
