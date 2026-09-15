from __future__ import annotations

import numpy as np

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.hierarchy import HierarchyNodeKind, VisualHierarchySynthesizer
from resilient_cua.models import (
    Action,
    ActionType,
    DOMNode,
    Observation,
    Rect,
    Task,
    TaskStep,
)
from resilient_cua.scene_graph import SceneRelationType, SemanticSceneGraphBuilder
from resilient_cua.world_model import StructuralMediator


def _node(
    node_id: str,
    tag: str,
    role: str,
    name: str,
    bounds: Rect,
    *,
    parent_id: str | None = None,
    attributes: dict[str, str] | None = None,
) -> DOMNode:
    return DOMNode(
        node_id,
        tag,
        role,
        name,
        bounds,
        attributes=attributes or {},
        parent_id=parent_id,
    )


def _invoice_observation(*, relocated: bool = False, popup: bool = True) -> Observation:
    dx = 90 if relocated else 0
    nodes = [
        _node(
            "invoice-card",
            "section",
            "section",
            "New supplier invoice",
            Rect(100 + dx, 50, 600, 650),
        ),
        _node(
            "invoice-form",
            "form",
            "form",
            "invoice form",
            Rect(130 + dx, 150, 540, 430),
            parent_id="invoice-card",
        ),
        _node(
            "data-field-vendor",
            "div",
            "div",
            "vendor",
            Rect(150 + dx, 180, 240, 90),
            parent_id="invoice-form",
            attributes={"data-field": "vendor"},
        ),
        _node(
            "vendor-label",
            "label",
            "label",
            "Vendor",
            Rect(160 + dx, 190, 90, 20),
            parent_id="data-field-vendor",
            attributes={"for": "vendor"},
        ),
        _node(
            "vendor",
            "input",
            "textbox",
            "Vendor",
            Rect(160 + dx, 220, 210, 35),
            parent_id="data-field-vendor",
        ),
        _node(
            "invoice-actions",
            "div",
            "div",
            "invoice actions",
            Rect(420 + dx, 500, 210, 60),
            parent_id="invoice-form",
            attributes={"data-testid": "invoice-actions"},
        ),
        _node(
            "submit-invoice",
            "button",
            "button",
            "Submit invoice",
            Rect(480 + dx, 510, 140, 40),
            parent_id="invoice-actions",
            attributes={"type": "submit"},
        ),
    ]
    if popup:
        nodes.extend(
            [
                _node(
                    "policy-dialog",
                    "section",
                    "dialog",
                    "Policy reminder",
                    Rect(250, 180, 400, 240),
                    attributes={"aria-modal": "true"},
                ),
                _node(
                    "dismiss-popup",
                    "button",
                    "button",
                    "Dismiss popup",
                    Rect(470, 350, 140, 40),
                    parent_id="policy-dialog",
                ),
            ]
        )
    return Observation(
        screenshot=np.zeros((800, 1000, 3), dtype=np.uint8),
        dom=tuple(nodes),
        timestamp=12.5,
        step_index=3,
        metadata={"title": "Invoice benchmark"},
    )


def test_hierarchy_preserves_declared_form_and_field_context() -> None:
    hierarchy = VisualHierarchySynthesizer().synthesize(_invoice_observation())

    assert hierarchy.root.kind == HierarchyNodeKind.SCREEN
    assert hierarchy.get("invoice-form").kind == HierarchyNodeKind.FORM
    assert hierarchy.get("data-field-vendor").kind == HierarchyNodeKind.GROUP
    assert hierarchy.get("vendor").kind == HierarchyNodeKind.CONTROL
    assert hierarchy.contains("invoice-form", "vendor")
    assert hierarchy.contains("invoice-card", "submit-invoice")
    assert hierarchy.get("vendor").grouping_confidence == 1.0


def test_hierarchy_infers_smallest_geometric_container_without_parent_hint() -> None:
    observation = _invoice_observation()
    nodes = tuple(
        DOMNode(
            node.node_id,
            node.tag,
            node.role,
            node.name,
            node.bounds,
            node.visible,
            node.enabled,
            node.attributes,
            None if node.node_id == "dismiss-popup" else node.parent_id,
        )
        for node in observation.dom
    )
    hierarchy = VisualHierarchySynthesizer().synthesize(
        Observation(
            observation.screenshot,
            nodes,
            observation.timestamp,
            observation.step_index,
            observation.metadata,
        )
    )

    dismiss = hierarchy.get("dismiss-popup")
    assert dismiss.parent_id == "policy-dialog"
    assert dismiss.grouping_confidence == 0.8

    graph = SemanticSceneGraphBuilder().build(hierarchy)
    containment = next(
        edge
        for edge in graph.relations
        if edge.source_id == "policy-dialog"
        and edge.relation == SceneRelationType.CONTAINS
        and edge.target_id == "dismiss-popup"
    )
    assert containment.confidence == 0.8
    assert containment.evidence == "geometric-containment"


def test_scene_graph_exposes_semantic_functional_and_blocking_relations() -> None:
    world = StructuralMediator().analyze(_invoice_observation())
    graph = world.scene_graph

    vendor = graph.find(role="textbox", name="Vendor", within="invoice-form")
    assert [entity.entity_id for entity in vendor] == ["vendor"]
    assert graph.contains("invoice-form", "vendor")
    assert [item.entity_id for item in graph.related(
        "vendor-label", SceneRelationType.LABELS
    )] == ["vendor"]
    assert [item.entity_id for item in graph.related(
        "submit-invoice", SceneRelationType.SUBMITS
    )] == ["invoice-form"]
    assert [item.entity_id for item in graph.blockers_of("vendor")] == [
        "policy-dialog"
    ]
    assert 0.0 < graph.get("vendor").confidence < 1.0
    label_edge = next(
        edge
        for edge in graph.relations
        if edge.source_id == "vendor-label"
        and edge.relation == SceneRelationType.LABELS
        and edge.target_id == "vendor"
    )
    assert 0.0 < label_edge.confidence < 1.0
    assert label_edge.evidence == "declared-label-for"
    assert all(0.0 <= edge.confidence <= 1.0 for edge in graph.relations)
    assert all(edge.evidence for edge in graph.relations)


def test_relocation_changes_coordinates_not_semantic_relations() -> None:
    mediator = StructuralMediator()
    stable = mediator.analyze(_invoice_observation(relocated=False, popup=False))
    moved = mediator.analyze(_invoice_observation(relocated=True, popup=False))

    assert stable.scene_graph.contains("invoice-form", "vendor")
    assert moved.scene_graph.contains("invoice-form", "vendor")
    assert stable.scene_graph.get("vendor").bounds != moved.scene_graph.get("vendor").bounds
    stable_relations = {
        (edge.source_id, edge.relation, edge.target_id)
        for edge in stable.scene_graph.relations
        if edge.relation in {
            SceneRelationType.CONTAINS,
            SceneRelationType.LABELS,
            SceneRelationType.SUBMITS,
        }
    }
    moved_relations = {
        (edge.source_id, edge.relation, edge.target_id)
        for edge in moved.scene_graph.relations
        if edge.relation in {
            SceneRelationType.CONTAINS,
            SceneRelationType.LABELS,
            SceneRelationType.SUBMITS,
        }
    }
    assert stable_relations == moved_relations


class _PopupReasoner:
    def reason(self, observation: Observation, step: TaskStep) -> Action:
        dismiss = next(node for node in observation.dom if node.node_id == "dismiss-popup")
        return Action(
            ActionType.CLICK,
            "Dismiss popup",
            dismiss.bounds.center,
            rationale="test-dismiss-blocker",
        )


class _WorldAwareEnvironment:
    def __init__(self) -> None:
        self.popup = True
        self.complete = False
        self.step_index = 0

    def _observation(self) -> Observation:
        original = _invoice_observation(popup=self.popup)
        return Observation(
            original.screenshot,
            original.dom,
            float(self.step_index),
            self.step_index,
            original.metadata,
        )

    def reset(self, task: Task, seed: int = 0) -> Observation:
        self.popup = True
        self.complete = False
        self.step_index = 0
        return self._observation()

    def observe(self) -> Observation:
        return self._observation()

    def execute(self, action: Action) -> bool:
        self.step_index += 1
        if action.target_id == "Dismiss popup" and self.popup:
            self.popup = False
            return True
        if (
            action.kind == ActionType.TYPE
            and action.target_id == "Vendor"
            and not self.popup
        ):
            self.complete = True
            return True
        return False

    def is_complete(self) -> bool:
        return self.complete


def test_scene_graph_blocker_inhibits_otherwise_eligible_reflex() -> None:
    task = Task("blocked", (TaskStep("Vendor", ActionType.TYPE, "ACME"),))
    agent = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
            max_steps=4,
        ),
        reasoner=_PopupReasoner(),
    )

    result = agent.run(_WorldAwareEnvironment(), task)

    assert result.success
    assert result.traces[0].confidence >= 0.25
    assert result.traces[0].path == "deliberate"
    assert result.traces[0].action.target_id == "Dismiss popup"
    assert result.traces[1].path == "fast_path"
