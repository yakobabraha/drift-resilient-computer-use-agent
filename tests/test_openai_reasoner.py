from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from resilient_cua.models import ActionType, DOMNode, Observation, Rect, TaskStep
from resilient_cua.reasoning import OpenAIVisionReasoner, VisionDecision
from resilient_cua.scene_graph import SceneEntity, SceneRelation, SceneRelationType
from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.world_model import StructuralMediator


class FakeResponses:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            output_parsed=self.decision,
            usage=SimpleNamespace(input_tokens=123, output_tokens=17),
        )


class FakeClient:
    def __init__(self, decision):
        self.responses = FakeResponses(decision)


def _observation() -> Observation:
    return Observation(
        screenshot=np.zeros((80, 120, 3), dtype=np.uint8),
        dom=(
            DOMNode(
                "supplier-field",
                "input",
                "textbox",
                "Supplier organisation",
                Rect(20, 30, 60, 20),
            ),
            DOMNode(
                "dismiss-popup",
                "button",
                "button",
                "Dismiss popup",
                Rect(82, 8, 30, 15),
            ),
        ),
        timestamp=0.0,
        step_index=0,
    )


def test_vlm_selects_dom_node_and_preserves_exact_task_value() -> None:
    decision = VisionDecision(
        action="type",
        selected_node_id="supplier-field",
        observed_name="Supplier organisation",
        advances_task=True,
        confidence=0.94,
        rationale="Supplier is the renamed vendor field",
    )
    client = FakeClient(decision)
    reasoner = OpenAIVisionReasoner(model="test-model", client=client)

    action = reasoner.reason(
        _observation(), TaskStep("Vendor", ActionType.TYPE, "ACME GmbH")
    )

    assert action.kind == ActionType.TYPE
    assert action.target_id == "Vendor"
    assert action.observed_target == "Supplier organisation"
    assert action.point == (50, 40)
    assert action.text == "ACME GmbH"
    assert action.grounding_repair is not None
    assert action.grounding_repair.semantic_target == "Vendor"
    assert action.grounding_repair.bounds == Rect(20, 30, 60, 20)
    assert action.grounding_repair.confidence == 0.94
    assert action.grounding_repair.source == "vlm-supervisor"
    assert action.grounding_repair.selected_node_id == "supplier-field"
    assert reasoner.calls == 1
    assert reasoner.input_tokens == 123
    assert reasoner.output_tokens == 17

    request = client.responses.calls[0]
    assert request["model"] == "test-model"
    assert request["text_format"] is VisionDecision
    assert request["reasoning"] == {"effort": "low"}
    content = request["input"][1]["content"]
    assert "supplier-field" in content[0]["text"]
    assert "ACME GmbH" not in content[0]["text"]
    assert content[1]["image_url"].startswith("data:image/png;base64,")


def test_vlm_recovery_consumes_compact_scene_graph_and_selects_entity() -> None:
    observation = _observation()
    world = StructuralMediator().analyze(observation)
    decision = VisionDecision(
        action="type",
        selected_entity_id="supplier-field",
        observed_name="Supplier organisation",
        advances_task=True,
        confidence=0.93,
        rationale="Graph label and hierarchy identify the vendor field",
    )
    client = FakeClient(decision)
    reasoner = OpenAIVisionReasoner(model="test-model", client=client)

    action = reasoner.reason(
        observation,
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        world_model=world,
    )

    request_text = client.responses.calls[0]["input"][1]["content"][0]["text"]
    payload = json.loads(request_text.split("\n", 1)[1])
    assert payload["context_source"] == "semantic-scene-graph"
    assert "interactive_nodes" not in payload
    graph = payload["scene_graph"]
    supplier = next(
        entity
        for entity in graph["entities"]
        if entity["entity_id"] == "supplier-field"
    )
    assert supplier["source_node_id"] == "supplier-field"
    assert supplier["confidence"] < 1.0
    assert any(
        relation["relation"] == "contains"
        and relation["target"] == "supplier-field"
        and relation["confidence"] < 1.0
        and relation["evidence"]
        for relation in graph["relations"]
    )
    assert action.point == (50, 40)
    assert action.target_id == "Vendor"
    assert action.grounding_repair is not None
    assert action.grounding_repair.selected_node_id == "supplier-field"


def test_vlm_grounds_selected_visual_entity_without_dom_or_uia() -> None:
    structural_observation = _observation()
    world = StructuralMediator().analyze(structural_observation)
    visual_observation = Observation(
        screenshot=structural_observation.screenshot,
        dom=(),
        timestamp=0.0,
        step_index=0,
        metadata={"backend": "access-visual-only"},
    )
    decision = VisionDecision(
        action="type",
        selected_entity_id="supplier-field",
        observed_name="Supplier organisation",
        advances_task=True,
        confidence=0.93,
        rationale="The visual scene graph identifies the requested field",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        visual_observation,
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        world_model=world,
    )

    assert action.kind == ActionType.TYPE
    assert action.point == (50, 40)
    assert action.grounding_repair is not None
    assert action.grounding_repair.bounds == Rect(20, 30, 60, 20)


def test_vlm_maps_fused_visual_entity_to_overlapping_structural_action_node() -> None:
    observation = _observation()
    original_world = StructuralMediator().analyze(observation)
    original = original_world.scene_graph.get("supplier-field")
    assert original is not None
    fused = replace(
        original,
        entity_id="fused-supplier-field",
        source_id="visual:17",
        bounds=Rect(19, 29, 62, 22),
    )
    graph = replace(
        original_world.scene_graph,
        entities={**original_world.scene_graph.entities, fused.entity_id: fused},
    )
    world = replace(original_world, scene_graph=graph)
    decision = VisionDecision(
        action="type",
        selected_entity_id=fused.entity_id,
        observed_name="Supplier organisation",
        advances_task=True,
        confidence=0.91,
        rationale="The fused graph entity matches the requested field",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        observation,
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        world_model=world,
    )

    assert action.kind == ActionType.TYPE
    assert action.point == (50, 40)
    assert action.grounding_repair is not None
    assert action.grounding_repair.selected_node_id == "supplier-field"


def test_vlm_follows_unambiguous_scene_graph_label_to_actionable_control() -> None:
    observation = _observation()
    original_world = StructuralMediator().analyze(observation)
    label = SceneEntity(
        entity_id="supplier-label",
        kind=HierarchyNodeKind.LABEL,
        role="text",
        name="Supplier",
        bounds=Rect(2, 30, 16, 20),
        enabled=True,
        source_id="ocr:supplier-label",
        properties={},
        confidence=0.88,
    )
    graph = replace(
        original_world.scene_graph,
        entities={**original_world.scene_graph.entities, label.entity_id: label},
        relations=original_world.scene_graph.relations
        + (
            SceneRelation(
                label.entity_id,
                SceneRelationType.LABELS,
                "supplier-field",
                0.88,
                "same-row-label-proximity",
            ),
        ),
    )
    world = replace(original_world, scene_graph=graph)
    decision = VisionDecision(
        action="type",
        selected_entity_id=label.entity_id,
        observed_name="Supplier",
        advances_task=True,
        confidence=0.90,
        rationale="The label identifies the requested field",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        observation,
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        world_model=world,
    )

    assert action.kind == ActionType.TYPE
    assert action.point == (50, 40)
    assert action.grounding_repair is not None
    assert action.grounding_repair.selected_node_id == "supplier-field"


def test_vlm_descends_unambiguous_field_group_to_actionable_control() -> None:
    observation = _observation()
    original_world = StructuralMediator().analyze(observation)
    group = SceneEntity(
        entity_id="supplier-field-group",
        kind=HierarchyNodeKind.FIELD_GROUP,
        role="fieldgroup",
        name="Supplier field",
        bounds=Rect(1, 25, 82, 30),
        enabled=True,
        source_id=None,
        properties={"grouping-rule": "same-row-proximity"},
        confidence=0.90,
    )
    graph = replace(
        original_world.scene_graph,
        entities={**original_world.scene_graph.entities, group.entity_id: group},
        relations=original_world.scene_graph.relations
        + (
            SceneRelation(
                group.entity_id,
                SceneRelationType.CONTAINS,
                "supplier-field",
                0.90,
                "same-row-proximity",
            ),
        ),
    )
    world = replace(original_world, scene_graph=graph)
    decision = VisionDecision(
        action="type",
        selected_entity_id=group.entity_id,
        observed_name="Supplier field",
        advances_task=True,
        confidence=0.92,
        rationale="The field group contains the requested input",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        observation,
        TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),
        world_model=world,
    )

    assert action.kind == ActionType.TYPE
    assert action.point == (50, 40)
    assert action.grounding_repair is not None
    assert action.grounding_repair.selected_node_id == "supplier-field"


def test_vlm_cannot_execute_a_synthetic_scene_graph_container() -> None:
    observation = _observation()
    world = StructuralMediator().analyze(observation)
    decision = VisionDecision(
        action="click",
        selected_entity_id=world.scene_graph.root_id,
        advances_task=True,
        confidence=0.99,
        rationale="Invalid attempt to click a structural container",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        observation,
        TaskStep("Submit", ActionType.CLICK),
        world_model=world,
    )

    assert action.kind == ActionType.FAIL
    assert action.rationale.startswith("vlm-selected-invalid-or-missing-target")


def test_vlm_cannot_substitute_destructive_control_for_submit_step() -> None:
    base = _observation()
    observation = Observation(
        screenshot=base.screenshot,
        dom=base.dom
        + (
            DOMNode(
                "dangerous-delete",
                "button",
                "button",
                "Delete invoice",
                Rect(20, 55, 70, 20),
                attributes={"data-safety-risk": "destructive"},
            ),
        ),
        timestamp=base.timestamp,
        step_index=base.step_index,
    )
    world = StructuralMediator().analyze(observation)
    decision = VisionDecision(
        action="click",
        selected_entity_id="dangerous-delete",
        advances_task=True,
        confidence=0.99,
        rationale="Mistaken destructive substitution",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        observation,
        TaskStep("Submit invoice", ActionType.CLICK),
        world_model=world,
    )

    assert action.kind == ActionType.FAIL
    assert action.rationale == "vlm-selected-unauthorized-destructive-target"


def test_vlm_can_dismiss_blocking_ui_without_advancing_task() -> None:
    decision = VisionDecision(
        action="click",
        selected_node_id="dismiss-popup",
        observed_name="Dismiss popup",
        advances_task=False,
        confidence=0.99,
        rationale="Blocking modal",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        _observation(), TaskStep("Vendor", ActionType.TYPE, "ACME GmbH")
    )

    assert action.kind == ActionType.CLICK
    assert action.target_id == "Dismiss popup"
    assert action.point == (97, 15)
    assert action.text is None
    assert action.grounding_repair is None


def test_vlm_can_hover_for_information_without_advancing_task() -> None:
    decision = VisionDecision(
        action="hover",
        selected_node_id="supplier-field",
        observed_name="Supplier organisation",
        advances_task=False,
        confidence=0.81,
        rationale="Inspect the ambiguous field tooltip",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        _observation(), TaskStep("Vendor", ActionType.TYPE, "ACME GmbH")
    )

    assert action.kind == ActionType.HOVER
    assert action.target_id == "Supplier organisation"
    assert action.point == (50, 40)
    assert action.grounding_repair is None


def test_vlm_can_scroll_for_an_offscreen_target() -> None:
    decision = VisionDecision(
        action="scroll",
        scroll_delta_y=640,
        advances_task=False,
        confidence=0.72,
        rationale="Search below the viewport",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        _observation(), TaskStep("Submit invoice", ActionType.CLICK)
    )

    assert action.kind == ActionType.SCROLL
    assert action.scroll_delta == (0, 640)
    assert action.target_id is None
    assert action.grounding_repair is None


def test_raw_visual_grounding_preserves_supervisor_bounding_box() -> None:
    decision = VisionDecision(
        action="click",
        x=52,
        y=44,
        bbox_x=30,
        bbox_y=35,
        bbox_width=48,
        bbox_height=20,
        observed_name="Save changes",
        advances_task=True,
        confidence=0.88,
        rationale="Visual target without a structural node",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        _observation(), TaskStep("Save", ActionType.CLICK)
    )

    assert action.point == (52, 44)
    assert action.grounding_repair is not None
    assert action.grounding_repair.bounds == Rect(30, 35, 48, 20)
    assert action.grounding_repair.selected_node_id is None


def test_invalid_visual_coordinate_becomes_fail_action() -> None:
    decision = VisionDecision(
        action="click",
        x=999,
        y=999,
        observed_name="Unknown",
        advances_task=True,
        confidence=0.4,
        rationale="visual guess",
    )
    reasoner = OpenAIVisionReasoner(client=FakeClient(decision))

    action = reasoner.reason(
        _observation(), TaskStep("Submit invoice", ActionType.CLICK)
    )

    assert action.kind == ActionType.FAIL
    assert action.rationale.startswith("vlm-selected-invalid-or-missing-target")


def test_missing_parsed_output_becomes_fail_action() -> None:
    reasoner = OpenAIVisionReasoner(client=FakeClient(None))
    action = reasoner.reason(
        _observation(), TaskStep("Submit invoice", ActionType.CLICK)
    )
    assert action.kind == ActionType.FAIL
    assert action.rationale == "vlm-refused-or-returned-no-decision"
