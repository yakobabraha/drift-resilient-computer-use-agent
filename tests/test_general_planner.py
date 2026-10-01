from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.general_planner import (
    GeneralPlanDecision,
    GeneralPlannerConfig,
    GeneralPlanningError,
    GeneralPlanStepSpec,
    GeneralPlanValidator,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
    PlannerConditionSpec,
    PlannerContextSpec,
)
from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.models import Action, ActionType, DOMNode, Observation, Rect, Task
from resilient_cua.planning import (
    Condition,
    ConditionKind,
    ContextQuery,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
)
from resilient_cua.scene_graph import (
    SceneEntity,
    SceneRelation,
    SceneRelationType,
    SemanticSceneGraph,
)


FIELD = Rect(30, 25, 100, 30)


def test_planner_graph_payload_preserves_entity_and_relation_uncertainty() -> None:
    graph = _graph()
    entities = dict(graph.entities)
    entities["project-name"] = replace(
        entities["project-name"],
        confidence=0.73,
    )
    relations = (
        SceneRelation(
            "root",
            SceneRelationType.CONTAINS,
            "project-name",
            0.61,
            "geometric-test",
        ),
    )
    uncertain = SemanticSceneGraph(entities, relations, graph.root_id)
    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(responses=None),
        config=GeneralPlannerConfig(validation_retries=0),
    )

    payload = planner._graph_payload(uncertain)

    project = next(
        entity
        for entity in payload["entities"]
        if entity["entity_id"] == "project-name"
    )
    assert project["confidence"] == 0.73
    relation = next(
        edge for edge in payload["relations"] if edge["target"] == "project-name"
    )
    assert relation["confidence"] == 0.61
    assert relation["evidence"] == "geometric-test"


def _graph(value: str = "", saved: str = "false") -> SemanticSceneGraph:
    entities = {
        "root": SceneEntity(
            "root", HierarchyNodeKind.SCREEN, "screen", "Desktop",
            Rect(0, 0, 200, 120), True, None, {},
        ),
        "project-name": SceneEntity(
            "project-name", HierarchyNodeKind.CONTROL, "textbox", "Project name",
            FIELD, True, "project-name", {"value": value},
        ),
        "save": SceneEntity(
            "save", HierarchyNodeKind.CONTROL, "button", "Save",
            Rect(140, 25, 45, 30), True, "save", {},
        ),
        "status": SceneEntity(
            "status", HierarchyNodeKind.STATUS, "status",
            "Saved" if saved == "true" else "Ready",
            Rect(30, 75, 100, 20), True, "status", {"saved": saved},
        ),
    }
    return SemanticSceneGraph(entities, (), "root")


def _masked_access_graph(value: str = "") -> SemanticSceneGraph:
    entities = {
        "root": SceneEntity(
            "root", HierarchyNodeKind.SCREEN, "screen", "Access",
            Rect(0, 0, 500, 300), True, None, {},
        ),
        "order-form": SceneEntity(
            "order-form", HierarchyNodeKind.FORM, "form", "Order Entry",
            Rect(20, 20, 450, 250), True, "order-form", {},
        ),
        "customer-group": SceneEntity(
            "customer-group", HierarchyNodeKind.FIELD_GROUP, "fieldgroup",
            "Customer ID", Rect(40, 60, 300, 30), True, None,
            {"grouping-rule": "same-row-proximity"},
        ),
        "customer-label": SceneEntity(
            "customer-label", HierarchyNodeKind.LABEL, "text", "Customer ID",
            Rect(40, 60, 100, 30), True, "customer-label", {},
        ),
        "access-opaque-input-8": SceneEntity(
            "access-opaque-input-8", HierarchyNodeKind.CONTROL, "textbox",
            "Input 8", Rect(150, 60, 190, 30), True, "access-opaque-input-8",
            {"identity-masked": "true", "value": value},
        ),
    }
    relations = (
        SceneRelation("root", SceneRelationType.CONTAINS, "order-form", 1.0),
        SceneRelation(
            "order-form", SceneRelationType.CONTAINS, "customer-group", 0.95
        ),
        SceneRelation(
            "customer-group", SceneRelationType.CONTAINS, "customer-label", 1.0
        ),
        SceneRelation(
            "customer-group", SceneRelationType.CONTAINS,
            "access-opaque-input-8", 1.0,
        ),
        SceneRelation(
            "customer-label", SceneRelationType.LABELS,
            "access-opaque-input-8", 0.98,
        ),
    )
    return SemanticSceneGraph(entities, relations, "root")


def _completion(value: str = "Atlas") -> dict[str, str]:
    return {
        "kind": "property_equals",
        "semantic_name": "Project name",
        "semantic_id": "project.name",
        "entity_id": "project-name",
        "property_name": "value",
        "expected_value": value,
    }


def _type_step(value: str = "Atlas") -> GeneralPlanStepSpec:
    return GeneralPlanStepSpec(
        step_id="enter-project-name",
        semantic_id="project.name",
        action="type",
        semantic_target="Project name",
        target_entity_id="project-name",
        target_role="textbox",
        observed_target="Project name",
        value=value,
        confidence=0.93,
        rationale="Enter the requested project name",
    )


def _plan_decision(value: str = "Atlas") -> GeneralPlanDecision:
    return GeneralPlanDecision(
        status="plan",
        steps=[_type_step(value)],
        completion_conditions=[_completion(value)],
        confidence=0.93,
        rationale="Enter the requested project name",
    )


def test_natural_language_goal_preserves_arbitrary_instruction() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Create a project named Atlas and save it."
    )
    assert goal.name == "natural_language_task"
    assert goal.instruction == "Create a project named Atlas and save it."
    assert goal.parameters == {}


def test_validator_rejects_destructive_target_not_authorized_by_instruction() -> None:
    graph = _graph()
    entities = dict(graph.entities)
    entities["delete"] = SceneEntity(
        "delete",
        HierarchyNodeKind.CONTROL,
        "button",
        "Delete project",
        Rect(140, 65, 45, 30),
        True,
        "delete",
        {"data-safety-risk": "destructive"},
    )
    dangerous_graph = SemanticSceneGraph(entities, graph.relations, graph.root_id)
    saved = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Save status",
        semantic_id="project.status",
        entity_id="status",
        property_name="saved",
        expected_value="true",
    )
    decision = GeneralPlanDecision(
        status="plan",
        steps=[
            GeneralPlanStepSpec(
                step_id="dangerous-substitution",
                semantic_id="project.save",
                action="click",
                semantic_target="Save project",
                target_entity_id="delete",
                observed_target="Delete project",
                postconditions=[saved],
                confidence=0.9,
                rationale="Mistakenly use Delete instead of Save",
            )
        ],
        completion_conditions=[saved],
        confidence=0.9,
        rationale="Unsafe proposal",
    )
    goal = NaturalLanguageGoalInterpreter().interpret("Save the current project.")

    with pytest.raises(GeneralPlanningError, match="destructive target"):
        GeneralPlanValidator().validate(goal, dangerous_graph, decision)


def test_validator_builds_whole_plan_with_stable_semantic_anchor_id() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Create a project named Atlas and save it."
    )
    plan = GeneralPlanValidator().validate(goal, _graph(), _plan_decision())
    step = plan.steps[0]
    assert step.target.entity_id == "project-name"
    assert step.target.semantic_name == "project.name"
    assert step.target.display_name == "Project name"
    assert step.value == "Atlas"
    assert step.postconditions[0].property_name == "value"
    assert step.planner_confidence == 0.93
    assert plan.goal_conditions[0].query.semantic_name == "project.name"


def test_terminal_click_is_verified_against_goal_conditions() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter Atlas as the project name and save the project."
    )
    saved = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Save status",
        semantic_id="project.status",
        entity_id="status",
        property_name="saved",
        expected_value="true",
    )
    brittle_paraphrase = PlannerConditionSpec(
        kind="name_contains",
        semantic_name="Save status",
        semantic_id="project.status",
        entity_id="status",
        expected_value="Saved project successfully",
    )
    decision = GeneralPlanDecision(
        status="plan",
        steps=[
            _type_step(),
            GeneralPlanStepSpec(
                step_id="save-project",
                semantic_id="project.save",
                action="click",
                semantic_target="Save",
                target_entity_id="save",
                observed_target="Save",
                postconditions=[saved, brittle_paraphrase],
                confidence=0.94,
                rationale="Save the completed project",
            ),
        ],
        completion_conditions=[brittle_paraphrase],
        confidence=0.94,
        rationale="Enter the value and save it",
    )

    plan = GeneralPlanValidator().validate(goal, _graph(), decision)

    assert plan.steps[-1].postconditions == plan.goal_conditions
    assert plan.steps[-1].postconditions[0].property_name == "saved"
    assert plan.steps[-1].postconditions[0].expected_value == "true"


def test_type_step_uses_intrinsic_target_value_postcondition() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter Atlas into the project name field."
    )
    misleading = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Save status",
        semantic_id="project.status",
        entity_id="status",
        property_name="saved",
        expected_value="true",
    )
    step = _type_step().model_copy(
        update={"preconditions": [misleading], "postconditions": [misleading]}
    )
    decision = _plan_decision().model_copy(update={"steps": [step]})

    plan = GeneralPlanValidator().validate(goal, _graph(), decision)

    effect = plan.steps[0].postconditions[0]
    assert len(plan.steps[0].postconditions) == 1
    assert effect.query.semantic_name == "project.name"
    assert effect.property_name == "value"
    assert effect.expected_value == "Atlas"
    assert len(plan.steps[0].preconditions) == 3
    assert plan.goal_conditions == plan.steps[0].postconditions


def test_validator_rejects_unreachable_completion_condition() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter Atlas into the project name field and save the project."
    )
    saved = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Save status",
        semantic_id="project.status",
        entity_id="status",
        property_name="saved",
        expected_value="true",
    )
    decision = _plan_decision().model_copy(
        update={"completion_conditions": [saved]}
    )

    with pytest.raises(GeneralPlanningError, match="no producing plan step"):
        GeneralPlanValidator().validate(goal, _graph(), decision)


def test_numeric_display_uses_locale_tolerant_intrinsic_postcondition() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter 18 into the unit price field."
    )

    plan = GeneralPlanValidator().validate(
        goal,
        _graph("$0,00"),
        _plan_decision("18"),
    )

    effect = plan.steps[0].postconditions[0]
    assert effect.kind == ConditionKind.NUMERIC_EQUALS
    assert effect.evaluate(_graph("$18,00"))


def test_validator_rejects_invented_text_and_entity_ids() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret("Create project Atlas")
    with pytest.raises(GeneralPlanningError, match="not explicitly authorized"):
        GeneralPlanValidator().validate(goal, _graph(), _plan_decision("Secret"))

    unknown_step = _type_step().model_copy(update={"target_entity_id": "invented"})
    unknown = _plan_decision().model_copy(update={"steps": [unknown_step]})
    with pytest.raises(GeneralPlanningError, match="unknown entity_id"):
        GeneralPlanValidator().validate(goal, _graph(), unknown)


def test_validator_rejects_agent_use_of_masked_access_identity() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter ALFKI into the Customer ID field."
    )
    step = GeneralPlanStepSpec(
        step_id="enter-customer",
        semantic_id="order.customer",
        action="type",
        semantic_target="Customer ID",
        target_entity_id="access-opaque-input-8",
        value="ALFKI",
        confidence=0.9,
        rationale="Enter the requested customer identifier",
    )
    decision = GeneralPlanDecision(
        status="plan",
        steps=[step],
        completion_conditions=[
            {
                "kind": "property_equals",
                "semantic_name": "Customer ID",
                "semantic_id": "order.customer",
                "role": "textbox",
                "property_name": "value",
                "expected_value": "ALFKI",
            }
        ],
        confidence=0.9,
        rationale="Enter the requested value",
    )

    with pytest.raises(GeneralPlanningError, match="identity-masked"):
        GeneralPlanValidator().validate(goal, _masked_access_graph(), decision)


def test_general_plan_uses_label_and_context_instead_of_access_id() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter ALFKI into the Customer ID field."
    )
    context = PlannerContextSpec(
        semantic_name="Order Entry",
        semantic_id="order.entry",
        kind_hint="form",
    )
    condition = {
        "kind": "property_equals",
        "semantic_name": "Customer ID",
        "semantic_id": "order.customer",
        "role": "textbox",
        "contexts": [context.model_dump()],
        "property_name": "value",
        "expected_value": "ALFKI",
    }
    decision = GeneralPlanDecision(
        status="plan",
        steps=[
            GeneralPlanStepSpec(
                step_id="enter-customer",
                semantic_id="order.customer",
                action="type",
                semantic_target="Enter the customer ID in the order header",
                target_role="textbox",
                observed_target="Customer ID",
                target_contexts=[context],
                value="ALFKI",
                postconditions=[condition],
                confidence=0.94,
                rationale="Enter the requested customer identifier",
            )
        ],
        completion_conditions=[condition],
        confidence=0.94,
        rationale="Use the visible label and containing form",
    )

    plan = GeneralPlanValidator().validate(goal, _masked_access_graph(), decision)
    query = plan.steps[0].target
    matches = query.resolve_matches(_masked_access_graph())

    assert query.entity_id is None
    assert query.kind == HierarchyNodeKind.CONTROL
    assert query.anchor_key == "order.customer"
    assert matches[0].entity.entity_id == "access-opaque-input-8"
    assert matches[0].source == "graph-label+context"
    controller_step = ExecutionCoordinator._controller_step(plan.steps[0])
    assert controller_step.target == "Customer ID"
    assert controller_step.stable_target == "order.customer"


def test_anchor_identity_does_not_change_with_planner_context_wording() -> None:
    contextual = EntityQuery(
        "order.customer",
        contexts=(
            ContextQuery(
                "order.entry",
                kind=HierarchyNodeKind.FORM,
                description="Order entry",
            ),
        ),
    )
    context_free = EntityQuery("order.customer")

    assert contextual.anchor_key == context_free.anchor_key == "order.customer"


def test_blank_model_observed_name_uses_semantic_label_grounding() -> None:
    query = EntityQuery(
        "order.customer",
        kind=HierarchyNodeKind.CONTROL,
        role="textbox",
        observed_name="   ",
        description="Customer ID field",
    )

    matches = query.resolve_matches(_masked_access_graph())

    assert query.observed_name is None
    assert matches[0].entity.entity_id == "access-opaque-input-8"
    assert matches[0].source != "exact-query"


def test_visual_text_entry_prefers_label_relation_over_named_edge_box() -> None:
    graph = _masked_access_graph()
    entities = dict(graph.entities)
    entities["label-shaped-edge-box"] = SceneEntity(
        "label-shaped-edge-box",
        HierarchyNodeKind.CONTROL,
        "textbox",
        "Customer ID",
        Rect(40, 60, 80, 20),
        True,
        None,
        {"perception-sources": "edge-ui-detector,rapidocr"},
        0.9,
    )
    graph = SemanticSceneGraph(entities, graph.relations, graph.root_id)
    query = EntityQuery(
        "order.customer",
        kind=HierarchyNodeKind.CONTROL,
        role="textbox",
        observed_name="Customer ID",
        description="Customer ID field",
    )

    matches = query.resolve_matches(graph)

    assert matches[0].entity.entity_id == "access-opaque-input-8"
    assert matches[0].source.startswith("graph-label")


def test_postconditions_accept_exact_or_numeric_independent_ocr_candidates() -> None:
    graph = _graph()
    entities = dict(graph.entities)
    entities["project-name"] = replace(
        entities["project-name"],
        properties={
            "value": "Customer ID",
            "value-candidates": '["ALFKI", "Customer ID", "$18.00"]',
        },
    )
    graph = SemanticSceneGraph(entities, graph.relations, graph.root_id)
    query = EntityQuery("project.name", entity_id="project-name")

    assert Condition(
        ConditionKind.PROPERTY_EQUALS,
        query,
        property_name="value",
        expected_value="ALFKI",
    ).evaluate(graph)
    assert Condition(
        ConditionKind.NUMERIC_EQUALS,
        query,
        property_name="value",
        expected_value="18",
    ).evaluate(graph)
    assert not Condition(
        ConditionKind.PROPERTY_EQUALS,
        query,
        property_name="value",
        expected_value="1",
    ).evaluate(graph)


def test_postcondition_correlates_active_ocr_from_overlapping_changed_frame() -> None:
    graph = _graph()
    entities = dict(graph.entities)
    entities["project-name"] = replace(
        entities["project-name"],
        bounds=Rect(30, 25, 100, 30),
        properties={"value": "Project name"},
    )
    entities["active-inner-frame"] = SceneEntity(
        "active-inner-frame",
        HierarchyNodeKind.CONTROL,
        "textbox",
        "",
        Rect(31, 26, 98, 45),
        True,
        None,
        {
            "value": "ALFKI",
            "value-candidates": '["ALFKI"]',
            "active-perception-bounds": "30,25,100,30",
        },
    )
    graph = SemanticSceneGraph(entities, graph.relations, graph.root_id)
    condition = Condition(
        ConditionKind.PROPERTY_EQUALS,
        EntityQuery("project.name", entity_id="project-name"),
        property_name="value",
        expected_value="ALFKI",
    )

    assert condition.evaluate(graph)

    unrelated = replace(
        entities["active-inner-frame"],
        properties={
            **entities["active-inner-frame"].properties,
            "active-perception-bounds": "150,80,30,20",
        },
    )
    graph = SemanticSceneGraph(
        {**entities, "active-inner-frame": unrelated},
        graph.relations,
        graph.root_id,
    )
    assert not condition.evaluate(graph)


def test_validator_relaxes_incorrect_context_only_for_unambiguous_target() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter ALFKI into the Customer ID field."
    )
    wrong_context = PlannerContextSpec(
        semantic_name="Unrelated form",
        semantic_id="unrelated.form",
        kind_hint="form",
    )
    condition = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Customer ID",
        semantic_id="order.customer",
        role="textbox",
        observed_name="Customer ID",
        property_name="value",
        expected_value="ALFKI",
    )
    decision = GeneralPlanDecision(
        status="plan",
        steps=[
            GeneralPlanStepSpec(
                step_id="enter-customer",
                semantic_id="order.customer",
                action="type",
                semantic_target="Customer ID field",
                target_role="textbox",
                observed_target="Customer ID",
                target_contexts=[wrong_context],
                value="ALFKI",
                confidence=0.9,
                rationale="Enter the customer identifier",
            )
        ],
        completion_conditions=[condition],
        confidence=0.9,
        rationale="Enter the requested value",
    )

    plan = GeneralPlanValidator().validate(goal, _masked_access_graph(), decision)

    assert plan.steps[0].target.contexts == ()
    assert plan.steps[0].target.resolve(_masked_access_graph())[0].entity_id == (
        "access-opaque-input-8"
    )


def test_validator_relaxes_incorrect_role_for_unique_labelled_control() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter ALFKI into the Customer ID field."
    )
    condition = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Customer ID",
        semantic_id="order.customer",
        role="textbox",
        observed_name="Customer ID",
        property_name="value",
        expected_value="ALFKI",
    )
    decision = GeneralPlanDecision(
        status="plan",
        steps=[
            GeneralPlanStepSpec(
                step_id="enter-customer",
                semantic_id="order.customer",
                action="type",
                semantic_target="Customer ID field",
                target_role="combobox",
                observed_target="Customer ID",
                value="ALFKI",
                confidence=0.9,
                rationale="Enter the customer identifier",
            )
        ],
        completion_conditions=[condition],
        confidence=0.9,
        rationale="Enter the requested value",
    )

    plan = GeneralPlanValidator().validate(goal, _masked_access_graph(), decision)

    assert plan.steps[0].target.role is None
    assert plan.steps[0].target.resolve(_masked_access_graph())[0].entity_id == (
        "access-opaque-input-8"
    )


def test_validator_rejects_first_step_with_unsatisfied_precondition() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret("Save the project.")
    impossible = PlannerConditionSpec(
        kind="property_equals",
        semantic_name="Save status",
        semantic_id="project.status",
        entity_id="status",
        property_name="saved",
        expected_value="true",
    )
    step = GeneralPlanStepSpec(
        step_id="save-project",
        semantic_id="project.save",
        action="click",
        semantic_target="Save button",
        target_entity_id="save",
        preconditions=[impossible],
        postconditions=[impossible],
        confidence=0.9,
        rationale="Save the project",
    )
    decision = _plan_decision().model_copy(update={"steps": [step]})

    with pytest.raises(GeneralPlanningError, match="unsatisfied current preconditions"):
        GeneralPlanValidator().validate(goal, _graph(saved="false"), decision)


def test_general_condition_supports_localized_numeric_values() -> None:
    graph = _masked_access_graph(value="18,00 €")
    context = PlannerContextSpec(
        semantic_name="Order Entry",
        semantic_id="order.entry",
        kind_hint="form",
    )
    condition = PlannerConditionSpec(
        kind="numeric_equals",
        semantic_name="Customer ID",
        semantic_id="order.customer",
        role="textbox",
        contexts=[context],
        property_name="value",
        expected_value="18",
    ).to_condition()

    assert condition.evaluate(graph)


def test_planner_context_converts_human_ordinal_to_zero_based_graph_index() -> None:
    context = PlannerContextSpec(
        semantic_name="First order line",
        kind_hint="row",
        ordinal=1,
    )

    assert context.to_query().ordinal == 0
    with pytest.raises(ValueError):
        PlannerContextSpec(
            semantic_name="Invalid zero-based planner ordinal",
            kind_hint="row",
            ordinal=0,
        )


def test_completion_requires_current_scene_graph_evidence() -> None:
    goal = Goal("save-project", instruction="Save project Atlas")
    decision = GeneralPlanDecision(
        status="complete",
        completion_conditions=[
            {
                "kind": "property_equals",
                "semantic_name": "Save status",
                "semantic_id": "project.status",
                "entity_id": "status",
                "property_name": "saved",
                "expected_value": "true",
            }
        ],
        confidence=0.98,
        rationale="The visible status reports the project is saved",
    )
    with pytest.raises(GeneralPlanningError, match="without satisfied"):
        GeneralPlanValidator().validate(goal, _graph(saved="false"), decision)
    assert GeneralPlanValidator().validate(goal, _graph(saved="true"), decision).complete


class _FakeResponses:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            output_parsed=self.decisions.pop(0),
            usage=SimpleNamespace(input_tokens=20, output_tokens=8),
        )


def test_model_planner_retries_after_local_validation_failure() -> None:
    responses = _FakeResponses([_plan_decision("invented secret"), _plan_decision()])
    planner = OpenAIGeneralPlanner(
        model="test-model",
        client=SimpleNamespace(responses=responses),
        config=GeneralPlannerConfig(validation_retries=1),
    )
    goal = NaturalLanguageGoalInterpreter().interpret("Create project Atlas")

    plan = planner.create_plan(goal, _graph())

    assert plan.steps[0].value == "Atlas"
    assert planner.calls == 2
    assert planner.validation_failures == 1
    assert "previous_proposal_rejected" in responses.calls[1]["input"][1]["content"]
    assert responses.calls[0]["text_format"] is GeneralPlanDecision
    assert responses.calls[0]["max_output_tokens"] == 8_000
    assert responses.calls[0]["reasoning"] == {"effort": "low"}
    assert planner.last_context_characters > 0


def test_graph_payload_prioritizes_masked_workspace_fields_and_is_compact() -> None:
    graph = _masked_access_graph()
    entities = dict(graph.entities)
    for index in range(120):
        entity_id = f"ribbon-{index}"
        entities[entity_id] = SceneEntity(
            entity_id,
            HierarchyNodeKind.CONTROL,
            "menuitem",
            f"Ribbon command {index}",
            Rect(index, 1, 10, 10),
            True,
            entity_id,
            {
                "automation_id": f"very-verbose-office-command-{index}",
                "class_name": "NetUIRibbonButton",
            },
        )
    compact_graph = SemanticSceneGraph(entities, graph.relations, graph.root_id)
    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(),
        config=GeneralPlannerConfig(max_entities=12),
    )

    payload = planner._graph_payload(compact_graph)
    masked = next(
        item
        for item in payload["entities"]
        if item["properties"].get("identity-masked") == "true"
    )

    assert masked["entity_id"] is None
    assert masked["name"] is None
    assert masked["properties"] == {"identity-masked": "true"}
    assert all("entity_id" not in ancestor for ancestor in masked["ancestors"])
    assert payload["truncated"] is True
    assert len(str(payload)) < 12_000


class _ProjectEnvironment:
    def __init__(self) -> None:
        self.value = ""
        self.step = 0

    def _observation(self) -> Observation:
        image = np.full((120, 200, 3), 245, dtype=np.uint8)
        image[FIELD.y:FIELD.y + FIELD.height, FIELD.x:FIELD.x + FIELD.width] = (
            40 if self.value else 210
        )
        return Observation(
            image,
            (
                DOMNode(
                    "project-name", "input", "textbox", "Project name", FIELD,
                    attributes={"value": self.value},
                ),
            ),
            float(self.step),
            self.step,
        )

    def reset(self, task: Task, seed: int = 0) -> Observation:
        del task, seed
        self.value = ""
        self.step = 0
        return self._observation()

    def observe(self) -> Observation:
        return self._observation()

    def execute(self, action: Action) -> bool:
        self.step += 1
        if action.kind == ActionType.TYPE and action.point == FIELD.center:
            self.value = action.text or ""
            return True
        return False

    def is_complete(self) -> bool:
        return self.value == "Atlas"


def test_general_planner_runs_one_whole_plan_without_per_action_replanning() -> None:
    responses = _FakeResponses([_plan_decision()])
    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(responses=responses),
        config=GeneralPlannerConfig(validation_retries=0),
    )
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        )
    )
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter Atlas into the project name field."
    )

    result = ExecutionCoordinator(planner, controller).run(_ProjectEnvironment(), goal)

    assert result.success
    assert result.plans_created == 1
    assert len(result.traces) == 1
    assert result.traces[0].accepted
    assert result.traces[0].semantic_target == "project.name"
    assert planner.calls == 1
    assert planner.history[0]["semantic_id"] == "project.name"
    assert planner.history[0]["accepted"] is True


def test_successful_validated_plan_is_reused_on_identical_next_episode() -> None:
    responses = _FakeResponses([_plan_decision()])
    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(responses=responses),
        config=GeneralPlannerConfig(
            validation_retries=0,
            reuse_validated_plans=True,
        ),
    )
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        )
    )
    coordinator = ExecutionCoordinator(planner, controller)
    goal = NaturalLanguageGoalInterpreter().interpret(
        "Enter Atlas into the project name field."
    )

    first = coordinator.run(_ProjectEnvironment(), goal)
    second = coordinator.run(_ProjectEnvironment(), goal)

    assert first.success and second.success
    assert planner.calls == 1
    assert planner.plan_cache_hits == 1
    assert planner.plan_cache_misses == 1
    assert second.plans_created == 1


def test_cached_plan_is_rejected_when_label_drift_makes_target_ambiguous() -> None:
    goal = Goal("enter-value", instruction="Enter Atlas in the original field")
    target = EntityQuery(
        "workspace.original",
        role="textbox",
        observed_name="Original field",
        enabled=True,
    )
    plan = Plan(
        goal,
        (
            PlanStep(
                "enter-original",
                ActionType.TYPE,
                target,
                "Atlas",
                preconditions=(Condition(ConditionKind.EXISTS, target),),
            ),
        ),
        "test-planner",
    )
    entities = {
        "root": SceneEntity(
            "root", HierarchyNodeKind.SCREEN, "screen", "Desktop",
            Rect(0, 0, 240, 140), True, None, {},
        ),
        "renamed-a": SceneEntity(
            "renamed-a", HierarchyNodeKind.CONTROL, "textbox", "Gamma",
            Rect(20, 20, 90, 25), True, "a", {},
        ),
        "renamed-b": SceneEntity(
            "renamed-b", HierarchyNodeKind.CONTROL, "textbox", "Delta",
            Rect(20, 60, 90, 25), True, "b", {},
        ),
    }
    drifted = SemanticSceneGraph(entities, (), "root")

    assert not OpenAIGeneralPlanner._cached_plan_is_compatible(plan, drifted)

    planner = OpenAIGeneralPlanner(
        client=SimpleNamespace(responses=_FakeResponses([]))
    )
    assert not planner._cached_plan_is_anchor_compatible(plan)
    planner.set_verified_anchor_keys(("workspace.original",))
    assert planner._cached_plan_is_anchor_compatible(plan)
