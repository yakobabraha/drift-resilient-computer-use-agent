from __future__ import annotations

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
)
from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.models import Action, ActionType, DOMNode, Observation, Rect, Task
from resilient_cua.planning import Goal
from resilient_cua.scene_graph import SceneEntity, SemanticSceneGraph


FIELD = Rect(30, 25, 100, 30)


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


def test_validator_rejects_invented_text_and_entity_ids() -> None:
    goal = NaturalLanguageGoalInterpreter().interpret("Create project Atlas")
    with pytest.raises(GeneralPlanningError, match="not explicitly authorized"):
        GeneralPlanValidator().validate(goal, _graph(), _plan_decision("Secret"))

    unknown_step = _type_step().model_copy(update={"target_entity_id": "invented"})
    unknown = _plan_decision().model_copy(update={"steps": [unknown_step]})
    with pytest.raises(GeneralPlanningError, match="unknown entity_id"):
        GeneralPlanValidator().validate(goal, _graph(), unknown)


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
    controller = HierarchicalHybridAgent(AgentConfig(confidence_threshold=0.25))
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
