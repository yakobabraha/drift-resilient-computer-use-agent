from __future__ import annotations

from dataclasses import dataclass

import pytest

from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.models import ActionType, Rect
from resilient_cua.plan_templates import (
    PlanTemplateError,
    ReusablePlanTemplatePlanner,
    VerifiedPlanTemplate,
)
from resilient_cua.planning import (
    Condition,
    ConditionKind,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
)
from resilient_cua.scene_graph import SceneEntity, SemanticSceneGraph


def _goal(value: str) -> Goal:
    return Goal(
        "natural_language_task",
        instruction=f"Enter {value!r} into the visible field and save it.",
    )


def _graph() -> SemanticSceneGraph:
    screen = SceneEntity(
            "screen",
            HierarchyNodeKind.SCREEN,
            "document",
            "Screen",
            Rect(0, 0, 200, 100),
            True,
            None,
            {},
        )
    field = SceneEntity(
            "field",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "Reference",
            Rect(10, 10, 100, 20),
            True,
            "field",
            {"value": ""},
        )
    return SemanticSceneGraph(
        entities={"screen": screen, "field": field},
        relations=(),
        root_id="screen",
    )


def _plan(value: str) -> Plan:
    goal = _goal(value)
    query = EntityQuery(
        "record.reference",
        entity_id="field",
        kind=HierarchyNodeKind.CONTROL,
        description="Reference",
    )
    effect = Condition(
        ConditionKind.PROPERTY_EQUALS,
        query,
        property_name="value",
        expected_value=value,
    )
    return Plan(
        goal,
        (
            PlanStep(
                "enter-reference",
                ActionType.TYPE,
                query,
                value=value,
                postconditions=(effect,),
            ),
        ),
        "model-planner",
        (effect,),
    )


def test_verified_template_rebinds_steps_and_semantic_conditions() -> None:
    template = VerifiedPlanTemplate.compile(
        _plan("FIRST-1"),
        {"reference": "FIRST-1"},
    )

    rebound = template.bind(
        _goal("SECOND-2"),
        {"reference": "SECOND-2"},
    )

    assert rebound.steps[0].value == "SECOND-2"
    assert rebound.steps[0].postconditions[0].expected_value == "SECOND-2"
    assert rebound.goal_conditions[0].expected_value == "SECOND-2"
    assert "verified-template" in rebound.planner_name


def test_reused_click_uses_exact_verified_effect_for_paraphrased_guard() -> None:
    source = _plan("FIRST-1")
    field_effect = source.steps[0].postconditions[0]
    paraphrased_guard = Condition(
        ConditionKind.NAME_CONTAINS,
        field_effect.query,
        expected_value="filled",
        description="Reference field is filled",
    )
    save = EntityQuery("record.save", entity_id="save", description="Save")
    intrinsic_guard = Condition(ConditionKind.ENABLED, save)
    source = Plan(
        source.goal,
        source.steps
        + (
            PlanStep(
                "save-record",
                ActionType.CLICK,
                save,
                preconditions=(paraphrased_guard, intrinsic_guard),
                postconditions=(Condition(ConditionKind.NOT_EXISTS, save),),
            ),
        ),
        source.planner_name,
        source.goal_conditions,
    )
    template = VerifiedPlanTemplate.compile(source, {"reference": "FIRST-1"})

    rebound = template.bind(_goal("SECOND-2"), {"reference": "SECOND-2"})

    click_guards = rebound.steps[1].preconditions
    assert click_guards[0].kind == ConditionKind.PROPERTY_EQUALS
    assert click_guards[0].expected_value == "SECOND-2"
    assert intrinsic_guard in click_guards


def test_template_compilation_rejects_ambiguous_record_values() -> None:
    with pytest.raises(PlanTemplateError, match="exactly one"):
        VerifiedPlanTemplate.compile(
            _plan("SAME"),
            {"first": "SAME", "second": "SAME"},
        )


@dataclass
class _BasePlanner:
    calls: int = 0

    def create_plan(self, goal, graph):
        del graph
        self.calls += 1
        value = goal.instruction.split("'")[1]
        return _plan(value)


def test_wrapper_promotes_only_successful_plan_and_calls_model_once() -> None:
    base = _BasePlanner()
    planner = ReusablePlanTemplatePlanner(base)
    first = _goal("FIRST-1")
    planner.set_bindings({"reference": "FIRST-1"})
    planner.start_episode(first)
    planner.create_plan(first, _graph())

    # A merely generated plan is not reusable until execution is verified.
    assert planner.template is None
    planner.finish_episode(first, True)
    assert planner.template is not None

    second = _goal("SECOND-2")
    planner.set_bindings({"reference": "SECOND-2"})
    planner.start_episode(second)
    rebound = planner.create_plan(second, _graph())
    planner.finish_episode(second, True)

    assert rebound.steps[0].value == "SECOND-2"
    assert base.calls == 1
    assert planner.template_cache_hits == 1


def test_failed_reused_episode_invalidates_template() -> None:
    base = _BasePlanner()
    planner = ReusablePlanTemplatePlanner(base)
    first = _goal("FIRST-1")
    planner.set_bindings({"reference": "FIRST-1"})
    planner.start_episode(first)
    planner.create_plan(first, _graph())
    planner.finish_episode(first, True)

    second = _goal("SECOND-2")
    planner.set_bindings({"reference": "SECOND-2"})
    planner.start_episode(second)
    planner.create_plan(second, _graph())
    planner.finish_episode(second, False)

    assert planner.template is None
    assert planner.template_invalidations == 1


def test_partial_exception_replan_is_not_compiled_as_batch_template() -> None:
    class PartialReplanPlanner(_BasePlanner):
        def replan(self, goal, graph, remaining_plan, reason):
            del graph, remaining_plan, reason
            query = EntityQuery("record.save", description="Save")
            return Plan(
                goal,
                (PlanStep("save-record", ActionType.CLICK, query),),
                "model-planner",
            )

    base = PartialReplanPlanner()
    planner = ReusablePlanTemplatePlanner(base)
    first = _goal("FIRST-1")
    planner.set_bindings({"reference": "FIRST-1"})
    planner.start_episode(first)
    planner.create_plan(first, _graph())
    planner.finish_episode(first, True)

    second = _goal("SECOND-2")
    planner.set_bindings({"reference": "SECOND-2"})
    planner.start_episode(second)
    reused = planner.create_plan(second, _graph())
    partial = planner.replan(second, _graph(), reused, "missing-effect")

    assert [step.step_id for step in partial.steps] == ["save-record"]
    assert planner.template is None
