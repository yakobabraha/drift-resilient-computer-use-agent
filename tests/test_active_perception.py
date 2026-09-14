from __future__ import annotations

import numpy as np

from resilient_cua.active_perception import (
    ActivePerceptionConfig,
    ActivePerceptionPolicy,
)
from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.models import (
    Action,
    ActionType,
    DOMNode,
    FusedTarget,
    Observation,
    Rect,
    Task,
    TaskStep,
)
from resilient_cua.planning import (
    Condition,
    ConditionKind,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
)


TARGET = Rect(40, 25, 70, 30)
STATUS = Rect(15, 75, 120, 20)


def _observation(**metadata) -> Observation:
    return Observation(
        np.zeros((100, 160, 3), dtype=np.uint8),
        (),
        0.0,
        0,
        metadata,
    )


def _grounding(
    *,
    bounds: Rect | None = TARGET,
    uncertain: bool = False,
    conflicts: tuple[str, ...] = (),
) -> FusedTarget:
    return FusedTarget(
        "Save",
        bounds,
        0.3,
        0.8,
        0.0,
        "test",
        uncertain=uncertain,
        conflicts=conflicts,
    )


def test_policy_hovers_to_verify_ambiguous_semantics_once() -> None:
    policy = ActivePerceptionPolicy()
    step = TaskStep("Save", ActionType.CLICK)

    decision = policy.propose(
        _observation(),
        step,
        _grounding(uncertain=True, conflicts=("text-disagreement",)),
        observed_target="Ambiguous action",
        attempt=0,
        blocked=False,
    )

    assert decision is not None
    assert decision.action.kind == ActionType.HOVER
    assert decision.action.point == TARGET.center
    assert "text-disagreement" in decision.reason
    assert policy.propose(
        _observation(),
        step,
        _grounding(uncertain=True),
        observed_target="Ambiguous action",
        attempt=1,
        blocked=False,
    ) is None


def test_trusted_visual_anchor_skips_label_mismatch_hover() -> None:
    policy = ActivePerceptionPolicy()
    grounding = FusedTarget(
        "invoice.vendor",
        TARGET,
        0.96,
        0.45,
        0.96,
        "visual-structural-fusion",
    )

    decision = policy.propose(
        _observation(),
        TaskStep("Enter the supplier organisation", ActionType.TYPE, "ACME"),
        grounding,
        observed_target="Vendor",
        attempt=0,
        blocked=False,
        trusted_visual_anchor=True,
    )

    assert decision is None


def test_policy_waits_for_loading_and_scrolls_for_offscreen_target() -> None:
    policy = ActivePerceptionPolicy()
    step = TaskStep("Save", ActionType.CLICK)

    loading = policy.propose(
        _observation(loading=True),
        step,
        _grounding(bounds=None),
        observed_target=None,
        attempt=0,
        blocked=False,
    )
    scrolling = policy.propose(
        _observation(can_scroll_down=True),
        step,
        _grounding(bounds=None),
        observed_target=None,
        attempt=0,
        blocked=False,
    )

    assert loading is not None and loading.action.kind == ActionType.WAIT
    assert scrolling is not None and scrolling.action.kind == ActionType.SCROLL
    assert scrolling.action.scroll_delta == (0, 520)


def test_policy_never_bypasses_modal_blocker_or_attempt_budget() -> None:
    policy = ActivePerceptionPolicy(ActivePerceptionConfig(max_attempts_per_step=1))
    step = TaskStep("Save", ActionType.CLICK)
    assert policy.propose(
        _observation(), step, _grounding(uncertain=True),
        observed_target="Unknown", attempt=0, blocked=True,
    ) is None
    assert policy.propose(
        _observation(loading=True), step, _grounding(bounds=None),
        observed_target=None, attempt=1, blocked=False,
    ) is None


class RevealPlanner:
    status = EntityQuery("Save status", entity_id="save-status", role="status")
    saved = Condition(
        ConditionKind.PROPERTY_EQUALS,
        status,
        property_name="saved",
        expected_value="true",
    )

    def create_plan(self, goal, graph):
        if self.saved.evaluate(graph):
            return Plan(goal, (), "reveal-planner")
        return Plan(
            goal,
            (
                PlanStep(
                    "save",
                    ActionType.CLICK,
                    EntityQuery("Save", entity_id="save", role="button"),
                    postconditions=(self.saved,),
                ),
            ),
            "reveal-planner",
        )


class RevealingEnvironment:
    def __init__(self) -> None:
        self.revealed = False
        self.saved = False
        self.step = 0

    def _observation(self) -> Observation:
        image = np.full((110, 180, 3), 245, dtype=np.uint8)
        image[TARGET.y:TARGET.y + TARGET.height, TARGET.x:TARGET.x + TARGET.width] = 75
        image[TARGET.y + 4:TARGET.y + 8, TARGET.x + 8:TARGET.x + 60] = 220
        image[STATUS.y:STATUS.y + STATUS.height, STATUS.x:STATUS.x + STATUS.width] = (
            45 if self.saved else 210
        )
        if self.revealed:
            image[58:72, 45:130] = 25
        return Observation(
            image,
            (
                DOMNode(
                    "save", "button", "button",
                    "Save" if self.revealed else "Ambiguous action", TARGET,
                ),
                DOMNode(
                    "save-status", "div", "status",
                    "Saved" if self.saved else "Waiting", STATUS,
                    attributes={"saved": str(self.saved).lower()},
                ),
            ),
            float(self.step),
            self.step,
        )

    def reset(self, task: Task, seed: int = 0) -> Observation:
        del task, seed
        self.revealed = False
        self.saved = False
        self.step = 0
        return self._observation()

    def observe(self) -> Observation:
        return self._observation()

    def execute(self, action: Action) -> bool:
        self.step += 1
        if action.kind == ActionType.HOVER and action.point == TARGET.center:
            self.revealed = True
            return True
        if (
            action.kind == ActionType.CLICK
            and action.point == TARGET.center
            and action.target_id == "Save"
            and self.revealed
        ):
            self.saved = True
            return True
        return False

    def is_complete(self) -> bool:
        return self.saved


class ForbiddenSupervisor:
    def __init__(self) -> None:
        self.calls = 0

    def reason(self, observation, step):
        del observation, step
        self.calls += 1
        return Action(ActionType.FAIL, rationale="supervisor should not be needed")


def test_coordinator_reobserves_after_hover_then_executes_same_plan_step() -> None:
    supervisor = ForbiddenSupervisor()
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        ),
        reasoner=supervisor,
    )
    result = ExecutionCoordinator(RevealPlanner(), controller).run(
        RevealingEnvironment(),
        Goal("saved"),
    )

    assert result.success
    assert len(result.traces) == 2
    inspection, execution = result.traces
    assert inspection.path == "active_perception"
    assert inspection.epistemic_action
    assert inspection.action.kind == ActionType.HOVER
    assert inspection.information_gain_observed
    assert not inspection.accepted
    assert not inspection.anchor_updated
    assert execution.path == "fast_path"
    assert not execution.epistemic_action
    assert execution.accepted
    assert execution.anchor_updated
    assert supervisor.calls == 0


def test_anchor_learning_uses_pre_hover_rendering_for_same_target() -> None:
    before = _observation(rendering="normal")
    hovered = _observation(rendering="hovered")

    selected = ExecutionCoordinator._anchor_learning_observation(
        hovered,
        "Staff ID",
        (before, "Staff ID"),
    )

    assert selected is before


def test_anchor_learning_keeps_post_hover_rendering_for_revealed_target() -> None:
    before = _observation(rendering="hidden")
    revealed = _observation(rendering="revealed")

    selected = ExecutionCoordinator._anchor_learning_observation(
        revealed,
        "Save",
        (before, "Ambiguous action"),
    )

    assert selected is revealed
