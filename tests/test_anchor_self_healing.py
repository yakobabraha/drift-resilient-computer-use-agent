from __future__ import annotations

import numpy as np

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.models import (
    Action,
    ActionType,
    DOMNode,
    GroundingRepair,
    Observation,
    Rect,
    Task,
    TaskStep,
)
from resilient_cua.perception import AnchorCache
from resilient_cua.planning import (
    Condition,
    ConditionKind,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
)


SAVE_GOAL = Goal("saved")
SAVE_BOUNDS = Rect(130, 45, 36, 24)
OLD_BOUNDS = Rect(20, 45, 36, 24)


def _paint_target(image: np.ndarray, bounds: Rect) -> None:
    image[
        bounds.y : bounds.y + bounds.height,
        bounds.x : bounds.x + bounds.width,
    ] = 70
    image[
        bounds.y + 4 : bounds.y + bounds.height - 4,
        bounds.x + 7 : bounds.x + bounds.width - 7,
    ] = 220
    image[
        bounds.y + 8 : bounds.y + bounds.height - 8,
        bounds.x + 13 : bounds.x + bounds.width - 13,
    ] = 15


class SavePlanner:
    status = EntityQuery("Save status", entity_id="save-status", role="status")
    saved = Condition(
        ConditionKind.PROPERTY_EQUALS,
        status,
        property_name="saved",
        expected_value="true",
    )

    def create_plan(self, goal, graph):
        if self.saved.evaluate(graph):
            return Plan(goal, (), "save-test-planner")
        # This query deliberately cannot resolve: the button exists only in
        # pixels. The global status postcondition remains independently
        # observable and can therefore verify the VLM-selected action.
        target = EntityQuery(
            "Save",
            role="button",
            observed_name="structurally unavailable save target",
        )
        return Plan(
            goal,
            (
                PlanStep(
                    "save",
                    ActionType.CLICK,
                    target,
                    postconditions=(self.saved,),
                ),
            ),
            "save-test-planner",
        )


class PixelOnlySaveEnvironment:
    def __init__(self, *, distractor: Rect | None = None) -> None:
        self.distractor = distractor
        self.saved = False
        self.step_index = 0

    def _image(self) -> np.ndarray:
        image = np.full((120, 210, 3), 245, dtype=np.uint8)
        _paint_target(image, SAVE_BOUNDS)
        if self.distractor is not None:
            _paint_target(image, self.distractor)
        # The application exposes a visible status response as well as the
        # semantic graph property. This lets ActionMonitor independently
        # verify visual proprioception before accepting the saved state.
        image[90:110, 10:110] = 45 if self.saved else 210
        return image

    def _observation(self) -> Observation:
        return Observation(
            self._image(),
            (
                DOMNode(
                    "save-status",
                    "div",
                    "status",
                    "Saved" if self.saved else "Waiting",
                    Rect(10, 90, 100, 20),
                    attributes={"saved": str(self.saved).lower()},
                ),
            ),
            float(self.step_index),
            self.step_index,
            {"perturbed": self.distractor is not None},
        )

    def reset(self, task: Task, seed: int = 0) -> Observation:
        del task, seed
        self.saved = False
        self.step_index = 0
        return self._observation()

    def observe(self) -> Observation:
        return self._observation()

    def execute(self, action: Action) -> bool:
        self.step_index += 1
        if action.kind != ActionType.CLICK or action.point is None:
            return False
        x, y = action.point
        correct = (
            SAVE_BOUNDS.x <= x < SAVE_BOUNDS.x + SAVE_BOUNDS.width
            and SAVE_BOUNDS.y <= y < SAVE_BOUNDS.y + SAVE_BOUNDS.height
        )
        if correct and action.target_id == "Save":
            self.saved = True
            return True
        return False

    def is_complete(self) -> bool:
        return self.saved


class RepairingSupervisor:
    last_latency_ms = 17.0

    def __init__(self) -> None:
        self.calls = 0

    def reason(self, observation: Observation, step) -> Action:
        del observation
        self.calls += 1
        return Action(
            step.action,
            step.target,
            SAVE_BOUNDS.center,
            step.value,
            rationale="supervisor-found-pixel-only-target",
            observed_target="Save changes",
            grounding_repair=GroundingRepair(
                semantic_target=step.target,
                observed_target="Save changes",
                bounds=SAVE_BOUNDS,
                confidence=0.97,
                source="test-vlm-supervisor",
            ),
        )


def _coordinator(supervisor: RepairingSupervisor):
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.9,
            require_visual_anchor_for_fast_path=True,
            template_search_radius=42,
        ),
        reasoner=supervisor,
    )
    return ExecutionCoordinator(SavePlanner(), controller)


class DelayedPixelOnlySaveEnvironment(PixelOnlySaveEnvironment):
    def __init__(self) -> None:
        super().__init__()
        self.pending_observations = 0

    def reset(self, task: Task, seed: int = 0) -> Observation:
        self.pending_observations = 0
        return super().reset(task, seed)

    def observe(self) -> Observation:
        if self.pending_observations > 0:
            self.pending_observations -= 1
            if self.pending_observations == 0:
                self.saved = True
        return self._observation()

    def execute(self, action: Action) -> bool:
        self.step_index += 1
        if action.kind != ActionType.CLICK or action.point is None:
            return False
        x, y = action.point
        if (
            SAVE_BOUNDS.x <= x < SAVE_BOUNDS.x + SAVE_BOUNDS.width
            and SAVE_BOUNDS.y <= y < SAVE_BOUNDS.y + SAVE_BOUNDS.height
            and action.target_id == "Save"
        ):
            self.pending_observations = 2
            return True
        return False


def test_verified_vlm_bounds_heal_unresolved_target_for_next_episode() -> None:
    supervisor = RepairingSupervisor()
    coordinator = _coordinator(supervisor)
    environment = PixelOnlySaveEnvironment()

    first = coordinator.run(environment, SAVE_GOAL)
    learned = coordinator.controller.perception.anchors.get("Save")
    second = coordinator.run(environment, SAVE_GOAL)

    assert first.success and second.success
    assert first.traces[0].path == "deliberate"
    assert first.traces[0].visual_anchor_confidence == 0.0
    assert first.traces[0].anchor_updated
    assert first.traces[0].anchor_version == 1
    assert learned is not None
    assert learned.last_bounds == SAVE_BOUNDS
    assert learned.source == "test-vlm-supervisor"
    assert learned.confidence == 0.97
    assert second.traces[0].path == "fast_path"
    assert second.traces[0].visual_anchor_confidence >= 0.9
    assert second.traces[0].confidence >= 0.9
    assert supervisor.calls == 1


def test_anchor_required_reflex_rejects_structural_only_grounding() -> None:
    supervisor = RepairingSupervisor()
    agent = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=True,
        ),
        reasoner=supervisor,
    )
    observation = Observation(
        np.full((120, 210, 3), 245, dtype=np.uint8),
        (
            DOMNode(
                "save-button",
                "button",
                "button",
                "Save",
                SAVE_BOUNDS,
            ),
        ),
        0.0,
        0,
    )

    decision = agent.decide_action(
        observation,
        TaskStep("Save", ActionType.CLICK),
    )

    # Structural evidence would have crossed the old 0.25 Access threshold,
    # but the paper-faithful mode cannot call it a reflex without an anchor.
    assert decision.confidence >= 0.25
    assert decision.visual_anchor_confidence == 0.0
    assert decision.path == "deliberate"
    assert supervisor.calls == 1


def test_verified_supervisor_repair_replaces_stale_template() -> None:
    cache = AnchorCache(AgentConfig(template_padding=0))
    old_screen = np.full((120, 210, 3), 245, dtype=np.uint8)
    new_screen = np.full((120, 210, 3), 245, dtype=np.uint8)
    _paint_target(old_screen, OLD_BOUNDS)
    _paint_target(new_screen, SAVE_BOUNDS)
    original = cache.learn("Save", old_screen, OLD_BOUNDS)

    repaired = cache.learn(
        "Save",
        new_screen,
        SAVE_BOUNDS,
        confidence=0.97,
        source="vlm-supervisor",
        replace=True,
    )

    assert original is not None and repaired is not None
    assert repaired.version == 2
    assert repaired.observations == 2
    assert np.array_equal(
        repaired.template,
        new_screen[
            SAVE_BOUNDS.y : SAVE_BOUNDS.y + SAVE_BOUNDS.height,
            SAVE_BOUNDS.x : SAVE_BOUNDS.x + SAVE_BOUNDS.width,
        ],
    )
    assert cache.locate("Save", new_screen).confidence > 0.99


def test_false_cached_reflex_is_invalidated_then_repaired() -> None:
    supervisor = RepairingSupervisor()
    coordinator = _coordinator(supervisor)
    bootstrap = np.full((120, 210, 3), 245, dtype=np.uint8)
    _paint_target(bootstrap, OLD_BOUNDS)
    original = coordinator.controller.perception.anchors.learn(
        "Save",
        bootstrap,
        OLD_BOUNDS,
        source="stale-bootstrap",
    )
    assert original is not None and original.version == 1

    result = coordinator.run(
        PixelOnlySaveEnvironment(distractor=OLD_BOUNDS),
        SAVE_GOAL,
    )
    repaired = coordinator.controller.perception.anchors.get("Save")
    supervisor_calls_after_repair = supervisor.calls
    reused = coordinator.run(PixelOnlySaveEnvironment(), SAVE_GOAL)

    assert result.success
    assert result.traces[0].path == "fast_path"
    assert not result.traces[0].accepted
    assert result.traces[0].anchor_invalidated
    assert result.traces[1].path == "recover"
    assert result.traces[1].accepted
    assert result.traces[1].anchor_updated
    assert result.traces[1].anchor_version == 2
    assert repaired is not None
    assert repaired.last_bounds == SAVE_BOUNDS
    assert repaired.version == 2
    assert repaired.source == "test-vlm-supervisor"
    assert reused.success
    assert reused.traces[0].path == "fast_path"
    assert reused.traces[0].visual_anchor_confidence >= 0.9
    assert supervisor.calls == supervisor_calls_after_repair


def test_action_monitor_reobserves_until_delayed_visual_and_semantic_effect() -> None:
    supervisor = RepairingSupervisor()
    result = _coordinator(supervisor).run(
        DelayedPixelOnlySaveEnvironment(),
        SAVE_GOAL,
    )

    assert result.success
    trace = result.traces[0]
    assert trace.command_delivered
    assert trace.visual_response_observed
    assert trace.semantic_effect_observed
    assert trace.monitor_observations == 2
    assert trace.accepted


def test_anchor_cache_round_trip_preserves_templates_and_version_ledger(
    tmp_path,
) -> None:
    config = AgentConfig(template_search_radius=40)
    cache = AnchorCache(config)
    image = np.full((100, 180, 3), 245, dtype=np.uint8)
    _paint_target(image, SAVE_BOUNDS)
    learned = cache.learn(
        "Save",
        image,
        SAVE_BOUNDS,
        confidence=0.91,
        source="vlm-supervisor",
    )
    transient = cache.learn("Transient", image, SAVE_BOUNDS)
    assert learned is not None and transient is not None
    assert cache.invalidate("Transient", "false-positive")

    path = cache.save(tmp_path / "anchors.npz")
    restored = AnchorCache.load(config, path)
    restored_anchor = restored.get("Save")
    assert restored.invalidations == {"Transient": "false-positive"}
    relearned = restored.learn("Transient", image, SAVE_BOUNDS)

    assert restored_anchor is not None
    assert np.array_equal(restored_anchor.template, learned.template)
    assert restored_anchor.last_bounds == SAVE_BOUNDS
    assert restored_anchor.version == 1
    assert restored_anchor.confidence == 0.91
    assert restored_anchor.source == "vlm-supervisor"
    assert restored.locate("Save", image).confidence > 0.99
    assert restored.invalidations == {}
    assert relearned is not None and relearned.version == 2
