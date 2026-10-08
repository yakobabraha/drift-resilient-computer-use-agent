"""Route each task action between the cached reflex path and deliberative visual recovery."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from .config import AgentConfig
from .models import (
    Action,
    ActionType,
    Anchor,
    EpisodeResult,
    FusedTarget,
    Observation,
    Rect,
    StepTrace,
    Task,
    TaskStep,
)
from .perception import AnchorCache, DOMTransducer, HybridPerception
from .reasoning import DeliberativeReasoner, OracleVLM
from .world_model import StructuralMediator, StructuralWorldModel


class Environment(Protocol):
    """Define the environment contract consumed by the agent controller."""
    def reset(self, task: Task, seed: int = 0) -> Observation: ...

    def observe(self) -> Observation: ...

    def execute(self, action: Action) -> bool: ...

    def is_complete(self) -> bool: ...


class ControlState(str, Enum):
    """Track the current task step, retries, and recovery state."""
    FAST_PATH = "fast_path"
    ACTIVE_PERCEPTION = "active_perception"
    DELIBERATE = "deliberate"
    RECOVER = "recover"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True)
class ActionDecision:
    """Grounding decision shared by legacy tasks and planned execution."""

    action: Action
    confidence: float
    path: str
    latency_ms: float
    bounds: Rect | None
    structural_confidence: float
    visual_anchor_confidence: float
    grounding_reason: str
    epistemic: bool = False
    active_perception_reason: str | None = None
    active_perception_attempt: int | None = None


class HierarchicalHybridAgent:
    """Select a verified anchor reflex or invoke deliberate grounding for one action."""
    def __init__(
        self,
        config: AgentConfig | None = None,
        reasoner: DeliberativeReasoner | None = None,
        structural_mediator: StructuralMediator | None = None,
    ):
        self.config = config or AgentConfig()
        self.reasoner = reasoner or OracleVLM()
        self.structural_mediator = structural_mediator or StructuralMediator()
        self.perception = HybridPerception(
            DOMTransducer(),
            AnchorCache(self.config),
            self.config,
            self.structural_mediator.affordance_integrator,
        )
        self.world_model: StructuralWorldModel | None = None

    def _deliberate(
        self,
        observation: Observation,
        step: TaskStep,
    ) -> tuple[Action, float]:
        """Ask the supervisor to repair grounding when the reflex predicate is not satisfied."""
        reason = self.reasoner.reason
        try:
            parameters = inspect.signature(reason).parameters.values()
            accepts_world_model = any(
                parameter.name == "world_model"
                or parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
        except (TypeError, ValueError):
            accepts_world_model = False
        if accepts_world_model:
            action = reason(
                observation,
                step,
                world_model=self.world_model,
            )
        else:
            # Compatibility boundary for deterministic test doubles and
            # external reasoners implementing the earlier two-argument API.
            action = reason(observation, step)
        measured = getattr(self.reasoner, "last_latency_ms", None)
        latency = float(measured) if measured is not None else self.config.vlm_latency_ms
        return action, latency

    def _blocked_by_world_model(self, bounds: Rect | None) -> bool:
        """Use the explicit graph to inhibit reflexes behind modal blockers."""
        if bounds is None or self.world_model is None:
            return False
        x, y = bounds.center
        candidates = [
            entity
            for entity in self.world_model.scene_graph.entities.values()
            if (
                entity.role in DOMTransducer.INTERACTIVE_ROLES
                and entity.bounds.x <= x < entity.bounds.x + entity.bounds.width
                and entity.bounds.y <= y < entity.bounds.y + entity.bounds.height
            )
        ]
        if not candidates:
            return False
        target = min(
            candidates,
            key=lambda entity: entity.bounds.width * entity.bounds.height,
        )
        return bool(self.world_model.scene_graph.blockers_of(target.entity_id))

    @staticmethod
    def _anchor_bounds(
        observation: Observation,
        action: Action,
        fallback: Rect | None,
    ) -> Rect | None:
        """Accept an anchor only when its visual and semantic evidence clears the safety checks."""
        if action.point is not None:
            x, y = action.point
            candidates = [
                node
                for node in observation.dom
                if (
                    node.role in DOMTransducer.INTERACTIVE_ROLES
                    and node.enabled
                    and node.visible
                    and (
                        node.bounds.x <= x < node.bounds.x + node.bounds.width
                        and node.bounds.y <= y < node.bounds.y + node.bounds.height
                    )
                )
            ]
            if candidates:
                return min(
                    candidates,
                    key=lambda node: node.bounds.width * node.bounds.height,
                ).bounds
            if (
                fallback is not None
                and fallback.x <= x < fallback.x + fallback.width
                and fallback.y <= y < fallback.y + fallback.height
            ):
                # Screenshot-only reflex grounding already carries the
                # precise verified control rectangle. Do not replace it with
                # a generic point-centred box merely because no DOM node is
                # intentionally exposed.
                return fallback
            enclosing = [
                node.bounds
                for node in observation.dom
                if (
                    node.bounds.x <= x < node.bounds.x + node.bounds.width
                    and node.bounds.y <= y < node.bounds.y + node.bounds.height
                )
            ]
            if enclosing:
                return min(enclosing, key=lambda bounds: bounds.width * bounds.height)
            height, width = observation.screenshot.shape[:2]
            return Rect(x - 24, y - 16, 48, 32).clamp(width, height)
        return fallback

    def decide_action(
        self,
        observation: Observation,
        step: TaskStep,
        *,
        observed_target: str | None = None,
        force_deliberate: bool = False,
        recovery: bool = False,
        grounding: FusedTarget | None = None,
    ) -> ActionDecision:
        """Ground one semantic step through the reflex/supervisor hierarchy.

        Planning is intentionally outside this method.  The caller supplies
        the next semantic step and, when available, the label resolved by the
        current Semantic Scene Graph.  This keeps the fast executor reusable
        by both the legacy static task runner and the planning coordinator.
        """
        fused = grounding or self.perception.resolve(
            observation,
            step.stable_target,
            observed_target=observed_target,
        )
        if self.can_use_reflex(fused, force_deliberate=force_deliberate):
            action = Action(
                step.action,
                step.stable_target,
                fused.bounds.center,
                step.value,
                rationale=fused.reason,
                observed_target=observed_target,
            )
            return ActionDecision(
                action,
                fused.confidence,
                ControlState.FAST_PATH.value,
                self.config.fast_path_latency_ms,
                fused.bounds,
                fused.structural_confidence,
                fused.visual_confidence,
                fused.reason,
            )

        action, latency = self._deliberate(observation, step)
        path = ControlState.RECOVER if recovery else ControlState.DELIBERATE
        return ActionDecision(
            action,
            fused.confidence,
            path.value,
            latency,
            fused.bounds,
            fused.structural_confidence,
            fused.visual_confidence,
            fused.reason,
        )

    def can_use_reflex(
        self,
        fused: FusedTarget,
        *,
        force_deliberate: bool = False,
    ) -> bool:
        """Return the exact safety predicate for deterministic S1 execution.

        The coordinator uses this boundary to decide whether work stays on the
        thread-affine reflex loop or is submitted to the asynchronous System-2
        supervisor. ``decide_action`` uses the same predicate, preventing the
        scheduler and controller from disagreeing about the selected path.
        """
        reflex_blocked = self._blocked_by_world_model(fused.bounds)
        visual_anchor_eligible = (
            not self.config.require_visual_anchor_for_fast_path
            or fused.visual_confidence >= self.config.confidence_threshold
        )
        return bool(
            not force_deliberate
            and fused.bounds is not None
            and fused.confidence >= self.config.confidence_threshold
            and visual_anchor_eligible
            and not fused.uncertain
            and not fused.conflicts
            and not reflex_blocked
        )

    def learn_verified_action(
        self,
        semantic_target: str,
        observation: Observation,
        action: Action,
        fallback_bounds: Rect | None = None,
        *,
        source: str = "verified-action",
        context_bounds: Rect | None = None,
    ) -> Anchor | None:
        """Commit grounding only after the action's effect was verified."""
        if action.target_id != semantic_target:
            return None
        repair = action.grounding_repair
        if repair is not None and repair.semantic_target == semantic_target:
            bounds = repair.bounds
            confidence = repair.confidence
            source = repair.source
        else:
            bounds = self._anchor_bounds(observation, action, fallback_bounds)
            confidence = 1.0
        if bounds is None:
            return None
        return self.perception.reanchor(
            semantic_target,
            observation,
            bounds,
            confidence=confidence,
            source=source,
            # A verified VLM grounding is authoritative self-healing. It must
            # replace a stale visual template rather than be diluted by it.
            replace=repair is not None,
            context_bounds=context_bounds,
            mask_action_interior=action.kind == ActionType.TYPE,
            require_semantic_context=(
                action.kind == ActionType.TYPE and not observation.dom
            ),
        )

    def run(self, environment: Environment, task: Task, seed: int = 0) -> EpisodeResult:
        """Execute the legacy episode loop while recording path, confidence, and latency traces."""
        observation = environment.reset(task, seed)
        self.world_model = self.structural_mediator.analyze(observation)
        traces: list[StepTrace] = []
        task_cursor = 0
        attempts = 0
        while task_cursor < len(task.steps) and attempts < self.config.max_steps:
            step = task.steps[task_cursor]
            perturbed = bool(observation.metadata.get("perturbed"))
            decision = self.decide_action(observation, step)
            action = decision.action
            path = decision.path
            latency = decision.latency_ms

            success = environment.execute(action)
            attempts += 1
            traces.append(
                StepTrace(
                    attempts,
                    step.target,
                    action,
                    decision.confidence,
                    path,
                    success,
                    perturbed,
                    latency,
                )
            )
            if success:
                if action.target_id == step.stable_target:
                    truth = dict(observation.metadata.get("ground_truth", {}))
                    self.learn_verified_action(
                        step.stable_target,
                        observation,
                        action,
                        truth.get(step.target, decision.bounds),
                        source=path,
                    )
                    task_cursor += 1
            elif path == ControlState.FAST_PATH.value:
                # A false-positive fast action immediately invalidates its
                # effective confidence and delegates recovery to the reasoner.
                self.perception.anchors.invalidate(
                    step.stable_target,
                    "fast-action-failed",
                )
                recovery, recovery_latency = self._deliberate(observation, step)
                recovery_success = environment.execute(recovery)
                attempts += 1
                traces.append(
                    StepTrace(
                        attempts,
                        step.target,
                        recovery,
                        0.0,
                        ControlState.RECOVER.value,
                        recovery_success,
                        perturbed,
                        recovery_latency,
                    )
                )
                if recovery_success and recovery.target_id == step.stable_target:
                    truth = dict(observation.metadata.get("ground_truth", {}))
                    self.learn_verified_action(
                        step.stable_target,
                        observation,
                        recovery,
                        truth.get(step.target, decision.bounds),
                        source=ControlState.RECOVER.value,
                    )
                    task_cursor += 1
            observation = environment.observe()
            self.world_model = self.structural_mediator.analyze(observation)
        return EpisodeResult(task.name, environment.is_complete(), tuple(traces))


class PureVLMPolicy:
    """Provide the simulator-only policy that deliberates for every action."""
    def __init__(
        self,
        config: AgentConfig | None = None,
        reasoner: DeliberativeReasoner | None = None,
    ):
        self.config = config or AgentConfig()
        self.reasoner = reasoner or OracleVLM()

    def run(self, environment: Environment, task: Task, seed: int = 0) -> EpisodeResult:
        """Execute this policy and return its complete trace."""
        observation = environment.reset(task, seed)
        traces: list[StepTrace] = []
        cursor = 0
        for attempt in range(1, self.config.max_steps + 1):
            if cursor >= len(task.steps):
                break
            step = task.steps[cursor]
            action = self.reasoner.reason(observation, step)
            measured = getattr(self.reasoner, "last_latency_ms", None)
            latency = float(measured) if measured is not None else self.config.vlm_latency_ms
            success = environment.execute(action)
            traces.append(
                StepTrace(
                    attempt,
                    step.target,
                    action,
                    0.0,
                    ControlState.DELIBERATE.value,
                    success,
                    bool(observation.metadata.get("perturbed")),
                    latency,
                )
            )
            if success and action.target_id == step.stable_target:
                cursor += 1
            observation = environment.observe()
        return EpisodeResult(task.name, environment.is_complete(), tuple(traces))
