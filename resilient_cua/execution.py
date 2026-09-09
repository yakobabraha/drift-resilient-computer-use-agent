"""Closed-loop execution of semantic plans over the hybrid controller."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from .active_perception import ActivePerceptionPolicy
from .action_monitor import ActionEvidence, ActionMonitor
from .agent import (
    ActionDecision,
    ControlState,
    Environment,
    HierarchicalHybridAgent,
)
from .models import Action, EpisodeResult, Observation, StepTrace, Task, TaskStep
from .planning import Goal, Plan, PlanStep, Planner
from .world_model import StructuralWorldModel


_OBSERVED_TARGET_UNSET = object()


@dataclass(frozen=True)
class PlanExecutionTrace:
    """Auditable record of one closed-loop execution attempt."""

    attempt: int
    plan_revision: int
    plan_step_id: str
    semantic_target: str
    observed_target: str | None
    semantic_grounding_confidence: float
    semantic_grounding_source: str | None
    semantic_grounding_evidence: str | None
    action: Action
    confidence: float
    path: str
    preconditions_satisfied: bool
    command_delivered: bool
    visual_response_observed: bool
    semantic_effect_observed: bool
    target_change_score: float
    screen_change_score: float
    visual_change_score: float
    information_gain_observed: bool
    epistemic_action: bool
    active_perception_reason: str | None
    active_perception_attempt: int | None
    monitor_observations: int
    monitor_latency_ms: float
    failure_category: str | None
    accepted: bool
    anchor_invalidated: bool
    anchor_updated: bool
    anchor_version: int | None
    perturbed: bool
    latency_ms: float

    @property
    def action_succeeded(self) -> bool:
        """Compatibility alias for the command-delivery signal."""
        return self.command_delivered

    @property
    def postconditions_satisfied(self) -> bool:
        """Compatibility alias for the semantic-effect signal."""
        return self.semantic_effect_observed


@dataclass(frozen=True)
class PlanExecutionResult:
    goal: Goal
    success: bool
    plans_created: int
    final_plan: Plan
    traces: tuple[PlanExecutionTrace, ...]

    @property
    def latency_ms(self) -> float:
        return sum(trace.latency_ms for trace in self.traces)

    @property
    def monitor_latency_ms(self) -> float:
        return sum(trace.monitor_latency_ms for trace in self.traces)

    def as_episode_result(self, task_name: str | None = None) -> EpisodeResult:
        """Project the richer trace onto the existing evaluation contract."""
        return EpisodeResult(
            task_name or self.goal.name,
            self.success,
            tuple(
                StepTrace(
                    step=trace.attempt,
                    target=trace.semantic_target,
                    action=trace.action,
                    confidence=trace.confidence,
                    path=trace.path,
                    # An action counts as successful only when its declared
                    # semantic effect was observed, not merely when a click or
                    # keystroke was accepted by the environment.
                    success=trace.accepted,
                    perturbed=trace.perturbed,
                    latency_ms=trace.latency_ms,
                )
                for trace in self.traces
            ),
        )


class ExecutionObserver(Protocol):
    """Optional observability boundary for demos, logs, and experiments."""

    def plan_created(self, revision: int, plan: Plan) -> None: ...

    def attempt_completed(self, trace: PlanExecutionTrace) -> None: ...


class ExecutionCoordinator:
    """Execute a stored semantic plan and replan only on exceptions.

    Every action remains closed-loop: the coordinator re-observes, rebuilds
    the graph, and verifies postconditions. Successful verification advances
    the stored plan locally; it does not invoke the high-cost planner again.
    """

    def __init__(
        self,
        planner: Planner,
        controller: HierarchicalHybridAgent | None = None,
        action_monitor: ActionMonitor | None = None,
        active_perception: ActivePerceptionPolicy | None = None,
        replan_after_failures: int = 2,
    ) -> None:
        if replan_after_failures < 1:
            raise ValueError("replan_after_failures must be positive")
        self.planner = planner
        self.controller = controller or HierarchicalHybridAgent()
        self.action_monitor = action_monitor or ActionMonitor()
        self.active_perception = active_perception or ActivePerceptionPolicy()
        self.replan_after_failures = replan_after_failures
        self.world_model: StructuralWorldModel | None = None

    @staticmethod
    def _controller_step(
        step: PlanStep,
        observed_target: str | None | object = _OBSERVED_TARGET_UNSET,
    ) -> TaskStep:
        if observed_target is _OBSERVED_TARGET_UNSET:
            target = step.target.observed_name or step.target.display_name
        else:
            # During execution retain intent in the TaskStep and pass the
            # current label separately. Active perception needs both values
            # to detect label drift or ambiguous wording.
            target = step.target.display_name
        return TaskStep(
            # Resolved controls use their current wording. An unresolved
            # target uses semantic intent rather than a stale observed hint.
            target=target,
            action=step.action,
            value=step.value,
            anchor_id=step.target.anchor_key,
        )

    @staticmethod
    def _step_key(step: PlanStep) -> str:
        """Stable identity across exception-driven planner revisions."""
        return "|".join(
            (
                step.action.value,
                step.target.anchor_key,
                step.value or "",
            )
        )

    def _analyze(self, observation: Observation) -> StructuralWorldModel:
        world = self.controller.structural_mediator.analyze(observation)
        self.world_model = world
        self.controller.world_model = world
        return world

    def run(
        self,
        environment: Environment,
        goal: Goal,
        *,
        seed: int = 0,
        bootstrap_task: Task | None = None,
        observer: ExecutionObserver | None = None,
    ) -> PlanExecutionResult:
        """Pursue ``goal`` until its graph conditions hold or budget expires.

        ``bootstrap_task`` is only an adapter for environments whose reset or
        success checks still use the legacy static Task API.  Planning and
        progress are always governed by the Goal and Semantic Scene Graph.
        """
        reset_task = bootstrap_task or Task(goal.name, ())
        observation = environment.reset(reset_task, seed)
        world = self._analyze(observation)
        start_episode = getattr(self.planner, "start_episode", None)
        if callable(start_episode):
            start_episode(goal)
        plan = self.planner.create_plan(goal, world.scene_graph)
        plans_created = 1
        if observer is not None:
            observer.plan_created(plans_created, plan)
        traces: list[PlanExecutionTrace] = []
        recovery_step_key: str | None = None
        active_attempts: dict[str, int] = {}
        failed_attempts: dict[str, int] = {}

        while plan.steps and len(traces) < self.controller.config.max_steps:
            step = plan.steps[0]
            step_key = self._step_key(step)
            graph = world.scene_graph
            preconditions_satisfied = step.preconditions_satisfied(graph)
            resolved_matches = step.target.resolve_matches(graph)
            resolved = tuple(match.entity for match in resolved_matches)
            observed_target = resolved[0].name if resolved else None
            semantic_confidence = (
                resolved_matches[0].confidence if resolved_matches else 0.0
            )
            try:
                semantic_perception_confidence = float(
                    resolved[0].properties.get("perception-confidence", "1.0")
                )
            except (IndexError, ValueError):
                semantic_perception_confidence = 0.0
            graph_grounded = bool(
                resolved_matches
                and resolved_matches[0].source
                not in {
                    "exact-query",
                    "exact-properties",
                    "unique-structural-candidate",
                }
            )

            recovering = (
                preconditions_satisfied and recovery_step_key == step_key
            )
            controller_step = self._controller_step(step, observed_target)
            grounding = self.controller.perception.resolve(
                observation,
                controller_step.stable_target,
                observed_target=observed_target,
                semantic_confidence=semantic_confidence,
                semantic_bounds=(
                    resolved[0].bounds if resolved and graph_grounded else None
                ),
                semantic_perception_confidence=semantic_perception_confidence,
                semantic_role=resolved[0].role if resolved else "control",
            )
            blocked = any(
                graph.blockers_of(entity.entity_id) for entity in resolved
            )
            active_decision = None
            if not recovering:
                active_decision = self.active_perception.propose(
                    observation,
                    controller_step,
                    grounding,
                    observed_target=observed_target,
                    attempt=active_attempts.get(step_key, 0),
                    blocked=blocked,
                )
            if active_decision is not None:
                active_attempts[step_key] = active_decision.attempt
                decision = ActionDecision(
                    action=active_decision.action,
                    confidence=grounding.confidence,
                    path=ControlState.ACTIVE_PERCEPTION.value,
                    latency_ms=self.controller.config.active_perception_latency_ms,
                    bounds=grounding.bounds,
                    epistemic=True,
                    active_perception_reason=active_decision.reason,
                    active_perception_attempt=active_decision.attempt,
                )
            else:
                decision = self.controller.decide_action(
                    observation,
                    controller_step,
                    observed_target=observed_target,
                    force_deliberate=not preconditions_satisfied or recovering,
                    recovery=recovering,
                    grounding=grounding,
                )

            command_delivered = environment.execute(decision.action)
            monitor_started = time.perf_counter()
            evidence: ActionEvidence | None = None
            next_observation = observation
            next_world = world
            monitor_observations = 0
            advances_step = (
                decision.action.target_id == controller_step.stable_target
                and decision.action.kind == step.action
            )
            observation_budget = (
                self.action_monitor.config.max_observations
                if command_delivered and advances_step
                else 1
            )
            for sample_index in range(observation_budget):
                if sample_index > 0 and self.action_monitor.config.poll_interval_ms:
                    time.sleep(self.action_monitor.config.poll_interval_ms / 1000.0)
                next_observation = environment.observe()
                next_world = self._analyze(next_observation)
                semantic_effect_observed = step.postconditions_satisfied(
                    next_world.scene_graph
                )
                monitor_observations += 1
                evidence = self.action_monitor.assess(
                    observation,
                    next_observation,
                    action=decision.action,
                    command_delivered=command_delivered,
                    semantic_effect_observed=semantic_effect_observed,
                    fallback_bounds=decision.bounds,
                    epistemic=decision.epistemic,
                )
                if evidence.accepted:
                    break
            if evidence is None:  # defensive; config requires at least one sample
                raise RuntimeError("ActionMonitor produced no evidence")
            monitor_latency_ms = (time.perf_counter() - monitor_started) * 1000.0
            accepted = evidence.accepted
            anchor_invalidated = False
            anchor_updated = False
            anchor_version: int | None = None

            if accepted:
                # Supervisor evidence takes precedence and works even when the
                # planner query could not resolve the target before acting.
                learned = self.controller.learn_verified_action(
                    controller_step.stable_target,
                    observation,
                    decision.action,
                    resolved[0].bounds if resolved else decision.bounds,
                    source=decision.path,
                )
                if learned is not None:
                    anchor_updated = True
                    anchor_version = learned.version
                recovery_step_key = None
                active_attempts.pop(step_key, None)
                failed_attempts.pop(step_key, None)
            elif decision.epistemic:
                # Epistemic actions deliberately do not advance the plan,
                # invalidate anchors, or force recovery. Their new observation
                # is integrated and the bounded policy may inspect once more.
                recovery_step_key = None
            elif preconditions_satisfied:
                # A low-level API may report success even though the semantic
                # effect did not occur.  Force the supervisor on the next
                # attempt instead of repeating the same reflex indefinitely.
                if decision.path == "fast_path":
                    anchor_invalidated = self.controller.perception.anchors.invalidate(
                        controller_step.stable_target,
                        evidence.failure_category or "action-monitor-rejected",
                    )
                recovery_step_key = step_key

            trace = PlanExecutionTrace(
                attempt=len(traces) + 1,
                plan_revision=plans_created,
                plan_step_id=step.step_id,
                semantic_target=step.target.semantic_name,
                observed_target=observed_target,
                semantic_grounding_confidence=semantic_confidence,
                semantic_grounding_source=(
                    resolved_matches[0].source if resolved_matches else None
                ),
                semantic_grounding_evidence=(
                    resolved_matches[0].evidence if resolved_matches else None
                ),
                action=decision.action,
                confidence=decision.confidence,
                path=decision.path,
                preconditions_satisfied=preconditions_satisfied,
                command_delivered=evidence.command_delivered,
                visual_response_observed=evidence.visual_response_observed,
                semantic_effect_observed=evidence.semantic_effect_observed,
                target_change_score=evidence.target_change_score,
                screen_change_score=evidence.screen_change_score,
                visual_change_score=evidence.visual_change_score,
                information_gain_observed=evidence.information_gain_observed,
                epistemic_action=decision.epistemic,
                active_perception_reason=decision.active_perception_reason,
                active_perception_attempt=decision.active_perception_attempt,
                monitor_observations=monitor_observations,
                monitor_latency_ms=monitor_latency_ms,
                failure_category=evidence.failure_category,
                accepted=accepted,
                anchor_invalidated=anchor_invalidated,
                anchor_updated=anchor_updated,
                anchor_version=anchor_version,
                perturbed=bool(observation.metadata.get("perturbed")),
                latency_ms=decision.latency_ms,
            )
            traces.append(trace)
            if observer is not None:
                observer.attempt_completed(trace)
            observe_outcome = getattr(self.planner, "observe_outcome", None)
            if callable(observe_outcome):
                observe_outcome(trace)

            observation = next_observation
            world = next_world
            if accepted:
                plan = plan.advance()
                if plan.complete and not plan.goal_satisfied(world.scene_graph):
                    replan = getattr(self.planner, "replan", None)
                    if callable(replan):
                        plan = replan(
                            goal,
                            world.scene_graph,
                            plan,
                            "final-goal-evidence-missing",
                        )
                    else:
                        plan = self.planner.create_plan(goal, world.scene_graph)
                    plans_created += 1
                    if observer is not None:
                        observer.plan_created(plans_created, plan)
            elif not decision.epistemic:
                task_attempt = (
                    decision.action.target_id == controller_step.stable_target
                    and decision.action.kind == step.action
                )
                stalled = not evidence.visual_response_observed
                if task_attempt or stalled:
                    failed_attempts[step_key] = failed_attempts.get(step_key, 0) + 1
                if failed_attempts.get(step_key, 0) >= self.replan_after_failures:
                    reason = evidence.failure_category or "repeated-execution-failure"
                    replan = getattr(self.planner, "replan", None)
                    if callable(replan):
                        plan = replan(goal, world.scene_graph, plan, reason)
                    else:
                        plan = self.planner.create_plan(goal, world.scene_graph)
                    plans_created += 1
                    recovery_step_key = None
                    failed_attempts.clear()
                    active_attempts.clear()
                    if observer is not None:
                        observer.plan_created(plans_created, plan)

        return PlanExecutionResult(
            goal=goal,
            success=plan.goal_satisfied(world.scene_graph),
            plans_created=plans_created,
            final_plan=plan,
            traces=tuple(traces),
        )
