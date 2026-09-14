"""Closed-loop execution of semantic plans over the hybrid controller."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Protocol

from .active_perception import ActivePerceptionPolicy
from .action_monitor import ActionEvidence, ActionMonitor
from .agent import (
    ActionDecision,
    ControlState,
    Environment,
    HierarchicalHybridAgent,
)
from .models import Action, ActionType, EpisodeResult, Observation, StepTrace, Task, TaskStep
from .loop_runtime import AsyncLoopRuntime, LoopMetrics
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
    structural_confidence: float
    visual_anchor_confidence: float
    grounding_reason: str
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
    loop_metrics: LoopMetrics | None = None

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
        self._warm_sensor_environment_type: type[object] | None = None

    @property
    def _affordance_integrator(self):
        return self.controller.structural_mediator.affordance_integrator

    def _set_runtime_structural_fast_path(self, enabled: bool) -> None:
        # A statically configured structural-only environment (the optimized
        # Playwright batch) already owns its schedule; do not alter it here.
        if getattr(
            self._affordance_integrator,
            "prefer_structural_fast_path",
            False,
        ):
            enabled = False
        setter = getattr(
            self._affordance_integrator,
            "set_runtime_structural_fast_path",
            None,
        )
        if callable(setter):
            setter(enabled)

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

    def _publish_world(self, world: StructuralWorldModel) -> StructuralWorldModel:
        self.world_model = world
        self.controller.world_model = world
        return world

    def _analyze(
        self,
        observation: Observation,
        loops: AsyncLoopRuntime,
    ) -> StructuralWorldModel:
        snapshot = loops.structural.analyze(observation)
        return self._publish_world(snapshot.world_model)

    @staticmethod
    def _anchor_learning_observation(
        current: Observation,
        current_label: str | None,
        pre_hover: tuple[Observation, str | None] | None,
    ) -> Observation:
        """Prefer the stable pre-hover rendering of an unchanged target.

        Hover may transiently change a control border or styling. If the
        resolved label is unchanged, the target already existed before the
        epistemic action and that normal rendering is the reusable anchor.
        A changed or newly revealed label keeps the current post-hover frame.
        """

        if pre_hover is None:
            return current
        observation, previous_label = pre_hover
        if (
            previous_label
            and current_label
            and previous_label.strip().casefold() == current_label.strip().casefold()
        ):
            return observation
        return current

    def run(
        self,
        environment: Environment,
        goal: Goal,
        *,
        seed: int = 0,
        bootstrap_task: Task | None = None,
        observer: ExecutionObserver | None = None,
    ) -> PlanExecutionResult:
        """Run the reflex, structural, and supervisor loops with safe barriers."""
        with AsyncLoopRuntime(self.controller.structural_mediator) as loops:
            result = self._run_with_runtime(
                environment,
                goal,
                loops,
                seed=seed,
                bootstrap_task=bootstrap_task,
                observer=observer,
            )
            # ``observe_outcome`` is intentionally fire-and-continue during
            # normal execution. Join it before publishing final metrics.
            loops.supervisor.flush()
            return replace(result, loop_metrics=loops.metrics())

    def _run_with_runtime(
        self,
        environment: Environment,
        goal: Goal,
        loops: AsyncLoopRuntime,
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
        # A successful prior run on the same adapter has populated verified
        # anchors. Start cheaply; any confidence drop reactivates all sensors.
        self._set_runtime_structural_fast_path(
            self._warm_sensor_environment_type is type(environment)
        )
        reset_task = bootstrap_task or Task(goal.name, ())
        observation = environment.reset(reset_task, seed)
        start_episode = getattr(self.planner, "start_episode", None)
        structural_future = loops.structural.submit(observation)
        start_future = None
        if callable(start_episode):
            # Episode bookkeeping is independent of perception and can run at
            # the same time as the initial structural world-model update.
            start_future = loops.supervisor.submit(
                "start-episode",
                start_episode,
                goal,
            )
        structural_snapshot = loops.structural.resolve(
            structural_future,
            observation,
        )
        world = self._publish_world(structural_snapshot.world_model)
        if start_future is not None:
            start_future.result()
        plan = loops.supervisor.call(
            "create-plan",
            self.planner.create_plan,
            goal,
            world.scene_graph,
        )
        plans_created = 1
        if observer is not None:
            observer.plan_created(plans_created, plan)
        traces: list[PlanExecutionTrace] = []
        recovery_step_key: str | None = None
        active_attempts: dict[str, int] = {}
        failed_attempts: dict[str, int] = {}
        pre_hover_observations: dict[str, tuple[Observation, str | None]] = {}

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
            visual_required_but_untrusted = (
                self.controller.config.require_visual_anchor_for_fast_path
                and grounding.visual_confidence
                < self.controller.config.confidence_threshold
            )
            runtime_fast = bool(
                getattr(
                    self._affordance_integrator,
                    "runtime_structural_fast_path",
                    False,
                )
            )
            if runtime_fast and (
                grounding.bounds is None
                or grounding.confidence < self.controller.config.confidence_threshold
                or visual_required_but_untrusted
            ):
                # Drift exception: stop before acting and rebuild this exact
                # observation with visual, OCR, and structural sensors.
                self._set_runtime_structural_fast_path(False)
                world = self._analyze(observation, loops)
                continue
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
                    trusted_visual_anchor=(
                        grounding.visual_confidence
                        >= self.controller.config.confidence_threshold
                    ),
                )
            if active_decision is not None:
                if active_decision.action.kind == ActionType.HOVER:
                    pre_hover_observations.setdefault(
                        step_key,
                        (observation, observed_target),
                    )
                active_attempts[step_key] = active_decision.attempt
                decision = ActionDecision(
                    action=active_decision.action,
                    confidence=grounding.confidence,
                    path=ControlState.ACTIVE_PERCEPTION.value,
                    latency_ms=self.controller.config.active_perception_latency_ms,
                    bounds=grounding.bounds,
                    structural_confidence=grounding.structural_confidence,
                    visual_anchor_confidence=grounding.visual_confidence,
                    grounding_reason=grounding.reason,
                    epistemic=True,
                    active_perception_reason=active_decision.reason,
                    active_perception_attempt=active_decision.attempt,
                )
            else:
                decide_kwargs = {
                    "observed_target": observed_target,
                    "force_deliberate": not preconditions_satisfied or recovering,
                    "recovery": recovering,
                    "grounding": grounding,
                }
                if self.controller.can_use_reflex(
                    grounding,
                    force_deliberate=decide_kwargs["force_deliberate"],
                ):
                    decision = loops.reflex.decide(
                        self.controller.decide_action,
                        observation,
                        controller_step,
                        **decide_kwargs,
                    )
                else:
                    decision = loops.supervisor.call(
                        "vlm-repair-action",
                        self.controller.decide_action,
                        observation,
                        controller_step,
                        **decide_kwargs,
                    )

            command_delivered = loops.reflex.execute(environment, decision.action)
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
                next_world = self._analyze(next_observation, loops)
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
                anchor_observation = self._anchor_learning_observation(
                    observation,
                    observed_target,
                    pre_hover_observations.pop(step_key, None),
                )
                learn_args = (
                    controller_step.stable_target,
                    anchor_observation,
                    decision.action,
                    resolved[0].bounds if resolved else decision.bounds,
                )
                if decision.path in {
                    ControlState.DELIBERATE.value,
                    ControlState.RECOVER.value,
                }:
                    # A VLM repair crosses the S2 -> S1 connector only after
                    # ActionMonitor has verified its semantic effect. Awaiting
                    # this small commit prevents the next reflex from reading
                    # a partially updated cache.
                    learned = loops.supervisor.call(
                        "commit-verified-anchor-repair",
                        self.controller.learn_verified_action,
                        *learn_args,
                        source=decision.path,
                    )
                else:
                    learned = loops.reflex.decide(
                        self.controller.learn_verified_action,
                        *learn_args,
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
                structural_confidence=decision.structural_confidence,
                visual_anchor_confidence=decision.visual_anchor_confidence,
                grounding_reason=decision.grounding_reason,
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
                # Planner bookkeeping is serialized on S2 but does not stall
                # the next cheap reflex iteration. A later replan is queued
                # behind it, preserving causal order.
                loops.supervisor.submit(
                    "observe-outcome",
                    observe_outcome,
                    trace,
                )

            observation = next_observation
            world = next_world
            if accepted:
                plan = plan.advance()
                if plan.complete and not plan.goal_satisfied(world.scene_graph):
                    replan = getattr(self.planner, "replan", None)
                    if callable(replan):
                        plan = loops.supervisor.call(
                            "replan-final-goal",
                            replan,
                            goal,
                            world.scene_graph,
                            plan,
                            "final-goal-evidence-missing",
                        )
                    else:
                        plan = loops.supervisor.call(
                            "create-plan-final-goal",
                            self.planner.create_plan,
                            goal,
                            world.scene_graph,
                        )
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
                        plan = loops.supervisor.call(
                            "replan-execution-failure",
                            replan,
                            goal,
                            world.scene_graph,
                            plan,
                            reason,
                        )
                    else:
                        plan = loops.supervisor.call(
                            "create-plan-execution-failure",
                            self.planner.create_plan,
                            goal,
                            world.scene_graph,
                        )
                    plans_created += 1
                    recovery_step_key = None
                    failed_attempts.clear()
                    active_attempts.clear()
                    pre_hover_observations.clear()
                    if observer is not None:
                        observer.plan_created(plans_created, plan)

        success = plan.goal_satisfied(world.scene_graph)
        if success:
            self._warm_sensor_environment_type = type(environment)
        elif self._warm_sensor_environment_type is type(environment):
            self._warm_sensor_environment_type = None
        finish_episode = getattr(self.planner, "finish_episode", None)
        if callable(finish_episode):
            loops.supervisor.call(
                "finish-episode",
                finish_episode,
                goal,
                success,
            )
        return PlanExecutionResult(
            goal=goal,
            success=success,
            plans_created=plans_created,
            final_plan=plan,
            traces=tuple(traces),
        )
