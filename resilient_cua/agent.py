from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import Protocol

from .config import AgentConfig
from .models import Action, ActionType, EpisodeResult, Observation, StepTrace, Task
from .perception import AnchorCache, DOMTransducer, HybridPerception
from .reasoning import DeliberativeReasoner, OracleVLM


class Environment(Protocol):
    def reset(self, task: Task, seed: int = 0) -> Observation: ...

    def observe(self) -> Observation: ...

    def execute(self, action: Action) -> bool: ...

    def is_complete(self) -> bool: ...


class ControlState(str, Enum):
    FAST_PATH = "fast_path"
    DELIBERATE = "deliberate"
    RECOVER = "recover"
    COMPLETE = "complete"
    FAILED = "failed"


class HierarchicalHybridAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        reasoner: DeliberativeReasoner | None = None,
    ):
        self.config = config or AgentConfig()
        self.reasoner = reasoner or OracleVLM()
        self.perception = HybridPerception(
            DOMTransducer(), AnchorCache(self.config), self.config
        )

    def run(self, environment: Environment, task: Task, seed: int = 0) -> EpisodeResult:
        observation = environment.reset(task, seed)
        traces: list[StepTrace] = []
        task_cursor = 0
        attempts = 0
        while task_cursor < len(task.steps) and attempts < self.config.max_steps:
            step = task.steps[task_cursor]
            fused = self.perception.resolve(observation, step.target)
            perturbed = bool(observation.metadata.get("perturbed"))
            if fused.bounds is not None and fused.confidence >= self.config.confidence_threshold:
                action = Action(
                    step.action,
                    step.target,
                    fused.bounds.center,
                    step.value,
                    rationale=fused.reason,
                )
                path = ControlState.FAST_PATH.value
                latency = self.config.fast_path_latency_ms
            else:
                action = self.reasoner.reason(observation, step)
                path = ControlState.DELIBERATE.value
                latency = self.config.vlm_latency_ms

            success = environment.execute(action)
            attempts += 1
            traces.append(
                StepTrace(
                    attempts,
                    step.target,
                    action,
                    fused.confidence,
                    path,
                    success,
                    perturbed,
                    latency,
                )
            )
            if success:
                if action.target_id == step.target:
                    truth = dict(observation.metadata.get("ground_truth", {}))
                    anchor_bounds = truth.get(step.target, fused.bounds)
                    if anchor_bounds is not None:
                        self.perception.reanchor(step.target, observation, anchor_bounds)
                    task_cursor += 1
            elif path == ControlState.FAST_PATH.value:
                # A false-positive fast action immediately invalidates its
                # effective confidence and delegates recovery to the reasoner.
                recovery = self.reasoner.reason(observation, step)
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
                        self.config.vlm_latency_ms,
                    )
                )
                if recovery_success and recovery.target_id == step.target:
                    truth = dict(observation.metadata.get("ground_truth", {}))
                    if step.target in truth:
                        self.perception.reanchor(step.target, observation, truth[step.target])
                    task_cursor += 1
            observation = environment.observe()
        return EpisodeResult(task.name, environment.is_complete(), tuple(traces))


class PureVLMPolicy:
    def __init__(
        self,
        config: AgentConfig | None = None,
        reasoner: DeliberativeReasoner | None = None,
    ):
        self.config = config or AgentConfig()
        self.reasoner = reasoner or OracleVLM()

    def run(self, environment: Environment, task: Task, seed: int = 0) -> EpisodeResult:
        observation = environment.reset(task, seed)
        traces: list[StepTrace] = []
        cursor = 0
        for attempt in range(1, self.config.max_steps + 1):
            if cursor >= len(task.steps):
                break
            step = task.steps[cursor]
            action = self.reasoner.reason(observation, step)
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
                    self.config.vlm_latency_ms,
                )
            )
            if success and action.target_id == step.target:
                cursor += 1
            observation = environment.observe()
        return EpisodeResult(task.name, environment.is_complete(), tuple(traces))
