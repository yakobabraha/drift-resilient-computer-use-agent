"""Aggregate episode traces into task-success, action-success, latency, and fallback metrics."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Callable

from .agent import Environment
from .models import EpisodeResult, Task


@dataclass(frozen=True)
class Metrics:
    """Represent Metrics state within the resilient CUA pipeline."""
    episodes: int
    task_success_rate: float
    action_success_rate_under_perturbation: float
    amortized_latency_ms: float
    fallback_rate: float


def aggregate(results: list[EpisodeResult]) -> Metrics:
    """Aggregate episode traces into the metrics reported by the evaluation."""
    traces = [trace for result in results for trace in result.traces]
    perturbed = [trace for trace in traces if trace.perturbed]
    return Metrics(
        episodes=len(results),
        task_success_rate=mean(result.success for result in results) if results else 0.0,
        action_success_rate_under_perturbation=(
            mean(trace.success for trace in perturbed) if perturbed else 0.0
        ),
        amortized_latency_ms=mean(trace.latency_ms for trace in traces) if traces else 0.0,
        fallback_rate=mean(trace.path != "fast_path" for trace in traces) if traces else 0.0,
    )


def evaluate(
    agent_factory: Callable[[], object],
    environment_factory: Callable[[], Environment],
    task: Task,
    episodes: int,
) -> tuple[Metrics, list[EpisodeResult]]:
    # Persist visual memory across repeated runs of the enterprise workflow.
    """Evaluate this object against the current verified state."""
    agent = agent_factory()
    results = [
        agent.run(environment_factory(), task, seed=seed)  # type: ignore[attr-defined]
        for seed in range(episodes)
    ]
    return aggregate(results), results
