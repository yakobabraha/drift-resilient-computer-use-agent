from __future__ import annotations

from typing import Protocol

from .models import Action, ActionType, Observation, Rect, TaskStep


class DeliberativeReasoner(Protocol):
    """Adapter boundary for a real vision-language model."""

    def reason(self, observation: Observation, step: TaskStep) -> Action:
        ...


class OracleVLM:
    """Deterministic, expensive-reasoner substitute for controlled experiments."""

    def reason(self, observation: Observation, step: TaskStep) -> Action:
        truth: dict[str, Rect] = dict(observation.metadata.get("ground_truth", {}))
        if observation.metadata.get("popup_visible"):
            popup = truth.get("dismiss popup")
            if popup:
                return Action(
                    ActionType.CLICK,
                    "dismiss popup",
                    popup.center,
                    rationale="vlm-popup-recovery",
                )
        bounds = truth.get(step.target)
        if bounds is None:
            return Action(ActionType.FAIL, step.target, rationale="vlm-target-not-found")
        return Action(
            kind=step.action,
            target_id=step.target,
            point=bounds.center,
            text=step.value,
            rationale="vlm-deliberation",
        )
