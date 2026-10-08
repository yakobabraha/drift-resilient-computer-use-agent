"""Deterministic epistemic actions for resolving UI uncertainty safely."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Action, ActionType, FusedTarget, Observation, TaskStep


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


@dataclass(frozen=True)
class ActivePerceptionConfig:
    """Bounded policy parameters for information-gathering actions."""

    max_attempts_per_step: int = 2
    scroll_delta_y: int = 520
    hover_on_uncertainty: bool = True
    wait_when_loading: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts_per_step < 0:
            raise ValueError("max_attempts_per_step must be non-negative")
        if self.scroll_delta_y <= 0:
            raise ValueError("scroll_delta_y must be positive")


@dataclass(frozen=True)
class ActivePerceptionDecision:
    """A safe action whose purpose is to obtain information, not task progress."""

    action: Action
    reason: str
    attempt: int


class ActivePerceptionPolicy:
    """Choose hover, scroll, or wait before escalating uncertain grounding.

    The policy is deliberately deterministic and bounded. It never clicks or
    types and therefore cannot directly advance a business plan. If the new
    observation does not resolve uncertainty within the attempt budget, normal
    System-2 supervision resumes.
    """

    def __init__(self, config: ActivePerceptionConfig | None = None) -> None:
        self.config = config or ActivePerceptionConfig()

    def propose(
        self,
        observation: Observation,
        step: TaskStep,
        grounding: FusedTarget,
        *,
        observed_target: str | None,
        attempt: int,
        blocked: bool,
        trusted_visual_anchor: bool = False,
    ) -> ActivePerceptionDecision | None:
        """Choose a bounded wait, scroll, or hover that can reduce grounding uncertainty."""
        if attempt >= self.config.max_attempts_per_step or blocked:
            return None

        metadata = observation.metadata
        if self.config.wait_when_loading and bool(metadata.get("loading")):
            return ActivePerceptionDecision(
                Action(
                    ActionType.WAIT,
                    rationale="active-perception: wait for loading UI",
                ),
                "loading-state",
                attempt + 1,
            )

        if grounding.bounds is None:
            if bool(metadata.get("can_scroll_down")):
                return ActivePerceptionDecision(
                    Action(
                        ActionType.SCROLL,
                        scroll_delta=(0, self.config.scroll_delta_y),
                        rationale="active-perception: search below viewport",
                    ),
                    "target-not-visible-scroll-down",
                    attempt + 1,
                )
            if bool(metadata.get("can_scroll_up")):
                return ActivePerceptionDecision(
                    Action(
                        ActionType.SCROLL,
                        scroll_delta=(0, -self.config.scroll_delta_y),
                        rationale="active-perception: search above viewport",
                    ),
                    "target-not-visible-scroll-up",
                    attempt + 1,
                )
            return None

        semantic_mismatch = bool(
            observed_target
            and _normalise(observed_target) != _normalise(step.target)
        )
        needs_hover = (
            grounding.uncertain
            or bool(grounding.conflicts)
            or (semantic_mismatch and not trusted_visual_anchor)
        )
        # Hover once, then escalate if the re-observation did not resolve the
        # ambiguity. The larger attempt budget remains useful for scrolling or
        # loading states that may require more than one observation.
        if self.config.hover_on_uncertainty and needs_hover and attempt == 0:
            reasons = []
            if grounding.uncertain:
                reasons.append("uncertain-affordance")
            reasons.extend(grounding.conflicts)
            if semantic_mismatch:
                reasons.append("semantic-label-mismatch")
            reason = ",".join(dict.fromkeys(reasons))
            return ActivePerceptionDecision(
                Action(
                    ActionType.HOVER,
                    target_id=observed_target or step.target,
                    point=grounding.bounds.center,
                    rationale=f"active-perception: {reason}",
                    observed_target=observed_target,
                ),
                reason,
                attempt + 1,
            )
        return None
