"""Visual proprioception for closed-loop computer-use execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Action, ActionType, Observation, Rect


@dataclass(frozen=True)
class ActionMonitorConfig:
    """Thresholds for detecting an observable response to an action."""

    pixel_delta_threshold: float = 12.0
    target_change_threshold: float = 0.004
    screen_change_threshold: float = 0.0005
    screen_sample_stride: int = 4
    target_padding: int = 8
    max_observations: int = 3
    poll_interval_ms: int = 60

    def __post_init__(self) -> None:
        if not 0.0 <= self.pixel_delta_threshold <= 255.0:
            raise ValueError("pixel_delta_threshold must be in [0, 255]")
        if not 0.0 <= self.target_change_threshold <= 1.0:
            raise ValueError("target_change_threshold must be in [0, 1]")
        if not 0.0 <= self.screen_change_threshold <= 1.0:
            raise ValueError("screen_change_threshold must be in [0, 1]")
        if self.screen_sample_stride < 1:
            raise ValueError("screen_sample_stride must be at least 1")
        if self.target_padding < 0:
            raise ValueError("target_padding must be non-negative")
        if self.max_observations < 1:
            raise ValueError("max_observations must be at least 1")
        if self.poll_interval_ms < 0:
            raise ValueError("poll_interval_ms must be non-negative")


@dataclass(frozen=True)
class ActionEvidence:
    """Independent evidence for input delivery, reaction, and task effect."""

    command_delivered: bool
    visual_response_observed: bool
    semantic_effect_observed: bool
    target_change_score: float
    screen_change_score: float
    visual_change_score: float
    information_gain_observed: bool
    accepted: bool
    failure_category: str | None


class ActionMonitor:
    """Compare observations and gate progress using three evidence channels.

    Command delivery is reported by the environment. Visual response is
    calculated from screenshot pixels and is independent of the DOM or UIA.
    Semantic effect is evaluated by the coordinator against the rebuilt Scene
    Graph. Mutating clicks require agreement from all three channels. TYPE is
    also accepted when delivery succeeds and the exact semantic value is
    observed, because retyping an already-present value is visually idempotent.
    """

    def __init__(self, config: ActionMonitorConfig | None = None) -> None:
        self.config = config or ActionMonitorConfig()

    @staticmethod
    def _contains(bounds: Rect, point: tuple[int, int]) -> bool:
        """Check whether one rectangle fully contains another."""
        x, y = point
        return (
            bounds.x <= x < bounds.x + bounds.width
            and bounds.y <= y < bounds.y + bounds.height
        )

    def target_bounds(
        self,
        observation: Observation,
        action: Action,
        fallback: Rect | None = None,
    ) -> Rect | None:
        """Resolve the actual acted-on region, preferring supervisor evidence."""
        if action.grounding_repair is not None:
            return action.grounding_repair.bounds
        if action.point is not None:
            candidates = [
                node.bounds
                for node in observation.dom
                if node.visible
                and node.bounds.width > 0
                and node.bounds.height > 0
                and self._contains(node.bounds, action.point)
            ]
            if candidates:
                return min(
                    candidates,
                    key=lambda item: item.width * item.height,
                )
            height, width = observation.screenshot.shape[:2]
            x, y = action.point
            return Rect(x - 24, y - 16, 48, 32).clamp(width, height)
        return fallback

    @staticmethod
    def _padded_crop(image: np.ndarray, bounds: Rect, padding: int) -> np.ndarray:
        """Crop a target neighborhood while clamping it to screenshot bounds."""
        height, width = image.shape[:2]
        expanded = Rect(
            bounds.x - padding,
            bounds.y - padding,
            bounds.width + 2 * padding,
            bounds.height + 2 * padding,
        ).clamp(width, height)
        return image[
            expanded.y : expanded.y + expanded.height,
            expanded.x : expanded.x + expanded.width,
        ]

    def _change_score(self, before: np.ndarray, after: np.ndarray) -> float:
        """Measure local visual reaction while discounting unrelated screen changes."""
        if before.shape != after.shape:
            return 1.0
        if before.size == 0:
            return 0.0
        difference = np.abs(before.astype(np.float32) - after.astype(np.float32))
        if difference.ndim == 3:
            pixel_difference = difference.max(axis=2)
        else:
            pixel_difference = difference
        changed_ratio = float(
            np.mean(pixel_difference >= self.config.pixel_delta_threshold)
        )
        magnitude = float(np.mean(pixel_difference) / 255.0)
        return max(changed_ratio, magnitude)

    def assess(
        self,
        before: Observation,
        after: Observation,
        *,
        action: Action,
        command_delivered: bool,
        semantic_effect_observed: bool,
        fallback_bounds: Rect | None = None,
        epistemic: bool = False,
    ) -> ActionEvidence:
        """Produce an auditable verdict from independent evidence channels."""
        # Global change only guards against reactions outside the target crop.
        # A regular grid preserves that signal while avoiding two full-size
        # float conversions for every action on high-resolution desktops.
        stride = self.config.screen_sample_stride
        screen_score = self._change_score(
            before.screenshot[::stride, ::stride],
            after.screenshot[::stride, ::stride],
        )
        bounds = self.target_bounds(before, action, fallback_bounds)
        target_score = 0.0
        if bounds is not None:
            target_score = self._change_score(
                self._padded_crop(
                    before.screenshot,
                    bounds,
                    self.config.target_padding,
                ),
                self._padded_crop(
                    after.screenshot,
                    bounds,
                    self.config.target_padding,
                ),
            )
        visual_response = (
            target_score >= self.config.target_change_threshold
            or screen_score >= self.config.screen_change_threshold
        )
        information_gain = bool(command_delivered and visual_response)
        visually_idempotent_type = bool(
            action.kind == ActionType.TYPE and semantic_effect_observed
        )
        accepted = bool(
            not epistemic
            and command_delivered
            and semantic_effect_observed
            and (visual_response or visually_idempotent_type)
        )
        if not command_delivered:
            failure = "command-not-delivered"
        elif epistemic and not visual_response:
            failure = "no-information-gain"
        elif epistemic:
            failure = None
        elif not visual_response and not visually_idempotent_type:
            failure = "no-visible-ui-response"
        elif not semantic_effect_observed:
            failure = "semantic-effect-not-observed"
        else:
            failure = None
        return ActionEvidence(
            command_delivered=bool(command_delivered),
            visual_response_observed=visual_response,
            semantic_effect_observed=bool(semantic_effect_observed),
            target_change_score=target_score,
            screen_change_score=screen_score,
            visual_change_score=max(target_score, screen_score),
            information_gain_observed=information_gain,
            accepted=accepted,
            failure_category=failure,
        )
