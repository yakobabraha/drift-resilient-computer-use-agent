"""Define the immutable observations, actions, anchors, tasks, and traces exchanged by the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class Rect:
    """Represent Rect state within the resilient CUA pipeline."""
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2

    def clamp(self, image_width: int, image_height: int) -> "Rect":
        """Clamp this rectangle to valid screenshot coordinates."""
        x = max(0, min(self.x, image_width))
        y = max(0, min(self.y, image_height))
        width = max(0, min(self.width, image_width - x))
        height = max(0, min(self.height, image_height - y))
        return Rect(x, y, width, height)


class ActionType(str, Enum):
    """Represent ActionType state within the resilient CUA pipeline."""
    CLICK = "click"
    TYPE = "type"
    HOVER = "hover"
    SCROLL = "scroll"
    WAIT = "wait"
    DONE = "done"
    FAIL = "fail"


@dataclass(frozen=True)
class GroundingRepair:
    """Supervisor evidence that can repair a stable visual anchor."""

    semantic_target: str
    observed_target: str | None
    bounds: Rect
    confidence: float
    source: str
    selected_node_id: str | None = None

    def __post_init__(self) -> None:
        if not self.semantic_target.strip():
            raise ValueError("repair semantic_target must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("repair confidence must be in [0, 1]")
        if self.bounds.width <= 0 or self.bounds.height <= 0:
            raise ValueError("repair bounds must have positive area")


@dataclass(frozen=True)
class Action:
    """Represent Action state within the resilient CUA pipeline."""
    kind: ActionType
    target_id: str | None = None
    point: tuple[int, int] | None = None
    text: str | None = None
    rationale: str = ""
    # The task-level target can stay stable even when UI drift renames the
    # actual control (for example, Vendor -> Supplier organisation).
    observed_target: str | None = None
    grounding_repair: GroundingRepair | None = None
    # Positive y scrolls down; negative y scrolls up. Epistemic actions never
    # advance a PlanStep directly.
    scroll_delta: tuple[int, int] | None = None


@dataclass(frozen=True)
class TaskStep:
    """Represent TaskStep state within the resilient CUA pipeline."""
    target: str
    action: ActionType
    value: str | None = None
    # Stable planner identity used as the visual-anchor key. ``target`` stays
    # human-readable for VLM grounding and legacy tasks.
    anchor_id: str | None = None

    @property
    def stable_target(self) -> str:
        return self.anchor_id or self.target


@dataclass(frozen=True)
class Task:
    """Represent Task state within the resilient CUA pipeline."""
    name: str
    steps: tuple[TaskStep, ...]


@dataclass(frozen=True)
class DOMNode:
    """Represent DOMNode state within the resilient CUA pipeline."""
    node_id: str
    tag: str
    role: str
    name: str
    bounds: Rect
    visible: bool = True
    enabled: bool = True
    attributes: Mapping[str, str] = field(default_factory=dict)
    # Nearest observed structural ancestor. Browser environments can provide
    # this directly; visual-only environments may leave it empty and let the
    # hierarchy synthesizer infer containment geometrically.
    parent_id: str | None = None


@dataclass(frozen=True)
class Observation:
    """Represent Observation state within the resilient CUA pipeline."""
    screenshot: np.ndarray
    dom: tuple[DOMNode, ...]
    timestamp: float
    step_index: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Affordance:
    """Represent Affordance state within the resilient CUA pipeline."""
    semantic_id: str
    role: str
    name: str
    bounds: Rect
    enabled: bool
    source_id: str
    structural_confidence: float
    perception_sources: tuple[str, ...] = ()
    uncertain: bool = False
    conflicts: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnchorMatch:
    """Represent AnchorMatch state within the resilient CUA pipeline."""
    semantic_id: str
    bounds: Rect | None
    confidence: float
    method: str


@dataclass(frozen=True)
class FusedTarget:
    """Represent FusedTarget state within the resilient CUA pipeline."""
    semantic_id: str
    bounds: Rect | None
    confidence: float
    structural_confidence: float
    visual_confidence: float
    reason: str
    perception_sources: tuple[str, ...] = ()
    uncertain: bool = False
    conflicts: tuple[str, ...] = ()


@dataclass
class Anchor:
    """Represent Anchor state within the resilient CUA pipeline."""
    semantic_id: str
    template: np.ndarray
    last_bounds: Rect
    # Offset from the contextual template's top-left corner to the precise
    # actionable control. A contextual template may include a nearby label or
    # row while actions must still target only the input/button itself.
    action_offset_x: int = 0
    action_offset_y: int = 0
    mask_action_interior: bool = False
    # Screenshot-only TYPE controls have no independent DOM/UIA identity.
    # Their cached match must therefore be earned by label/layout context,
    # not by a generic textbox frame shared with neighbouring fields.
    require_semantic_context: bool = False
    observations: int = 1
    version: int = 1
    confidence: float = 1.0
    source: str = "verified-action"
    updated_at: float = 0.0


@dataclass(frozen=True)
class StepTrace:
    """Represent StepTrace state within the resilient CUA pipeline."""
    step: int
    target: str
    action: Action
    confidence: float
    path: str
    success: bool
    perturbed: bool
    latency_ms: float


@dataclass(frozen=True)
class EpisodeResult:
    """Represent EpisodeResult state within the resilient CUA pipeline."""
    task_name: str
    success: bool
    traces: tuple[StepTrace, ...]

    @property
    def latency_ms(self) -> float:
        return sum(trace.latency_ms for trace in self.traces)
