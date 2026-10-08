"""Provide a deterministic enterprise-UI simulator for unit tests and controlled drift experiments."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .models import Action, ActionType, DOMNode, Observation, Rect, Task


class DriftType(str, Enum):
    """Represent DriftType state within the resilient CUA pipeline."""
    NONE = "none"
    RELOCATION = "relocation"
    STYLE = "style"
    POPUP = "popup"
    DOM_ID = "dom_id"


@dataclass(frozen=True)
class DriftSchedule:
    """Represent DriftSchedule state within the resilient CUA pipeline."""
    probability: float = 0.45
    types: tuple[DriftType, ...] = (
        DriftType.RELOCATION,
        DriftType.STYLE,
        DriftType.POPUP,
        DriftType.DOM_ID,
    )


@dataclass
class UIElement:
    """Represent UIElement state within the resilient CUA pipeline."""
    semantic_id: str
    role: str
    label: str
    bounds: Rect
    color: tuple[int, int, int]
    dom_id: str


class EnterpriseUISimulator:
    """Small deterministic environment with controllable UI drift."""

    WIDTH = 420
    HEIGHT = 260

    def __init__(self, drift: DriftSchedule | None = None):
        self.drift = drift or DriftSchedule()
        self._rng = random.Random()
        self._task: Task | None = None
        self._cursor = 0
        self._step = 0
        self._elements: dict[str, UIElement] = {}
        self._popup = False
        self._perturbed = False
        self._last_drift_step = -1

    def reset(self, task: Task, seed: int = 0) -> Observation:
        """Reset the environment and return its first observable state."""
        self._rng.seed(seed)
        self._task = task
        self._cursor = 0
        self._step = 0
        self._popup = False
        self._perturbed = False
        self._last_drift_step = -1
        self._elements = {}
        for index, step in enumerate(task.steps):
            self._elements[step.target] = UIElement(
                semantic_id=step.target,
                role="textbox" if step.action == ActionType.TYPE else "button",
                label=step.target.title(),
                bounds=Rect(40 + (index % 2) * 190, 35 + (index // 2) * 65, 145, 38),
                color=(48 + index * 25 % 160, 115, 190 - index * 20 % 120),
                dom_id=f"field-{index}",
            )
        return self.observe()

    def _apply_drift(self) -> None:
        """Apply the seeded simulator perturbation before producing an observation."""
        self._perturbed = False
        self._popup = False
        if (
            self._step == 0
            or self._step == self._last_drift_step
            or self._rng.random() >= self.drift.probability
        ):
            return
        drift_type = self._rng.choice(self.drift.types)
        target = (
            self._task.steps[self._cursor].target
            if self._task and self._cursor < len(self._task.steps)
            else None
        )
        if target is None:
            return
        self._last_drift_step = self._step
        element = self._elements[target]
        if drift_type == DriftType.RELOCATION:
            dx, dy = self._rng.randint(-35, 35), self._rng.randint(-25, 25)
            element.bounds = Rect(
                max(5, min(self.WIDTH - element.bounds.width - 5, element.bounds.x + dx)),
                max(5, min(self.HEIGHT - element.bounds.height - 5, element.bounds.y + dy)),
                element.bounds.width,
                element.bounds.height,
            )
        elif drift_type == DriftType.STYLE:
            element.color = tuple(self._rng.randint(30, 230) for _ in range(3))
        elif drift_type == DriftType.POPUP:
            self._popup = True
        elif drift_type == DriftType.DOM_ID:
            element.dom_id = f"dynamic-{self._rng.randrange(10000)}"
        self._perturbed = True

    def observe(self) -> Observation:
        """Capture the current environment state for perception and monitoring."""
        self._apply_drift()
        image = np.full((self.HEIGHT, self.WIDTH, 3), 245, dtype=np.uint8)
        nodes: list[DOMNode] = []
        truth: dict[str, Rect] = {}
        for element in self._elements.values():
            rect = element.bounds
            image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width] = element.color
            image[rect.y : rect.y + 2, rect.x : rect.x + rect.width] = 25
            image[rect.y + rect.height - 2 : rect.y + rect.height, rect.x : rect.x + rect.width] = 25
            marker = sum(ord(char) for char in element.semantic_id) % max(1, rect.width - 12)
            image[
                rect.y + 8 : rect.y + rect.height - 8,
                rect.x + 5 + marker : rect.x + 9 + marker,
            ] = 255
            nodes.append(
                DOMNode(
                    element.dom_id,
                    "input" if element.role == "textbox" else "button",
                    element.role,
                    element.label,
                    rect,
                )
            )
            truth[element.semantic_id] = rect
        if self._popup:
            popup = Rect(105, 72, 210, 116)
            image[popup.y : popup.y + popup.height, popup.x : popup.x + popup.width] = (
                235,
                235,
                235,
            )
            close = Rect(280, 80, 25, 25)
            image[close.y : close.y + close.height, close.x : close.x + close.width] = (205, 60, 60)
            nodes.append(DOMNode("popup-close", "button", "button", "Dismiss popup", close))
            truth["dismiss popup"] = close
        return Observation(
            image,
            tuple(nodes),
            time.perf_counter(),
            self._step,
            {
                "ground_truth": truth,
                "popup_visible": self._popup,
                "perturbed": self._perturbed,
            },
        )

    def execute(self, action: Action) -> bool:
        """Deliver the requested action and return the resulting observation."""
        self._step += 1
        if action.kind in {ActionType.FAIL, ActionType.WAIT}:
            return False
        if self._popup:
            if action.target_id == "dismiss popup":
                self._popup = False
                return True
            return False
        if self._task is None or self._cursor >= len(self._task.steps):
            return action.kind == ActionType.DONE
        expected = self._task.steps[self._cursor]
        element = self._elements[expected.target]
        if action.target_id != expected.target or action.kind != expected.action or action.point is None:
            return False
        x, y = action.point
        hit = (
            element.bounds.x <= x < element.bounds.x + element.bounds.width
            and element.bounds.y <= y < element.bounds.y + element.bounds.height
        )
        if hit:
            self._cursor += 1
        return hit

    def is_complete(self) -> bool:
        return self._task is not None and self._cursor == len(self._task.steps)
