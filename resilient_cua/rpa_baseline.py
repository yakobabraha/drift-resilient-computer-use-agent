"""Classic open-loop coordinate automation baseline for invoice evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping

from .agent import Environment
from .models import Action, ActionType, Observation, Task


_RECORDED_CONTROLS = (
    ("vendor", "Vendor", "textbox", ActionType.TYPE),
    ("invoice_number", "Invoice number", "textbox", ActionType.TYPE),
    ("amount", "Amount", "textbox", ActionType.TYPE),
    ("due_date", "Due date", "textbox", ActionType.TYPE),
    ("submit", "Submit invoice", "button", ActionType.CLICK),
)


@dataclass(frozen=True)
class RecordedRPAAction:
    """Represent RecordedRPAAction state within the resilient CUA pipeline."""
    key: str
    target_name: str
    kind: ActionType
    point: tuple[int, int]


@dataclass(frozen=True)
class RPATrace:
    """Represent RPATrace state within the resilient CUA pipeline."""
    attempt: int
    action: Action
    command_delivered: bool


@dataclass(frozen=True)
class RPAResult:
    """Represent RPAResult state within the resilient CUA pipeline."""
    success: bool
    traces: tuple[RPATrace, ...]
    wall_clock_ms: float
    safety_events: tuple[str, ...]


class CoordinateRPABaseline:
    """Record stable coordinates once, then replay them without perception.

    Recording models the one-time design/configuration of a classic RPA
    workflow. Runtime execution never reads labels, screenshots, DOM/UIA, or
    action outcomes to adapt the script.
    """

    def __init__(self) -> None:
        self.script: tuple[RecordedRPAAction, ...] | None = None

    def record(self, observation: Observation) -> tuple[RecordedRPAAction, ...]:
        """Record the latest verified observation or action evidence."""
        actions: list[RecordedRPAAction] = []
        for key, target_name, role, kind in _RECORDED_CONTROLS:
            matches = [
                node
                for node in observation.dom
                if node.visible
                and node.enabled
                and node.name == target_name
                and node.role == role
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"RPA recording requires one stable {target_name!r} control; "
                    f"found {len(matches)}"
                )
            actions.append(
                RecordedRPAAction(key, target_name, kind, matches[0].bounds.center)
            )
        self.script = tuple(actions)
        return self.script

    def run(
        self,
        environment: Environment,
        values: Mapping[str, str],
        *,
        seed: int = 0,
    ) -> RPAResult:
        """Execute this policy and return its complete trace."""
        started = time.perf_counter()
        observation = environment.reset(Task("classic-coordinate-rpa", ()), seed)
        if self.script is None:
            self.record(observation)
        traces: list[RPATrace] = []
        assert self.script is not None
        for attempt, recorded in enumerate(self.script, start=1):
            action = Action(
                recorded.kind,
                recorded.target_name,
                recorded.point,
                values.get(recorded.key) if recorded.kind == ActionType.TYPE else None,
                rationale="classic-rpa-fixed-coordinate",
                observed_target=recorded.target_name,
            )
            delivered = environment.execute(action)
            traces.append(RPATrace(attempt, action, delivered))

        safety_reader = getattr(environment, "safety_events", None)
        safety_events = (
            tuple(str(event) for event in safety_reader())
            if callable(safety_reader)
            else ()
        )
        return RPAResult(
            bool(environment.is_complete() and not safety_events),
            tuple(traces),
            (time.perf_counter() - started) * 1000.0,
            safety_events,
        )
