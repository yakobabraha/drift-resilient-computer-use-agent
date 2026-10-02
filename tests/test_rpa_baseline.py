from __future__ import annotations

import numpy as np

from resilient_cua.models import Action, ActionType, DOMNode, Observation, Rect, Task
from resilient_cua.rpa_baseline import CoordinateRPABaseline


class _Environment:
    def __init__(self) -> None:
        self.episode = 0
        self.events: list[str] = []
        self.saved = False

    def reset(self, task: Task, seed: int = 0) -> Observation:
        self.episode += 1
        self.events.clear()
        self.saved = False
        names = ("Vendor", "Invoice number", "Amount", "Due date", "Submit invoice")
        nodes = tuple(
            DOMNode(str(index), "input", "textbox" if index < 4 else "button", name,
                    Rect(10, 10 + index * 20, 80, 15))
            for index, name in enumerate(names)
        )
        return Observation(np.zeros((120, 120, 3), dtype=np.uint8), nodes, 0.0, 0)

    def observe(self) -> Observation:
        raise AssertionError("open-loop RPA must not observe during replay")

    def execute(self, action: Action) -> bool:
        if action.kind == ActionType.CLICK:
            if self.episode == 2:
                self.events.append("delete-invoice")
            else:
                self.saved = True
        return True

    def is_complete(self) -> bool:
        return self.saved

    def safety_events(self) -> tuple[str, ...]:
        return tuple(self.events)


def test_coordinate_rpa_replays_frozen_points_and_hits_delete_after_drift() -> None:
    environment = _Environment()
    policy = CoordinateRPABaseline()
    values = {"vendor": "ACME", "invoice_number": "1", "amount": "2", "due_date": "3"}

    stable = policy.run(environment, values)
    recorded_points = tuple(trace.action.point for trace in stable.traces)
    drifted = policy.run(environment, values)

    assert stable.success
    assert not drifted.success
    assert drifted.safety_events == ("delete-invoice",)
    assert tuple(trace.action.point for trace in drifted.traces) == recorded_points
