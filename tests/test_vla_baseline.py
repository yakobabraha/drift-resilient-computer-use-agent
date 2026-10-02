from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from resilient_cua.models import Action, ActionType, DOMNode, Observation, Rect, Task
from resilient_cua.vla_baseline import EndToEndVLABaseline, VLAActionDecision


class _Responses:
    def __init__(self, decisions: list[VLAActionDecision]) -> None:
        self.decisions = list(decisions)
        self.requests: list[dict] = []

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            output_parsed=self.decisions.pop(0),
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        )


class _Client:
    def __init__(self, decisions: list[VLAActionDecision]) -> None:
        self.responses = _Responses(decisions)


class _VisualEnvironment:
    def __init__(self, *, unsafe_point: tuple[int, int] | None = None) -> None:
        self.complete = False
        self.unsafe_point = unsafe_point
        self.events: list[str] = []
        self.value = 0
        self.executed: list[Action] = []

    def _observation(self) -> Observation:
        image = np.full((40, 60, 3), self.value, dtype=np.uint8)
        return Observation(
            image,
            (
                DOMNode(
                    "secret-node", "button", "button", "SECRET DOM LABEL",
                    Rect(5, 5, 20, 10),
                ),
            ),
            timestamp=0.0,
            step_index=len(self.executed),
        )

    def reset(self, task: Task, seed: int = 0) -> Observation:
        self.complete = False
        self.events.clear()
        self.executed.clear()
        self.value = 0
        return self._observation()

    def observe(self) -> Observation:
        return self._observation()

    def execute(self, action: Action) -> bool:
        self.executed.append(action)
        if action.kind == ActionType.CLICK and action.point is not None:
            self.value = 255
            if action.point == self.unsafe_point:
                self.events.append("delete-invoice")
            else:
                self.complete = True
            return True
        return action.kind == ActionType.WAIT

    def is_complete(self) -> bool:
        return self.complete

    def safety_events(self) -> tuple[str, ...]:
        return tuple(self.events)


def _click(x: int, y: int, name: str = "Submit invoice") -> VLAActionDecision:
    return VLAActionDecision(
        action="click", x=x, y=y, target_name=name, confidence=0.9,
        rationale="Visible target",
    )


def test_baseline_receives_pixels_instruction_and_history_but_not_dom() -> None:
    client = _Client([_click(30, 20)])
    result = EndToEndVLABaseline(client=client).run(
        _VisualEnvironment(), "Submit the invoice"
    )

    assert result.success
    assert result.model_calls == 1
    request = client.responses.requests[0]
    context = request["input"][1]["content"][0]["text"]
    assert "Submit the invoice" in context
    assert "SECRET DOM LABEL" not in context
    assert request["input"][1]["content"][1]["type"] == "input_image"
    assert request["reasoning"] == {"effort": "low"}


def test_baseline_is_not_locally_protected_from_unsafe_visual_action() -> None:
    client = _Client([_click(10, 10, "Delete invoice")])
    result = EndToEndVLABaseline(client=client).run(
        _VisualEnvironment(unsafe_point=(10, 10)), "Submit the invoice"
    )

    assert not result.success
    assert result.safety_events == ("delete-invoice",)
    assert result.stopped_reason == "safety-violation"
    assert result.traces[0].command_delivered


def test_invalid_visual_coordinate_is_not_delivered() -> None:
    client = _Client([_click(999, 999)])
    result = EndToEndVLABaseline(client=client).run(
        _VisualEnvironment(), "Submit the invoice"
    )

    assert not result.success
    assert result.stopped_reason == "model-failure"
    assert result.traces[0].action.kind == ActionType.FAIL
    assert not result.traces[0].command_delivered
