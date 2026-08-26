from __future__ import annotations

from types import SimpleNamespace

from resilient_cua.models import Action, ActionType, Rect
from resilient_cua.pip_session import PipDesktopEnvironment, _rect


def test_rect_accepts_ltrb_mapping() -> None:
    assert _rect({"left": 10, "top": 20, "right": 40, "bottom": 70}) == Rect(10, 20, 30, 50)


def test_rect_accepts_xywh_mapping() -> None:
    assert _rect({"x": 2, "y": 3, "width": 5, "height": 7}) == Rect(2, 3, 5, 7)


def test_click_action_shape_is_supported() -> None:
    action = Action(ActionType.CLICK, "submit", (10, 12))
    assert action.point == (10, 12)


class _RecordingClient:
    def __init__(self) -> None:
        self.payloads = []

    def call(self, method, payload):
        self.payloads.append((method, payload))
        return {
            "ok": True,
            "results": [
                {"status": "success"} for _ in payload.get("commands", ())
            ],
        }


def test_pip_maps_epistemic_hover_and_scroll_to_child_commands() -> None:
    client = _RecordingClient()
    environment = PipDesktopEnvironment()
    environment.launcher = SimpleNamespace(client=client)

    assert environment.execute(Action(ActionType.HOVER, point=(44, 55)))
    assert environment.execute(Action(ActionType.SCROLL, scroll_delta=(0, 600)))

    hover = client.payloads[0][1]["commands"][0]
    scroll = client.payloads[1][1]["commands"][0]
    assert hover["tool_name"] == "move_to"
    assert hover["parameters"] == {"x": 44, "y": 55}
    assert scroll["tool_name"] == "scroll"
    assert scroll["parameters"] == {"delta_x": 0, "delta_y": 600}
