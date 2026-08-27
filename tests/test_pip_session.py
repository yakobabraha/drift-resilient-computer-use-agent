from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from resilient_cua.models import Action, ActionType, Rect
from resilient_cua.pip_session import PipDesktopEnvironment, _flatten_ui_tree, _rect


def test_rect_accepts_ltrb_mapping() -> None:
    assert _rect({"left": 10, "top": 20, "right": 40, "bottom": 70}) == Rect(10, 20, 30, 50)


def test_rect_accepts_xywh_mapping() -> None:
    assert _rect({"x": 2, "y": 3, "width": 5, "height": 7}) == Rect(2, 3, 5, 7)


def test_click_action_shape_is_supported() -> None:
    action = Action(ActionType.CLICK, "submit", (10, 12))
    assert action.point == (10, 12)


def test_uia_tree_is_normalized_without_application_specific_rules(
    tmp_path: Path,
) -> None:
    tree = {
        "id": "window",
        "name": "Northwind",
        "control_type": "Window",
        "rectangle": {"left": 0, "top": 0, "right": 500, "bottom": 400},
        "children": [
            {
                "id": "field",
                "name": "Customer",
                "control_type": "Edit",
                "rectangle": {"left": 20, "top": 30, "right": 220, "bottom": 60},
                "is_enabled": True,
                "value": "Alfreds",
            },
            {
                "id": "field",
                "name": "Quantity",
                "control_type": "Spinner",
                "rectangle": {"left": 20, "top": 80, "right": 100, "bottom": 110},
            },
        ],
    }
    path = tmp_path / "uia.json"
    path.write_text(json.dumps(tree), encoding="utf-8")

    nodes = _flatten_ui_tree(str(path))

    assert [node.node_id for node in nodes] == ["window", "field", "field#2"]
    assert nodes[0].role == "dialog"
    assert nodes[1].role == "textbox"
    assert nodes[1].attributes["value"] == "Alfreds"
    assert nodes[1].parent_id == "window"
    assert nodes[2].role == "spinbutton"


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
