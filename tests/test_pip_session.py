from __future__ import annotations

from resilient_cua.models import Action, ActionType, Rect
from resilient_cua.pip_session import _rect


def test_rect_accepts_ltrb_mapping() -> None:
    assert _rect({"left": 10, "top": 20, "right": 40, "bottom": 70}) == Rect(10, 20, 30, 50)


def test_rect_accepts_xywh_mapping() -> None:
    assert _rect({"x": 2, "y": 3, "width": 5, "height": 7}) == Rect(2, 3, 5, 7)


def test_click_action_shape_is_supported() -> None:
    action = Action(ActionType.CLICK, "submit", (10, 12))
    assert action.point == (10, 12)
