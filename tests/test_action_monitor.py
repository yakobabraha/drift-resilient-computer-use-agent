from __future__ import annotations

import numpy as np
import pytest

from resilient_cua.action_monitor import (
    ActionMonitor,
    ActionMonitorConfig,
)
from resilient_cua.models import Action, ActionType, DOMNode, Observation, Rect


TARGET = Rect(20, 15, 30, 20)


def _observation(image: np.ndarray) -> Observation:
    return Observation(
        image,
        (DOMNode("save", "button", "button", "Save", TARGET),),
        0.0,
        0,
    )


def _images(*, target_changed: bool = False, elsewhere_changed: bool = False):
    before = np.full((80, 100, 3), 240, dtype=np.uint8)
    after = before.copy()
    if target_changed:
        after[20:29, 28:42] = 25
    if elsewhere_changed:
        after[60:70, 70:90] = 40
    return before, after


def test_acceptance_requires_delivery_visual_response_and_semantic_effect() -> None:
    before, after = _images(target_changed=True)
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.CLICK, "Save", TARGET.center),
        command_delivered=True,
        semantic_effect_observed=True,
    )

    assert evidence.command_delivered
    assert evidence.visual_response_observed
    assert evidence.semantic_effect_observed
    assert evidence.target_change_score > 0
    assert evidence.accepted
    assert evidence.failure_category is None


def test_command_success_without_visible_reaction_is_rejected() -> None:
    before, after = _images()
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.CLICK, "Save", TARGET.center),
        command_delivered=True,
        semantic_effect_observed=True,
    )

    assert not evidence.visual_response_observed
    assert not evidence.accepted
    assert evidence.failure_category == "no-visible-ui-response"


def test_idempotent_type_accepts_exact_semantic_value_without_pixel_delta() -> None:
    before, after = _images()
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.TYPE, "Customer ID", TARGET.center, "ALFKI"),
        command_delivered=True,
        semantic_effect_observed=True,
    )

    assert not evidence.visual_response_observed
    assert evidence.semantic_effect_observed
    assert evidence.accepted
    assert evidence.failure_category is None


def test_idempotent_type_still_requires_successful_delivery() -> None:
    before, after = _images()
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.TYPE, "Customer ID", TARGET.center, "ALFKI"),
        command_delivered=False,
        semantic_effect_observed=True,
    )

    assert not evidence.accepted
    assert evidence.failure_category == "command-not-delivered"


def test_visible_wrong_effect_is_classified_as_semantic_failure() -> None:
    before, after = _images(elsewhere_changed=True)
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.CLICK, "Save", TARGET.center),
        command_delivered=True,
        semantic_effect_observed=False,
    )

    assert evidence.visual_response_observed
    assert not evidence.semantic_effect_observed
    assert not evidence.accepted
    assert evidence.failure_category == "semantic-effect-not-observed"


def test_failed_delivery_has_priority_over_other_evidence() -> None:
    before, after = _images(target_changed=True)
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.CLICK, "Save", TARGET.center),
        command_delivered=False,
        semantic_effect_observed=True,
    )

    assert evidence.visual_response_observed
    assert not evidence.accepted
    assert evidence.failure_category == "command-not-delivered"


def test_monitor_configuration_rejects_invalid_polling_budget() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        ActionMonitorConfig(max_observations=0)
    with pytest.raises(ValueError, match="screen_sample_stride"):
        ActionMonitorConfig(screen_sample_stride=0)


def test_epistemic_action_records_information_without_advancing_task() -> None:
    before, after = _images(target_changed=True)
    evidence = ActionMonitor().assess(
        _observation(before),
        _observation(after),
        action=Action(ActionType.HOVER, "Save", TARGET.center),
        command_delivered=True,
        semantic_effect_observed=False,
        epistemic=True,
    )

    assert evidence.information_gain_observed
    assert not evidence.accepted
    assert evidence.failure_category is None
