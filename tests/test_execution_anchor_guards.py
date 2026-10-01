from __future__ import annotations

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator
from resilient_cua.models import ActionType, FusedTarget, Rect
from resilient_cua.planning import (
    Condition,
    ConditionKind,
    EntityQuery,
    PlanStep,
)
from resilient_cua.scene_graph import SemanticSceneGraph


def _coordinator() -> ExecutionCoordinator:
    controller = HierarchicalHybridAgent(
        AgentConfig(confidence_threshold=0.9)
    )
    return ExecutionCoordinator(object(), controller)  # type: ignore[arg-type]


def _grounding(*, conflicts: tuple[str, ...] = ()) -> FusedTarget:
    return FusedTarget(
        "order.lines.quantity",
        Rect(100, 50, 80, 24),
        1.0,
        0.2,
        1.0,
        "visual-only",
        conflicts=conflicts,
    )


def _intrinsic_step(action: ActionType = ActionType.TYPE) -> PlanStep:
    target = EntityQuery(
        "order.lines.quantity",
        role="textbox",
        contexts=(),
        description="Enter the quantity in the first order line",
    )
    preconditions = tuple(
        Condition(kind, target)
        for kind in (
            ConditionKind.EXISTS,
            ConditionKind.ENABLED,
            ConditionKind.UNBLOCKED,
        )
    )
    return PlanStep(
        "quantity",
        action,
        target,
        value="5" if action == ActionType.TYPE else None,
        preconditions=preconditions,
    )


def test_verified_type_anchor_can_discharge_only_intrinsic_target_guards() -> None:
    assert _coordinator()._preconditions_with_verified_anchor(
        _intrinsic_step(),
        SemanticSceneGraph({}, (), ""),
        _grounding(),
    )


def test_anchor_guard_fallback_rejects_clicks_and_semantic_conflicts() -> None:
    coordinator = _coordinator()
    graph = SemanticSceneGraph({}, (), "")

    assert not coordinator._preconditions_with_verified_anchor(
        _intrinsic_step(ActionType.CLICK),
        graph,
        _grounding(),
    )
    assert not coordinator._preconditions_with_verified_anchor(
        _intrinsic_step(),
        graph,
        _grounding(conflicts=("text-disagreement",)),
    )


def test_click_intrinsic_guards_require_agreeing_visual_and_structural_evidence() -> None:
    coordinator = _coordinator()
    graph = SemanticSceneGraph({}, (), "")
    corroborated = FusedTarget(
        "order.lines.quantity",
        Rect(100, 50, 80, 24),
        1.0,
        1.0,
        1.0,
        "visual-structural-fusion",
    )

    assert coordinator._preconditions_with_verified_anchor(
        _intrinsic_step(ActionType.CLICK),
        graph,
        corroborated,
    )
    assert not coordinator._preconditions_with_verified_anchor(
        _intrinsic_step(ActionType.CLICK),
        graph,
        FusedTarget(
            "order.lines.quantity",
            Rect(100, 50, 80, 24),
            1.0,
            1.0,
            1.0,
            "visual-only",
        ),
    )


def test_click_precondition_accepts_only_matching_verified_semantic_effect() -> None:
    coordinator = _coordinator()
    graph = SemanticSceneGraph({}, (), "")
    field = EntityQuery("invoice.vendor", role="textbox")
    verified = Condition(
        ConditionKind.PROPERTY_EQUALS,
        field,
        property_name="value",
        expected_value="ACME GmbH",
    )
    submit = EntityQuery("invoice.submit", role="button")
    step = PlanStep(
        "submit",
        ActionType.CLICK,
        submit,
        preconditions=(verified,),
    )

    assert coordinator._preconditions_with_verified_anchor(
        step,
        graph,
        FusedTarget(
            "invoice.submit", Rect(10, 10, 80, 30), 1.0, 1.0, 1.0,
            "visual-structural-fusion",
        ),
        (verified,),
    )
    wrong_value = Condition(
        ConditionKind.PROPERTY_EQUALS,
        field,
        property_name="value",
        expected_value="Other vendor",
    )
    assert not coordinator._preconditions_with_verified_anchor(
        step,
        graph,
        FusedTarget(
            "invoice.submit", Rect(10, 10, 80, 30), 1.0, 1.0, 1.0,
            "visual-structural-fusion",
        ),
        (wrong_value,),
    )


def test_different_semantic_anchors_cannot_claim_same_control() -> None:
    claims = {"order.employee": Rect(100, 40, 80, 24)}

    collision = ExecutionCoordinator._claimed_anchor_collision(
        "order.shipper",
        Rect(102, 41, 78, 23),
        claims,
    )

    assert collision == "order.employee"
    assert (
        ExecutionCoordinator._claimed_anchor_collision(
            "order.shipper",
            Rect(100, 80, 80, 24),
            claims,
        )
        is None
    )
