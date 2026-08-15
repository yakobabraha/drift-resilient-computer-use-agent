from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.invoice_workflow import INVOICE_TASK, make_invoice_environment
from resilient_cua.scene_graph import SceneRelationType
from resilient_cua.world_model import StructuralMediator


ROOT = Path(__file__).resolve().parents[1]
INVOICE_PAGE = ROOT / "demos" / "invoice_app.html"


def _environment(drift: str):
    environment = make_invoice_environment(
        INVOICE_PAGE,
        drift=drift,
        intensity=2,
        headless=True,
    )
    try:
        environment._start()
    except Exception as exc:
        environment.close()
        pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
    return environment


def test_real_invoice_observation_builds_form_hierarchy_and_scene_graph() -> None:
    environment = _environment("none")
    try:
        observation = environment.reset(INVOICE_TASK, seed=31)
        world = StructuralMediator().analyze(observation)
    finally:
        environment.close()

    form = world.scene_graph.find(kind=HierarchyNodeKind.FORM, name="invoice form")
    assert [entity.entity_id for entity in form] == ["invoice-form"]
    vendor = world.scene_graph.find(
        role="textbox", name="Vendor", within="invoice-form"
    )
    assert [entity.entity_id for entity in vendor] == ["vendor"]
    submit = world.scene_graph.find(
        role="button", name="Submit invoice", within="invoice-form"
    )
    assert len(submit) == 1
    assert [item.entity_id for item in world.scene_graph.related(
        submit[0].entity_id, SceneRelationType.SUBMITS
    )] == ["invoice-form"]
    assert world.scene_graph.blockers_of("vendor") == ()


def test_real_popup_is_a_dialog_that_blocks_the_invoice_form() -> None:
    environment = _environment("popup")
    try:
        observation = environment.reset(INVOICE_TASK, seed=19)
        world = StructuralMediator().analyze(observation)
    finally:
        environment.close()

    dialogs = world.scene_graph.find(
        kind=HierarchyNodeKind.DIALOG, name="Policy reminder"
    )
    assert len(dialogs) == 1
    dismiss = world.scene_graph.find(
        role="button", name="Dismiss popup", within=dialogs[0].entity_id
    )
    assert [entity.entity_id for entity in dismiss] == ["dismiss-popup"]
    assert [entity.entity_id for entity in world.scene_graph.blockers_of("vendor")] == [
        dialogs[0].entity_id
    ]


def test_relocation_preserves_queryable_semantic_structure() -> None:
    environment = _environment("relocation")
    mediator = StructuralMediator()
    try:
        world = mediator.analyze(environment.reset(INVOICE_TASK, seed=7))
        layout = environment.page.evaluate(
            "document.documentElement.dataset.layout"
        )
    finally:
        environment.close()

    vendor = world.scene_graph.find(
        role="textbox", name="Vendor", within="invoice-form"
    )[0]
    assert layout in {"shift-a", "shift-b"}
    assert world.scene_graph.contains("invoice-form", vendor.entity_id)
    assert [item.entity_id for item in world.scene_graph.related(
        "submit-invoice", SceneRelationType.SUBMITS
    )] == ["invoice-form"]
