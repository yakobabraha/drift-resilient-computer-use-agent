from __future__ import annotations

from types import SimpleNamespace

import pytest

from resilient_cua.access_environment import (
    AccessDatabaseReader,
    AccessDesktopEnvironment,
    NorthwindCustomerEnvironment,
    NorthwindCustomerPlanner,
    _access_text,
    _uia_role,
)
from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.models import Action, ActionType, Rect
from resilient_cua.planning import ConditionKind, Goal
from resilient_cua.scene_graph import (
    SceneEntity,
    SceneRelation,
    SceneRelationType,
    SemanticSceneGraph,
)


def _entity(
    entity_id: str,
    kind: HierarchyNodeKind,
    role: str,
    name: str,
    *,
    properties: dict[str, str] | None = None,
) -> SceneEntity:
    return SceneEntity(
        entity_id,
        kind,
        role,
        name,
        Rect(0, 0, 100, 30),
        True,
        entity_id,
        properties or {},
    )


def _graph(city: str = "Seattle") -> SemanticSceneGraph:
    entities = {
        "ui-root": _entity(
            "ui-root", HierarchyNodeKind.SCREEN, "screen", "Microsoft Access"
        ),
        "access-txtcity": _entity(
            "access-txtcity",
            HierarchyNodeKind.CONTROL,
            "textbox",
            "txtCity",
            properties={"value": city},
        ),
        NorthwindCustomerEnvironment.STATE_NODE_ID: _entity(
            NorthwindCustomerEnvironment.STATE_NODE_ID,
            HierarchyNodeKind.STATUS,
            "status",
            "Customer database state",
            properties={
                "record_exists": "true",
                "customer_name": "Alice Johnson",
                "city": city,
            },
        ),
    }
    relations = tuple(
        SceneRelation("ui-root", SceneRelationType.CONTAINS, target, 1.0)
        for target in entities
        if target != "ui-root"
    )
    return SemanticSceneGraph(entities, relations, "ui-root")


def test_northwind_planner_creates_one_verified_gui_edit() -> None:
    planner = NorthwindCustomerPlanner()
    goal = planner.goal("Alice Johnson", "Munich")

    plan = planner.create_plan(goal, _graph())

    assert plan.planner_name == "deterministic-northwind-planner"
    assert len(plan.steps) == 1
    step = plan.steps[0]
    assert step.step_id == "update-customer-city"
    assert step.action == ActionType.TYPE
    assert step.target.semantic_name == "northwind.customer.city"
    assert step.target.observed_name == "txtCity"
    assert step.value == "Munich"
    assert {item.kind for item in step.preconditions} == {
        ConditionKind.EXISTS,
        ConditionKind.ENABLED,
        ConditionKind.UNBLOCKED,
        ConditionKind.PROPERTY_EQUALS,
    }
    assert step.preconditions_satisfied(_graph())
    assert not step.postconditions_satisfied(_graph())
    assert step.postconditions_satisfied(_graph("Munich"))


def test_northwind_plan_is_complete_only_with_database_evidence() -> None:
    planner = NorthwindCustomerPlanner()
    goal = planner.goal("Alice Johnson", "Munich")

    plan = planner.create_plan(goal, _graph("Munich"))

    assert plan.complete
    assert plan.goal_satisfied(_graph("Munich"))


def test_northwind_planner_rejects_incomplete_or_unrelated_goals() -> None:
    planner = NorthwindCustomerPlanner()
    with pytest.raises(ValueError):
        planner.create_plan(Goal(planner.GOAL_NAME, {"customer_name": "Alice"}), _graph())
    with pytest.raises(ValueError):
        planner.create_plan(Goal("delete_customer"), _graph())


def test_access_query_boundaries_escape_values_and_reject_identifiers() -> None:
    assert _access_text("O'Brian") == "O''Brian"
    assert AccessDatabaseReader._identifier("CustomerName") == "[CustomerName]"
    with pytest.raises(ValueError):
        AccessDatabaseReader._identifier("Customers; DROP TABLE Customers")


def test_access_uia_roles_match_agent_roles() -> None:
    assert _uia_role("Edit") == "textbox"
    assert _uia_role("SplitButton") == "button"
    assert _uia_role("Window") == "form"


def test_visual_only_observation_never_collects_uia_or_database_state() -> None:
    environment = AccessDesktopEnvironment.__new__(AccessDesktopEnvironment)
    environment.visual_only = True
    environment._step_index = 3
    environment._window = SimpleNamespace(window_text=lambda: "Microsoft Access")
    environment.working_database = "secret.accdb"
    environment.state_provider = lambda _path: (_ for _ in ()).throw(
        AssertionError("database state must not be exposed")
    )
    environment._screenshot = lambda: (
        __import__("numpy").zeros((80, 120, 3), dtype="uint8"),
        (10, 20),
    )
    environment._uia_nodes = lambda *_args: (_ for _ in ()).throw(
        AssertionError("UIA must not be observed")
    )
    environment._observation_metadata = lambda: {}

    observation = environment.observe()

    assert observation.dom == ()
    assert observation.metadata["backend"] == "access-visual-only"
    assert observation.metadata["structural_fast_path"] is False
    assert "working_database" not in observation.metadata


def test_visual_only_type_uses_only_coordinate_gated_uia_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, ...]] = []
    fake_pyautogui = SimpleNamespace(
        click=lambda *args: calls.append(("click", *args)),
        hotkey=lambda *args: calls.append(("hotkey", *args)),
        moveTo=lambda *args: calls.append(("moveTo", *args)),
        write=lambda *args, **kwargs: calls.append(
            ("write", *args, kwargs.get("interval"))
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "pyautogui", fake_pyautogui)

    environment = AccessDesktopEnvironment.__new__(AccessDesktopEnvironment)
    environment.visual_only = True
    environment._window = SimpleNamespace(set_focus=lambda: None)
    environment._screen_point = lambda point: (point[0] + 10, point[1] + 20)
    selected_control = object()
    environment._control_at_point = lambda point: (
        calls.append(("hit-test", point)) or selected_control
    )
    environment._type_into_control = lambda control, text: (
        calls.append(("type", control, text)) or True
    )
    environment._commit_active_record = lambda: (
        calls.append(("commit",)) or True
    )
    environment.action_settle_ms = 0
    environment._step_index = 0

    delivered = environment.execute(
        Action(ActionType.TYPE, "order.customer", (30, 40), "ALFKI")
    )

    assert delivered
    assert calls == [
        ("hit-test", (30, 40)),
        ("type", selected_control, "ALFKI"),
        ("commit",),
        ("moveTo", 18, 28),
    ]


def test_explicit_hover_keeps_pointer_on_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, ...]] = []
    fake_pyautogui = SimpleNamespace(
        moveTo=lambda *args: calls.append(("moveTo", *args)),
    )
    monkeypatch.setitem(__import__("sys").modules, "pyautogui", fake_pyautogui)
    environment = AccessDesktopEnvironment.__new__(AccessDesktopEnvironment)
    environment._window = SimpleNamespace(set_focus=lambda: None)
    environment._screen_point = lambda point: (point[0] + 10, point[1] + 20)
    environment._control_at_point = lambda _point: None
    environment.action_settle_ms = 0
    environment._step_index = 0

    delivered = environment.execute(
        Action(ActionType.HOVER, "order.shipper", (30, 40))
    )

    assert delivered
    assert calls == [("moveTo", 40, 60)]


def test_type_command_does_not_implicitly_navigate_to_another_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeControl:
        def __init__(self) -> None:
            self.iface_value = SimpleNamespace(CurrentValue="")
            self.keys: list[str] = []

        def click_input(self) -> None:
            pass

        def type_keys(self, keys: str, **_kwargs: object) -> None:
            self.keys.append(keys)
            if keys == "^a{BACKSPACE}":
                self.iface_value.CurrentValue = ""
            else:
                self.iface_value.CurrentValue = keys

    monkeypatch.setattr("resilient_cua.access_environment.time.sleep", lambda _: None)
    control = FakeControl()

    assert AccessDesktopEnvironment._type_into_control(control, "5")
    assert control.keys == ["^a{BACKSPACE}", "5"]


def test_access_record_commit_saves_without_keyboard_navigation() -> None:
    commands: list[int] = []
    environment = AccessDesktopEnvironment.__new__(AccessDesktopEnvironment)
    environment._access = SimpleNamespace(
        DoCmd=SimpleNamespace(RunCommand=commands.append)
    )

    assert environment._commit_active_record()
    assert commands == [97]


def test_created_form_is_saved_before_non_prompting_close_and_rename() -> None:
    calls: list[tuple[object, ...]] = []
    commands = SimpleNamespace(
        Save=lambda *args: calls.append(("save", *args)),
        Close=lambda *args: calls.append(("close", *args)),
        Rename=lambda *args: calls.append(("rename", *args)),
    )

    AccessDesktopEnvironment._persist_created_form(
        SimpleNamespace(DoCmd=commands),
        "Formular1",
        "ResilientOrderEntry",
    )

    assert calls == [
        ("save", 2, "Formular1"),
        ("close", 2, "Formular1", 2),
        ("rename", "ResilientOrderEntry", 2, "Formular1"),
    ]


def test_access_shutdown_discards_unsaved_design_objects_without_prompt() -> None:
    quit_options: list[int] = []
    environment = AccessDesktopEnvironment.__new__(AccessDesktopEnvironment)
    environment._access = SimpleNamespace(Quit=quit_options.append)
    environment._window = object()

    environment._stop_application()

    assert quit_options == [2]
    assert environment._access is None
    assert environment._window is None
