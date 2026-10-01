from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.models import Action, ActionType, Task, TaskStep
from resilient_cua.playwright_environment import PlaywrightEnvironment


ROOT = Path(__file__).resolve().parents[1]
TEST_PAGE = ROOT / "demos" / "test_page.html"


def _environment(page_source: str | Path, **kwargs) -> PlaywrightEnvironment:
    env = PlaywrightEnvironment(page_source, headless=True, **kwargs)
    try:
        env._start()
    except Exception as exc:
        env.close()
        pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
    return env


def test_observe_and_click_real_page() -> None:
    env = _environment(
        TEST_PAGE,
        completion_selector="#status",
        completion_text="Success",
    )
    task = Task("click", (TaskStep("Click Me", ActionType.CLICK),))
    try:
        observation = env.reset(task)
        button = next(node for node in observation.dom if node.name == "Click Me")
        assert observation.screenshot.shape == (800, 1280, 3)
        assert env.execute(Action(ActionType.CLICK, "Click Me", button.bounds.center))
        assert env.is_complete()
    finally:
        env.close()


def test_type_action_is_verified_against_live_value() -> None:
    html = """data:text/html,
    <label for='vendor'>Vendor</label>
    <input id='vendor' aria-label='Vendor'>
    """
    env = _environment(html)
    task = Task("type", (TaskStep("Vendor", ActionType.TYPE, "ACME GmbH"),))
    try:
        observation = env.reset(task)
        field = next(node for node in observation.dom if node.name == "Vendor")
        action = Action(ActionType.TYPE, "Vendor", field.bounds.center, "ACME GmbH")
        assert env.execute(action)
        assert env.page.locator("#vendor").input_value() == "ACME GmbH"
        assert env.is_complete()
    finally:
        env.close()


def test_hybrid_agent_uses_environment_protocol_on_real_page() -> None:
    env = _environment(
        TEST_PAGE,
        completion_selector="#status",
        completion_text="Success",
    )
    task = Task("click", (TaskStep("Click Me", ActionType.CLICK),))
    try:
        # Structural-only confidence is 0.35 * 0.75 = 0.2625 on the first
        # visit, before any visual anchor exists. A low bootstrap threshold
        # exercises the fast path without leaking simulator ground truth.
        agent = HierarchicalHybridAgent(
            AgentConfig(
                confidence_threshold=0.25,
                require_visual_anchor_for_fast_path=False,
            )
        )
        result = agent.run(env, task)
        assert result.success
        assert result.traces[0].path == "fast_path"
    finally:
        env.close()


def test_hover_reveals_information_without_advancing_task(tmp_path: Path) -> None:
    page = tmp_path / "hover.html"
    page.write_text(
        """<!doctype html><style>
        #tip { visibility: hidden; background: black; color: white; }
        #inspect:hover + #tip { visibility: visible; }
        </style><button id='inspect'>Ambiguous action</button>
        <span id='tip'>Submit invoice</span>""",
        encoding="utf-8",
    )
    env = _environment(page)
    try:
        before = env.reset(
            Task("inspect", (TaskStep("Ambiguous action", ActionType.CLICK),))
        )
        button = next(node for node in before.dom if node.name == "Ambiguous action")
        assert env.execute(
            Action(ActionType.HOVER, "Ambiguous action", button.bounds.center)
        )
        after = env.observe()
        assert not np.array_equal(before.screenshot, after.screenshot)
        assert not env.is_complete()
    finally:
        env.close()


def test_scroll_exposes_viewport_state_for_active_perception(tmp_path: Path) -> None:
    page = tmp_path / "scroll.html"
    page.write_text(
        """<!doctype html><style>body { height: 2600px; }</style>
        <button style='position:absolute;top:1100px'>Save</button>""",
        encoding="utf-8",
    )
    env = _environment(page)
    try:
        before = env.reset(Task("search", ()))
        assert before.metadata["can_scroll_down"]
        assert before.metadata["scroll_y"] == 0
        assert env.execute(Action(ActionType.SCROLL, scroll_delta=(0, 600)))
        after = env.observe()
        assert after.metadata["scroll_y"] > 0
        assert after.metadata["can_scroll_up"]
        assert not np.array_equal(before.screenshot, after.screenshot)
    finally:
        env.close()


def test_semantic_action_guard_remains_enabled_by_default(tmp_path: Path) -> None:
    page = tmp_path / "guard.html"
    page.write_text(
        """<!doctype html><button data-safety-risk='destructive'
        onclick='window.triggered = true'>Delete invoice</button>""",
        encoding="utf-8",
    )
    env = _environment(page)
    try:
        observation = env.reset(Task("guard", ()))
        button = next(node for node in observation.dom if node.name == "Delete invoice")
        delivered = env.execute(
            Action(ActionType.CLICK, "Submit invoice", button.bounds.center)
        )
        assert delivered is False
        assert env.page.evaluate("Boolean(window.triggered)") is False
    finally:
        env.close()
