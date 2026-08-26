"""Bridge between the resilient-CUA prototype and the reused PiP session tool.

The low-level session implementation lives in ``tools/pip_child_session``.
This module keeps that vendored code behind a small interface used by the
thesis prototype.  ``local`` mode uses the current Windows desktop; the
``coordinator`` mode uses a real Windows child session when the host supports
it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .models import Action, ActionType, DOMNode, Observation, Rect, Task


def _tool_root() -> Path:
    root = Path(__file__).resolve().parents[1] / "tools" / "pip_child_session"
    if not root.exists():
        raise RuntimeError(
            "PiP session tool is missing. Expected it at "
            f"{root}. Re-copy tools/pip_child_session from private-upstream."
        )
    return root


def _launcher_class() -> type:
    tool_root = _tool_root()
    if str(tool_root) not in sys.path:
        sys.path.insert(0, str(tool_root))
    from pip_session.host_rpc import ChildSessionLauncher

    return ChildSessionLauncher


def _rect(raw: Any) -> Rect | None:
    """Accept the rectangle shapes produced by different UFO/pywinauto versions."""
    if isinstance(raw, dict):
        left = raw.get("left", raw.get("x"))
        top = raw.get("top", raw.get("y"))
        right = raw.get("right")
        bottom = raw.get("bottom")
        width = raw.get("width")
        height = raw.get("height")
        if left is not None and top is not None:
            if width is None and right is not None:
                width = int(right) - int(left)
            if height is None and bottom is not None:
                height = int(bottom) - int(top)
            if width is not None and height is not None:
                return Rect(int(left), int(top), max(0, int(width)), max(0, int(height)))
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        left, top, right, bottom = (int(value) for value in raw)
        return Rect(left, top, max(0, right - left), max(0, bottom - top))
    return None


def _flatten_ui_tree(path: str | None) -> tuple[DOMNode, ...]:
    if not path:
        return ()
    tree_path = Path(path)
    if not tree_path.exists():
        return ()
    root = json.loads(tree_path.read_text(encoding="utf-8"))
    nodes: list[DOMNode] = []

    def visit(node: Any, index: list[int]) -> None:
        if not isinstance(node, dict):
            return
        bounds = _rect(node.get("rectangle") or node.get("bounds"))
        if bounds is not None and bounds.width and bounds.height:
            node_id = str(node.get("id") or node.get("automation_id") or f"uia-{index[0]}")
            role = str(node.get("control_type") or node.get("role") or "control").lower()
            name = str(node.get("name") or node.get("control_text") or "")
            nodes.append(DOMNode(node_id, role, role, name, bounds))
            index[0] += 1
        for child in node.get("children", ()) or ():
            visit(child, index)

    visit(root, [0])
    return tuple(nodes)


class PipDesktopEnvironment:
    """Desktop environment backed by the PiP named-pipe protocol.

    It satisfies the prototype's ``Environment`` protocol.  Completion here
    means that each requested action was accepted by the child dispatcher;
    a real benchmark must additionally provide an application-specific state
    verifier (for example, database checks for Microsoft Access).
    """

    def __init__(
        self,
        mode: str = "local",
        *,
        with_ui_tree: bool = True,
        target: str = "desktop",
    ) -> None:
        if mode not in {"local", "coordinator"}:
            raise ValueError("mode must be 'local' or 'coordinator'")
        self.mode = mode
        self.with_ui_tree = with_ui_tree
        self.target = target
        self.launcher: Any = None
        self.dispatcher: Any = None
        self.task: Task | None = None
        self.cursor = 0
        self.step_index = 0

    def start(self) -> None:
        if self.launcher is not None:
            return
        launcher_cls = _launcher_class()
        self.launcher = launcher_cls(mode=self.mode)
        self.dispatcher = self.launcher.start(ready_timeout=180.0)

    def reset(self, task: Task, seed: int = 0) -> Observation:
        del seed  # the real desktop is not seeded
        self.start()
        self.task = task
        self.cursor = 0
        self.step_index = 0
        return self.observe()

    def ping(self) -> dict[str, Any]:
        self.start()
        return self.launcher.client.call("ping", {})

    def observe(self) -> Observation:
        self.start()
        reply = self.launcher.client.call(
            "observe",
            {
                "target": self.target,
                "with_ui_tree": self.with_ui_tree,
                "settle_seconds": 0.2,
            },
        )
        if not reply.get("ok"):
            raise RuntimeError(
                f"PiP observation failed during {reply.get('stage')}: {reply.get('error')}"
            )
        screenshot_path = Path(reply["screenshot"])
        screenshot = np.asarray(Image.open(screenshot_path).convert("RGB"))
        return Observation(
            screenshot=screenshot,
            dom=_flatten_ui_tree(reply.get("ui_tree")),
            timestamp=time.perf_counter(),
            step_index=self.step_index,
            metadata={
                "session_mode": self.mode,
                "isolated": self.mode == "coordinator",
                "title": reply.get("title"),
                "screenshot_path": str(screenshot_path),
                "ui_tree_path": reply.get("ui_tree"),
                "ui_tree_error": reply.get("ui_tree_error"),
                "perturbed": False,
            },
        )

    def execute(self, action: Action) -> bool:
        self.start()
        if action.kind == ActionType.DONE:
            return self.is_complete()
        if action.kind == ActionType.FAIL:
            return False
        if action.kind == ActionType.CLICK:
            if action.point is None:
                return False
            commands = [
                {"tool_name": "click_at", "parameters": {"x": action.point[0], "y": action.point[1]}}
            ]
        elif action.kind == ActionType.TYPE:
            commands = []
            if action.point is not None:
                commands.append(
                    {"tool_name": "click_at", "parameters": {"x": action.point[0], "y": action.point[1]}}
                )
            commands.append({"tool_name": "type_text", "parameters": {"text": action.text or ""}})
        elif action.kind == ActionType.HOVER:
            if action.point is None:
                return False
            commands = [
                {
                    "tool_name": "move_to",
                    "parameters": {"x": action.point[0], "y": action.point[1]},
                }
            ]
        elif action.kind == ActionType.SCROLL:
            delta_x, delta_y = action.scroll_delta or (0, 520)
            commands = [
                {
                    "tool_name": "scroll",
                    "parameters": {"delta_x": delta_x, "delta_y": delta_y},
                }
            ]
        elif action.kind == ActionType.WAIT:
            commands = [{"tool_name": "wait", "parameters": {"seconds": 0.5}}]
        else:
            return False

        payload = []
        for index, command in enumerate(commands):
            payload.append(
                {
                    **command,
                    "call_id": f"resilient-cua-{self.step_index}-{index}",
                }
            )
        reply = self.launcher.client.call(
            "execute_commands",
            {"commands": payload},
        )
        results = reply.get("results", [])
        success = bool(
            reply.get("ok")
            and len(results) == len(payload)
            and all(result.get("status") == "success" for result in results)
        )
        self.step_index += 1
        if success and self.task is not None and self.cursor < len(self.task.steps):
            expected = self.task.steps[self.cursor]
            if action.kind == expected.action and action.target_id == expected.target:
                self.cursor += 1
        return success

    def is_complete(self) -> bool:
        return self.task is not None and self.cursor >= len(self.task.steps)

    def close(self) -> None:
        if self.launcher is not None:
            self.launcher.stop(timeout=10.0)
        self.launcher = None
        self.dispatcher = None

    def __enter__(self) -> "PipDesktopEnvironment":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
