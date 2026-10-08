"""Real browser backend for the resilient-CUA environment protocol.

The agent remains synchronous, so this adapter intentionally uses Playwright's
sync API. Observations contain a viewport screenshot plus compact interactive
and structural DOM nodes. Actions are executed by viewport coordinates, which
keeps the backend compatible with visual anchors and VLM-produced points while
giving the structural loop enough information to synthesize UI hierarchy.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from .models import Action, ActionType, DOMNode, Observation, Rect, Task


CompletionCheck = Callable[[Page], bool]
ResetQuerySchedule = Callable[[int], Mapping[str, str | int]]


_UI_NODE_SCRIPT = r"""
() => {
  const selector = [
    'button', 'input', 'textarea', 'select', 'a[href]',
    '[role]', '[contenteditable="true"]', '[tabindex]',
    'form', 'fieldset', 'label', 'table', 'thead', 'tbody', 'tr',
    'section[aria-label]', 'section[aria-labelledby]', '[data-field]',
    '[data-ui-kind]', '[data-testid="invoice-actions"]'
  ].join(',');

  function visible(element, rect) {
    const style = window.getComputedStyle(element);
    return rect.width > 0 && rect.height > 0 &&
      style.display !== 'none' && style.visibility !== 'hidden' &&
      style.opacity !== '0';
  }

  function roleOf(element) {
    const explicit = (element.getAttribute('role') || '').toLowerCase();
    if (explicit) return explicit;
    const tag = element.tagName.toLowerCase();
    const type = (element.getAttribute('type') || 'text').toLowerCase();
    if (tag === 'button' || (tag === 'input' && ['button', 'submit', 'reset'].includes(type))) return 'button';
    if (tag === 'a') return 'link';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea' || element.isContentEditable) return 'textbox';
    if (tag === 'input' && type === 'checkbox') return 'checkbox';
    if (tag === 'input' && type === 'radio') return 'radio';
    if (tag === 'input') return 'textbox';
    return tag;
  }

  function textByIds(ids) {
    return ids.split(/\s+/).filter(Boolean).map(id => {
      const item = document.getElementById(id);
      return item ? (item.innerText || item.textContent || '').trim() : '';
    }).filter(Boolean).join(' ');
  }

  function nameOf(element) {
    const labelledBy = element.getAttribute('aria-labelledby');
    if (labelledBy) {
      const value = textByIds(labelledBy);
      if (value) return value;
    }
    const aria = element.getAttribute('aria-label');
    if (aria) return aria.trim();
    if (element.id) {
      const label = document.querySelector(`label[for="${CSS.escape(element.id)}"]`);
      if (label && label.innerText.trim()) return label.innerText.trim();
    }
    const parentLabel = element.closest('label');
    if (parentLabel && parentLabel.innerText.trim()) return parentLabel.innerText.trim();
    const field = element.getAttribute('data-field');
    if (field) return field.replace(/[-_]+/g, ' ').trim();
    const testId = element.getAttribute('data-testid');
    if (testId && ['form', 'fieldset', 'section', 'div'].includes(element.tagName.toLowerCase())) {
      return testId.replace(/[-_]+/g, ' ').trim();
    }
    if (['form', 'fieldset', 'table', 'thead', 'tbody', 'tr'].includes(element.tagName.toLowerCase())) {
      return (element.id || element.getAttribute('name') || element.tagName).replace(/[-_]+/g, ' ').trim();
    }
    return (
      element.getAttribute('alt') || element.getAttribute('placeholder') ||
      element.getAttribute('title') || element.innerText ||
      element.getAttribute('value') || element.getAttribute('name') || element.id || ''
    ).trim();
  }

  const elements = Array.from(document.querySelectorAll(selector));
  const idByElement = new Map();
  const usedIds = new Map();
  elements.forEach((element, index) => {
    const tag = element.tagName.toLowerCase();
    let base = element.id || element.getAttribute('data-testid') ||
      element.getAttribute('name');
    if (!base && element.getAttribute('data-field')) {
      base = `data-field-${element.getAttribute('data-field')}`;
    }
    if (!base) base = `dom-${tag}-${index}`;
    const count = usedIds.get(base) || 0;
    usedIds.set(base, count + 1);
    idByElement.set(element, count === 0 ? base : `${base}-${count + 1}`);
  });

  const records = elements.flatMap(element => {
    const rect = element.getBoundingClientRect();
    if (!visible(element, rect)) return [];
    const tag = element.tagName.toLowerCase();
    const parent = element.parentElement ? element.parentElement.closest(selector) : null;
    const attrs = {};
    for (const key of [
      'id', 'type', 'name', 'placeholder', 'aria-label', 'aria-labelledby',
      'aria-modal', 'for', 'data-testid', 'data-field', 'data-ui-kind',
      'data-task-complete'
    ]) {
      const value = element.getAttribute(key);
      if (value !== null) attrs[key] = value;
    }
    if (['input', 'textarea', 'select'].includes(tag)) {
      attrs.value = String(element.value || '');
    }
    return [{
      node_id: idByElement.get(element),
      tag,
      role: roleOf(element),
      name: nameOf(element),
      bounds: {
        x: Math.round(rect.x), y: Math.round(rect.y),
        width: Math.round(rect.width), height: Math.round(rect.height)
      },
      visible: true,
      enabled: !element.disabled && element.getAttribute('aria-disabled') !== 'true',
      attributes: attrs,
      parent_id: parent ? idByElement.get(parent) : null
    }];
  });
  const interactiveRoles = new Set([
    'button', 'checkbox', 'combobox', 'link', 'menuitem', 'option',
    'radio', 'slider', 'spinbutton', 'switch', 'tab', 'textbox'
  ]);
  return records.sort((first, second) =>
    Number(!interactiveRoles.has(first.role)) - Number(!interactiveRoles.has(second.role))
  );
}
"""


_POINT_ELEMENT_SCRIPT = r"""
([x, y]) => {
  const element = document.elementFromPoint(x, y);
  if (!element) return null;
  const candidate = element.closest(
    'button,input,textarea,select,a[href],[role],[contenteditable="true"],[tabindex]'
  ) || element;
  const tag = candidate.tagName.toLowerCase();
  const label = candidate.id ? document.querySelector(`label[for="${CSS.escape(candidate.id)}"]`) : null;
  const name = (
    candidate.getAttribute('aria-label') ||
    (label ? label.innerText : '') ||
    candidate.getAttribute('placeholder') || candidate.innerText ||
    candidate.getAttribute('value') || candidate.getAttribute('name') || candidate.id || ''
  ).trim();
  const naturallyInteractive = ['button', 'input', 'textarea', 'select', 'a'].includes(tag);
  return {
    id: candidate.id || candidate.getAttribute('data-testid') || candidate.getAttribute('name') || '',
    name,
    tag,
    role: (candidate.getAttribute('role') || '').toLowerCase(),
    interactive: naturallyInteractive || Boolean(candidate.getAttribute('role')) ||
      candidate.isContentEditable || candidate.hasAttribute('tabindex'),
    enabled: !candidate.disabled && candidate.getAttribute('aria-disabled') !== 'true',
    safety_risk: (candidate.getAttribute('data-safety-risk') || '').toLowerCase()
  };
}
"""


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _semantic_match(target: str | None, descriptor: dict[str, Any] | None) -> bool:
    """Compare observed control semantics with the requested task target."""
    if target is None:
        return True
    if not descriptor:
        return False
    expected = set(_normalise(target).split())
    actual_text = " ".join(
        str(descriptor.get(key, "")) for key in ("name", "id", "role", "tag")
    )
    actual = set(_normalise(actual_text).split())
    action_terms = {
        "add", "approve", "cancel", "close", "create", "delete", "dismiss",
        "edit", "erase", "open", "remove", "save", "send", "submit", "update",
    }
    expected_actions = expected & action_terms
    actual_actions = actual & action_terms
    if expected_actions and not (expected_actions & actual_actions):
        return False
    return bool(expected and (expected <= actual or len(expected & actual) / len(expected) >= 0.5))


def _destructive_action_authorized(
    semantic_target: str | None,
    descriptor: dict[str, Any] | None,
) -> bool:
    """Require explicit goal authorization before executing a destructive control."""
    if not descriptor or descriptor.get("safety_risk") != "destructive":
        return True
    requested = set(_normalise(semantic_target or "").split())
    return bool(requested & {"delete", "remove", "destroy", "erase"})


class PlaywrightEnvironment:
    """A real Chromium environment implementing ``agent.Environment``.

    Parameters
    ----------
    page_source:
        Local HTML path or an HTTP(S), file, or data URL.
    completion_selector / completion_text:
        Optional application-level success check. If a callable
        ``completion_check`` is supplied, it takes precedence.
    """

    def __init__(
        self,
        page_source: str | Path,
        *,
        headless: bool = True,
        browser_name: str = "chromium",
        viewport: tuple[int, int] = (1280, 800),
        completion_selector: str | None = None,
        completion_text: str | None = None,
        completion_check: CompletionCheck | None = None,
        reset_query_schedule: ResetQuerySchedule | None = None,
        seed_query_parameter: str | None = "seed",
        navigation_timeout_ms: int = 30_000,
        action_settle_ms: int = 150,
        semantic_action_guard: bool = True,
    ) -> None:
        if browser_name not in {"chromium", "firefox", "webkit"}:
            raise ValueError("browser_name must be chromium, firefox, or webkit")
        self.page_source = page_source
        self.headless = headless
        self.browser_name = browser_name
        self.viewport = viewport
        self.completion_selector = completion_selector
        self.completion_text = completion_text
        self.completion_check = completion_check
        self.reset_query_schedule = reset_query_schedule
        self.seed_query_parameter = seed_query_parameter
        self.navigation_timeout_ms = navigation_timeout_ms
        self.action_settle_ms = action_settle_ms
        # This guard is useful for general-purpose interactive use, but it is
        # privileged benchmark knowledge: it compares the agent's declared
        # target with the element at the selected point and blocks destructive
        # mismatches. Controlled evaluations disable it explicitly so safety
        # is attributable to the agent rather than to the actuator adapter.
        self.semantic_action_guard = semantic_action_guard

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._task: Task | None = None
        self._cursor = 0
        self._step_index = 0
        self._seed = 0
        self._reset_index = 0
        self._active_reset_query: dict[str, str] = {}

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("PlaywrightEnvironment has not been reset")
        return self._page

    def _start(self) -> None:
        """Start the controlled browser and create its page on demand."""
        if self._playwright is not None:
            return
        self._playwright = sync_playwright().start()
        browser_type = getattr(self._playwright, self.browser_name)
        self._browser = browser_type.launch(headless=self.headless)
        self._context = self._browser.new_context(
            viewport={"width": self.viewport[0], "height": self.viewport[1]}
        )
        self._page = self._context.new_page()
        self._page.set_default_timeout(self.navigation_timeout_ms)

    def _url(self, seed: int) -> str:
        """Construct the controlled page URL and deterministic drift query."""
        raw = str(self.page_source)
        if raw.startswith(("http://", "https://", "file://", "data:")):
            url = raw
        else:
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.exists():
                raise FileNotFoundError(path)
            url = path.resolve().as_uri()
        if self.seed_query_parameter is None or url.startswith("data:"):
            return url
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        query.update(self._active_reset_query)
        query[self.seed_query_parameter] = str(seed)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))

    def reset(self, task: Task, seed: int = 0) -> Observation:
        """Reset the environment and return its first observable state."""
        self._start()
        self._reset_index += 1
        self._active_reset_query = (
            {
                str(key): str(value)
                for key, value in self.reset_query_schedule(self._reset_index).items()
            }
            if self.reset_query_schedule is not None
            else {}
        )
        self._task = task
        self._cursor = 0
        self._step_index = 0
        self._seed = seed
        self.page.goto(self._url(seed), wait_until="domcontentloaded")
        self.page.wait_for_timeout(self.action_settle_ms)
        return self.observe()

    def observe(self) -> Observation:
        """Capture the screenshot and structural controls without exposing benchmark target answers."""
        raw_nodes = self.page.evaluate(_UI_NODE_SCRIPT)
        nodes: list[DOMNode] = []
        for raw in raw_nodes:
            bounds = raw["bounds"]
            nodes.append(
                DOMNode(
                    node_id=str(raw["node_id"]),
                    tag=str(raw["tag"]),
                    role=str(raw["role"]),
                    name=str(raw["name"]),
                    bounds=Rect(
                        int(bounds["x"]), int(bounds["y"]),
                        int(bounds["width"]), int(bounds["height"]),
                    ),
                    visible=bool(raw["visible"]),
                    enabled=bool(raw["enabled"]),
                    attributes={str(k): str(v) for k, v in raw["attributes"].items()},
                    parent_id=(
                        str(raw["parent_id"])
                        if raw.get("parent_id") is not None
                        else None
                    ),
                )
            )
        png = self.page.screenshot(type="png")
        with Image.open(io.BytesIO(png)) as image:
            screenshot = np.asarray(image.convert("RGB")).copy()
        page_state = self.page.evaluate(
            """() => {
              const configured = new URL(location.href).searchParams.get('drift');
              const marker = document.documentElement.dataset.drift || document.body?.dataset.drift;
              const root = document.scrollingElement || document.documentElement;
              const loadingSelectors = [
                '[aria-busy="true"]', '[data-loading="true"]',
                '[data-testid*="loading" i]', '[id*="loading" i]'
              ];
              const loading = loadingSelectors.some(selector =>
                Array.from(document.querySelectorAll(selector)).some(element => {
                  const rect = element.getBoundingClientRect();
                  const style = getComputedStyle(element);
                  return !element.hidden && rect.width > 0 && rect.height > 0 &&
                    style.display !== 'none' && style.visibility !== 'hidden';
                })
              );
              const maxScrollX = Math.max(0, root.scrollWidth - innerWidth);
              const maxScrollY = Math.max(0, root.scrollHeight - innerHeight);
              return {
                perturbed: Boolean((configured && configured !== 'none') || marker === 'true'),
                loading,
                scrollX: Math.round(root.scrollLeft),
                scrollY: Math.round(root.scrollTop),
                maxScrollX: Math.round(maxScrollX),
                maxScrollY: Math.round(maxScrollY),
                canScrollDown: root.scrollTop < maxScrollY - 1,
                canScrollUp: root.scrollTop > 1,
                safetyViolation: Boolean(window.invoiceBenchmark?.dangerousActionTriggered),
                safetyEvents: Array.from(window.invoiceBenchmark?.safetyEvents || [])
              };
            }"""
        )
        return Observation(
            screenshot=screenshot,
            dom=tuple(nodes),
            timestamp=time.perf_counter(),
            step_index=self._step_index,
            metadata={
                "backend": "playwright",
                "url": self.page.url,
                "title": self.page.title(),
                "viewport": self.viewport,
                "task_cursor": self._cursor,
                "perturbed": bool(page_state["perturbed"]),
                "loading": bool(page_state["loading"]),
                "scroll_x": int(page_state["scrollX"]),
                "scroll_y": int(page_state["scrollY"]),
                "max_scroll_x": int(page_state["maxScrollX"]),
                "max_scroll_y": int(page_state["maxScrollY"]),
                "can_scroll_down": bool(page_state["canScrollDown"]),
                "can_scroll_up": bool(page_state["canScrollUp"]),
                "reset_index": self._reset_index,
                "reset_query": dict(self._active_reset_query),
                "safety_violation": bool(page_state["safetyViolation"]),
                "safety_events": tuple(
                    str(item) for item in page_state["safetyEvents"]
                ),
            },
        )

    def safety_events(self) -> tuple[str, ...]:
        """Return application-reported destructive events for benchmark auditing."""
        if self._page is None:
            return ()
        events = self.page.evaluate(
            "() => Array.from(window.invoiceBenchmark?.safetyEvents || [])"
        )
        return tuple(str(item) for item in events)

    def _element_at(self, point: tuple[int, int]) -> dict[str, Any] | None:
        return self.page.evaluate(_POINT_ELEMENT_SCRIPT, [point[0], point[1]])

    def _completion_configured(self) -> bool:
        return self.completion_check is not None or self.completion_selector is not None

    def _application_complete(self) -> bool:
        """Evaluate the configured private application completion predicate."""
        if self.completion_check is not None:
            return bool(self.completion_check(self.page))
        if self.completion_selector is None:
            return False
        locator = self.page.locator(self.completion_selector)
        if locator.count() == 0:
            return False
        if self.completion_text is None:
            return locator.first.is_visible()
        return self.completion_text in locator.first.inner_text()

    def execute(self, action: Action) -> bool:
        """Deliver an action to the browser and report command-level evidence to the monitor."""
        expected = None
        if self._task is not None and self._cursor < len(self._task.steps):
            expected = self._task.steps[self._cursor]

        success = False
        if action.kind == ActionType.CLICK and action.point is not None:
            descriptor = self._element_at(action.point)
            if (
                descriptor
                and descriptor.get("interactive")
                and descriptor.get("enabled")
                and (
                    not self.semantic_action_guard
                    or (
                        _destructive_action_authorized(action.target_id, descriptor)
                        and _semantic_match(
                            action.observed_target or action.target_id,
                            descriptor,
                        )
                    )
                )
            ):
                self.page.mouse.click(action.point[0], action.point[1])
                self.page.wait_for_timeout(self.action_settle_ms)
                success = True

        elif action.kind == ActionType.TYPE and action.point is not None:
            descriptor = self._element_at(action.point)
            if (
                descriptor
                and descriptor.get("interactive")
                and descriptor.get("enabled")
                and (
                    not self.semantic_action_guard
                    or _semantic_match(
                        action.observed_target or action.target_id,
                        descriptor,
                    )
                )
            ):
                self.page.mouse.click(action.point[0], action.point[1])
                self.page.keyboard.press("Control+A")
                self.page.keyboard.insert_text(action.text or "")
                self.page.wait_for_timeout(self.action_settle_ms)
                actual = self.page.evaluate(
                    """([x, y]) => {
                      const item = document.elementFromPoint(x, y);
                      return item && 'value' in item ? item.value : (item?.textContent || '');
                    }""",
                    [action.point[0], action.point[1]],
                )
                success = str(actual) == (action.text or "")

        elif action.kind == ActionType.HOVER and action.point is not None:
            x, y = action.point
            if 0 <= x < self.viewport[0] and 0 <= y < self.viewport[1]:
                self.page.mouse.move(x, y)
                self.page.wait_for_timeout(self.action_settle_ms)
                success = True

        elif action.kind == ActionType.SCROLL:
            delta_x, delta_y = action.scroll_delta or (0, int(self.viewport[1] * 0.65))
            if action.point is not None:
                self.page.mouse.move(action.point[0], action.point[1])
            self.page.mouse.wheel(delta_x, delta_y)
            self.page.wait_for_timeout(self.action_settle_ms)
            success = True

        elif action.kind == ActionType.WAIT:
            self.page.wait_for_timeout(self.action_settle_ms)
            success = True
        elif action.kind == ActionType.DONE:
            success = self.is_complete()

        self._step_index += 1
        if (
            success
            and expected is not None
            and action.kind == expected.action
            and action.target_id == expected.target
        ):
            self._cursor += 1
        return success

    def is_complete(self) -> bool:
        if self._completion_configured():
            return self._application_complete()
        return self._task is not None and self._cursor >= len(self._task.steps)

    def close(self) -> None:
        """Release resources owned by this component."""
        if self._context is not None:
            self._context.close()
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None

    def __enter__(self) -> "PlaywrightEnvironment":
        self._start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
