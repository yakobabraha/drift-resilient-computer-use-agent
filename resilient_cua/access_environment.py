"""Microsoft Access desktop adapter and Northwind reference workflow.

The generic :class:`AccessDesktopEnvironment` translates a real Access UIA
tree and window screenshot into the project's existing ``Environment``
contract.  The Northwind classes below it are a thin application adapter:
they prepare one bound form, expose independently queried database state, and
provide a deterministic semantic plan.  The controller, perception pipeline,
action monitor, anchor cache, and execution coordinator remain unchanged.
"""

from __future__ import annotations

import gc
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .hierarchy import HierarchyNodeKind
from .models import Action, ActionType, DOMNode, Observation, Rect, Task
from .planning import Condition, ConditionKind, EntityQuery, Goal, Plan, PlanStep
from .scene_graph import SemanticSceneGraph


AccessSetup = Callable[[Any], None]
AccessStateProvider = Callable[[Path], tuple[DOMNode, ...]]
AccessCompletionCheck = Callable[[Path], bool]


_UIA_ROLE_MAP = {
    "button": "button",
    "checkbox": "checkbox",
    "combobox": "combobox",
    "custom": "group",
    "dataitem": "row",
    "datagrid": "table",
    "document": "textbox",
    "edit": "textbox",
    "group": "group",
    "header": "group",
    "headeritem": "columnheader",
    "hyperlink": "link",
    "list": "list",
    "listitem": "option",
    "menu": "menu",
    "menuitem": "menuitem",
    "pane": "group",
    "radiobutton": "radio",
    "scrollbar": "scrollbar",
    "splitbutton": "button",
    "statusbar": "status",
    "tab": "tablist",
    "tabitem": "tab",
    "text": "text",
    "toolbar": "toolbar",
    "tree": "tree",
    "treeitem": "treeitem",
    # Access exposes bound forms as UIA Window controls. Treating every one as
    # a modal dialog would incorrectly mark its child fields as blocked.
    "window": "form",
}


def _uia_role(control_type: str) -> str:
    compact = re.sub(r"[^a-z0-9]+", "", control_type.casefold())
    return _UIA_ROLE_MAP.get(compact, compact or "control")


def _node_slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    return value or "unnamed"


def _access_text(value: str) -> str:
    """Escape one Access SQL text literal value (without adding quotes)."""
    return value.replace("'", "''")


class AccessDatabaseReader:
    """Small read-only ADO boundary used for semantic verification.

    Database reads are deliberately separate from GUI execution.  They prove
    the postcondition, but they never perform the user's requested edit.
    """

    _IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def __init__(self, provider: str = "Microsoft.ACE.OLEDB.12.0") -> None:
        self.provider = provider

    @classmethod
    def _identifier(cls, value: str) -> str:
        if not cls._IDENTIFIER.fullmatch(value):
            raise ValueError(f"unsafe Access identifier: {value!r}")
        return f"[{value}]"

    def fetch_one(
        self,
        database: Path,
        *,
        table: str,
        where_field: str,
        where_value: str,
        fields: tuple[str, ...],
    ) -> Mapping[str, str] | None:
        """Read one logical record while hiding backend-specific query mechanics."""
        if not fields:
            raise ValueError("at least one field must be requested")
        try:
            import win32com.client
        except ImportError as error:  # pragma: no cover - Windows dependency
            raise RuntimeError(
                "Microsoft Access support requires the 'access' optional dependencies"
            ) from error

        query = self._select_query(
            table=table,
            where_field=where_field,
            where_value=where_value,
            fields=fields,
        )
        connection = win32com.client.Dispatch("ADODB.Connection")
        try:
            connection.Open(
                f"Provider={self.provider};Data Source={database};"
                "Persist Security Info=False;Mode=Read;"
            )
            return self.fetch_one_from_connection(connection, query, fields)
        finally:
            try:
                connection.Close()
            except Exception:
                pass

    def _select_query(
        self,
        *,
        table: str,
        where_field: str,
        where_value: str,
        fields: tuple[str, ...],
    ) -> str:
        """Build a safely quoted query for the requested table and identifier."""
        if not fields:
            raise ValueError("at least one field must be requested")
        selected = ", ".join(self._identifier(item) for item in fields)
        return (
            f"SELECT {selected} FROM {self._identifier(table)} "
            f"WHERE {self._identifier(where_field)}='{_access_text(where_value)}'"
        )

    @staticmethod
    def fetch_one_from_connection(
        connection: Any,
        query: str,
        fields: tuple[str, ...],
    ) -> Mapping[str, str] | None:
        """Read one record through an existing database connection."""
        recordset = None
        try:
            recordset = connection.Execute(query)[0]
            if recordset.EOF:
                return None
            return {
                field: "" if recordset.Fields(field).Value is None else str(
                    recordset.Fields(field).Value
                )
                for field in fields
            }
        finally:
            if recordset is not None:
                try:
                    recordset.Close()
                except Exception:
                    pass

    def fetch_one_from_access(
        self,
        access: Any,
        *,
        table: str,
        where_field: str,
        where_value: str,
        fields: tuple[str, ...],
    ) -> Mapping[str, str] | None:
        """Read one record from Access through a temporary connection."""
        query = self._select_query(
            table=table,
            where_field=where_field,
            where_value=where_value,
            fields=fields,
        )
        # ``CurrentDb`` returns a fresh DAO database object. This avoids stale
        # rows occasionally observed through Access's long-lived ADO project
        # connection immediately after a bound form auto-commits an edit.
        database = access.CurrentDb()
        recordset = None
        try:
            recordset = database.OpenRecordset(query)
            if recordset.EOF:
                return None
            return {
                field: "" if recordset.Fields(field).Value is None else str(
                    recordset.Fields(field).Value
                )
                for field in fields
            }
        finally:
            if recordset is not None:
                try:
                    recordset.Close()
                except Exception:
                    pass


class AccessDesktopEnvironment:
    """Observe and control a real local Microsoft Access window.

    ``source_database`` is never opened or modified.  Every reset copies it to
    ``working_database`` first.  Application-specific setup and verifier state
    are injected through callbacks, keeping this adapter reusable for other
    Access databases and tasks.
    """

    def __init__(
        self,
        source_database: str | Path,
        *,
        working_database: str | Path | None = None,
        working_suffix: str | None = None,
        setup_application: AccessSetup | None = None,
        state_provider: AccessStateProvider | None = None,
        completion_check: AccessCompletionCheck | None = None,
        action_settle_ms: int = 400,
        maximize: bool = True,
        visual_only: bool = False,
    ) -> None:
        self.source_database = Path(source_database).expanduser().resolve()
        if self.source_database.suffix.casefold() not in {".accdb", ".mdb"}:
            raise ValueError("source_database must be an .accdb or .mdb file")
        if not self.source_database.is_file():
            raise FileNotFoundError(self.source_database)
        if action_settle_ms < 0:
            raise ValueError("action_settle_ms must be non-negative")

        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        expected_suffix = working_suffix or self.source_database.suffix
        if not expected_suffix.startswith("."):
            expected_suffix = "." + expected_suffix
        if working_database is None:
            self._temporary_directory = tempfile.TemporaryDirectory(
                prefix="resilient-cua-access-"
            )
            working_database = Path(self._temporary_directory.name) / (
                self.source_database.stem + expected_suffix
            )
        self.working_database = Path(working_database).expanduser().resolve()
        if self.working_database == self.source_database:
            raise ValueError("working_database must differ from source_database")
        if self.working_database.suffix.casefold() != expected_suffix.casefold():
            raise ValueError(
                f"working_database must use the {expected_suffix} suffix"
            )

        self.setup_application = setup_application
        self.state_provider = state_provider
        self.completion_check = completion_check
        self.action_settle_ms = action_settle_ms
        self.maximize = maximize
        self.visual_only = visual_only
        self._access: Any | None = None
        self._window: Any | None = None
        self._process_id: int | None = None
        self._task: Task | None = None
        self._step_index = 0

    @property
    def window_origin(self) -> tuple[int, int]:
        if self._window is None:
            raise RuntimeError("AccessDesktopEnvironment has not been reset")
        rectangle = self._window.rectangle()
        return int(rectangle.left), int(rectangle.top)

    def _stop_application(self) -> None:
        """Close the controlled application and clear process handles."""
        access, self._access = self._access, None
        process_id, self._process_id = getattr(self, "_process_id", None), None
        self._window = None
        if access is None:
            return
        # Close every loaded form explicitly with acSaveNo. This is safe for
        # the controlled fixture because record data is committed separately,
        # and it also covers an exception that leaves Form1/Formular1 open in
        # Design view.
        try:
            open_forms = [
                str(access.Forms(index).Name)
                for index in range(int(access.Forms.Count))
            ]
        except Exception:
            open_forms = []
        for form_name in reversed(open_forms):
            try:
                access.DoCmd.Close(2, form_name, 2)
            except Exception:
                pass
        try:
            access.CloseCurrentDatabase()
        except Exception:
            pass
        try:
            # acQuitSaveNone prevents a half-created design object (for
            # example Access's locale-dependent ``Form1``/``Formular1``)
            # from opening a modal Save As dialog during reset or cleanup.
            # Runtime records are committed explicitly by execute().
            access.Quit(2)
        except Exception:
            pass
        finally:
            # Office COM servers can remain as hidden -Embedding processes
            # while cyclic automation wrappers are awaiting collection.
            del access
            gc.collect()
        if process_id is not None:
            self._ensure_process_stopped(process_id)

    @staticmethod
    def _ensure_process_stopped(process_id: int, timeout_ms: int = 2000) -> None:
        """Reap only the isolated Access process owned by this environment."""

        try:
            import win32api
            import win32con
            import win32event

            handle = win32api.OpenProcess(
                win32con.SYNCHRONIZE | win32con.PROCESS_TERMINATE,
                False,
                process_id,
            )
        except Exception:
            return
        try:
            if win32event.WaitForSingleObject(handle, timeout_ms) == win32event.WAIT_TIMEOUT:
                win32api.TerminateProcess(handle, 0)
                win32event.WaitForSingleObject(handle, timeout_ms)
        except Exception:
            pass
        finally:
            try:
                win32api.CloseHandle(handle)
            except Exception:
                pass

    @staticmethod
    def _persist_created_form(
        access: Any,
        temporary_name: str,
        final_name: str,
    ) -> None:
        """Save, close, and rename a newly created Access form without UI.

        ``CreateForm`` opens an unsaved design object whose generated name is
        localized (for example ``Form1`` or ``Formular1``). Closing that object
        with ``acSaveYes`` can display Access's modal Save As window. An
        explicit save first makes the following ``acSaveNo`` close
        non-interactive; the closed object can then be renamed deterministically.
        """

        ac_form = 2
        ac_save_no = 2
        access.DoCmd.Save(ac_form, temporary_name)
        access.DoCmd.Close(ac_form, temporary_name, ac_save_no)
        access.DoCmd.Rename(final_name, ac_form, temporary_name)

    def _prepare_working_copy(self) -> None:
        self.working_database.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.source_database, self.working_database)

    def _start_application(self) -> None:
        """Launch the controlled application and attach to its main window."""
        try:
            import win32com.client
            import win32process
            from pywinauto import Desktop
        except ImportError as error:  # pragma: no cover - Windows dependency
            raise RuntimeError(
                "Microsoft Access support requires: pip install -e .[access]"
            ) from error

        access = win32com.client.DispatchEx("Access.Application")
        try:
            access.OpenCurrentDatabase(str(self.working_database))
            access.Visible = True
            hwnd = int(access.hWndAccessApp())
            self._process_id = int(win32process.GetWindowThreadProcessId(hwnd)[1])
            if self.setup_application is not None:
                self.setup_application(access)
            window = Desktop(backend="uia").window(handle=hwnd)
            window.wait("visible", timeout=20)
            if self.maximize:
                window.maximize()
            window.set_focus()
            self._access = access
            self._window = window
        except Exception:
            process_id, self._process_id = self._process_id, None
            try:
                access.Quit(2)
            except Exception:
                pass
            del access
            gc.collect()
            if process_id is not None:
                self._ensure_process_stopped(process_id)
            raise

    def reset(self, task: Task, seed: int = 0) -> Observation:
        """Reset the environment and return its first observable state."""
        del seed  # desktop application state is controlled by the working copy
        self._stop_application()
        self._prepare_working_copy()
        self._task = task
        self._step_index = 0
        self._start_application()
        if self.action_settle_ms:
            time.sleep(self.action_settle_ms / 1000.0)
        return self.observe()

    @staticmethod
    def _control_value(control: Any) -> str | None:
        """Read a control value across the supported UIA property variants."""
        try:
            value = control.iface_value.CurrentValue
            if value is not None:
                return str(value)
        except Exception:
            pass
        try:
            value = control.legacy_properties().get("Value")
            if value is not None:
                return str(value)
        except Exception:
            pass
        return None

    def _uia_nodes(self, origin: tuple[int, int], size: tuple[int, int]) -> tuple[DOMNode, ...]:
        """Normalize the current UI Automation tree into structural observation nodes."""
        if self._window is None:
            raise RuntimeError("AccessDesktopEnvironment has not been reset")
        origin_x, origin_y = origin
        width, height = size
        nodes: list[DOMNode] = []
        used_ids: dict[str, int] = {}
        for index, control in enumerate(self._window.descendants(), start=1):
            try:
                info = control.element_info
                rectangle = info.rectangle
                visible = bool(info.visible)
                enabled = bool(info.enabled)
                control_type = str(info.control_type or "Control")
                name = str(info.name or "")
                automation_id = str(info.automation_id or "")
                class_name = str(info.class_name or "")
            except Exception:
                # Office occasionally invalidates a ribbon element while the
                # UIA descendant list is being traversed. One stale control
                # must not discard the rest of the observation.
                continue
            local = Rect(
                int(rectangle.left) - origin_x,
                int(rectangle.top) - origin_y,
                int(rectangle.width()),
                int(rectangle.height()),
            ).clamp(width, height)
            if local.width <= 0 or local.height <= 0 or not visible:
                continue
            base = automation_id or name or f"{control_type}-{index}"
            slug = f"access-{_node_slug(base)}"
            occurrence = used_ids.get(slug, 0) + 1
            used_ids[slug] = occurrence
            node_id = slug if occurrence == 1 else f"{slug}-{occurrence}"
            attributes = {
                "automation_id": automation_id,
                "class_name": class_name,
                "control_type": control_type,
            }
            value = self._control_value(control)
            if value is not None:
                attributes["value"] = value
            nodes.append(
                DOMNode(
                    node_id=node_id,
                    tag=control_type.casefold(),
                    role=_uia_role(control_type),
                    name=name,
                    bounds=local,
                    visible=True,
                    enabled=enabled,
                    attributes=attributes,
                )
            )
        return tuple(nodes)

    def _screenshot(self) -> tuple[np.ndarray, tuple[int, int]]:
        """Capture the controlled window as the visual observation stream."""
        if self._window is None:
            raise RuntimeError("AccessDesktopEnvironment has not been reset")
        try:
            import mss
        except ImportError as error:  # pragma: no cover - Windows dependency
            raise RuntimeError(
                "Microsoft Access support requires: pip install -e .[access]"
            ) from error

        self._window.set_focus()
        rectangle = self._window.rectangle()
        monitor = {
            "left": int(rectangle.left),
            "top": int(rectangle.top),
            "width": int(rectangle.width()),
            "height": int(rectangle.height()),
        }
        with mss.mss() as capture:
            bgra = np.asarray(capture.grab(monitor))
        rgb = bgra[:, :, :3][:, :, ::-1].copy()
        return rgb, (monitor["left"], monitor["top"])

    def _observation_metadata(self) -> Mapping[str, Any]:
        """Application-specific metadata added to every observation.

        The generic driver reports a stable UI. Controlled benchmark
        subclasses can override this hook to expose perturbation provenance
        without coupling the driver to one drift implementation.
        """

        return {}

    def observe(self) -> Observation:
        """Capture the current environment state for perception and monitoring."""
        screenshot, origin = self._screenshot()
        height, width = screenshot.shape[:2]
        nodes = (
            []
            if self.visual_only
            else list(self._uia_nodes(origin, (width, height)))
        )
        if not self.visual_only and self.state_provider is not None:
            nodes.extend(self.state_provider(self.working_database))
        metadata = {
            "backend": "access-visual-only" if self.visual_only else "access-uia",
            "structural_fast_path": not self.visual_only,
            "perception_mode": "visual-only" if self.visual_only else "hybrid",
            "title": self._window.window_text() if self._window is not None else "Access",
            "window_origin": origin,
            "perturbed": False,
        }
        if not self.visual_only:
            metadata["working_database"] = str(self.working_database)
        metadata.update(self._observation_metadata())
        return Observation(
            screenshot=screenshot,
            dom=tuple(nodes),
            timestamp=time.perf_counter(),
            step_index=self._step_index,
            metadata=metadata,
        )

    def _screen_point(self, point: tuple[int, int]) -> tuple[int, int]:
        origin_x, origin_y = self.window_origin
        return origin_x + point[0], origin_y + point[1]

    def _control_at_point(self, point: tuple[int, int]) -> Any | None:
        """Resolve screen coordinates to the most specific actionable control."""
        if self._window is None:
            return None
        screen_x, screen_y = self._screen_point(point)
        candidates = []
        for control in self._window.descendants():
            try:
                info = control.element_info
                rectangle = info.rectangle
                visible = bool(info.visible)
                enabled = bool(info.enabled)
                control_type = str(info.control_type or "Control")
            except Exception:
                continue
            if (
                visible
                and enabled
                and rectangle.left <= screen_x < rectangle.right
                and rectangle.top <= screen_y < rectangle.bottom
                and _uia_role(control_type)
                in {"button", "checkbox", "combobox", "link", "menuitem", "textbox"}
            ):
                candidates.append(control)
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda item: item.rectangle().width() * item.rectangle().height(),
        )

    @staticmethod
    def _type_into_control(control: Any, text: str) -> bool:
        # ``type_keys`` directs Windows input to this specific Office control;
        # unlike global keyboard injection it remains reliable when the demo
        # was started from a background terminal window.
        """Focus a control and replace its content with the authorized action value."""
        escaped = "".join(
            f"{{{char}}}" if char in "+^%~(){}" else char for char in text
        )
        control.click_input()
        control.type_keys("^a{BACKSPACE}", set_foreground=True)
        control.type_keys(escaped, with_spaces=True, set_foreground=True)
        time.sleep(0.2)
        try:
            accepted = str(control.iface_value.CurrentValue) == text
        except Exception:
            accepted = True
        # Do not add an implicit TAB. TYPE is one atomic command, and moving
        # focus can change the semantic target before ActionMonitor observes
        # it (the final cell in an Access row advances to a fresh record).
        # A later click, explicit navigation action, or application close
        # establishes the normal Access commit boundary.
        return accepted

    def _commit_active_record(self) -> bool:
        """Save the active Access record without changing focus or row."""

        if self._access is None:
            return True
        try:
            # Access AcCommand.acCmdSaveRecord. Unlike TAB, this keeps the
            # current semantic target visible for the following observation.
            self._access.DoCmd.RunCommand(97)
            return True
        except Exception:
            return False

    def execute(self, action: Action) -> bool:
        """Deliver the requested action and return the resulting observation."""
        if self._window is None:
            raise RuntimeError("AccessDesktopEnvironment has not been reset")
        try:
            import pyautogui
        except ImportError as error:  # pragma: no cover - Windows dependency
            raise RuntimeError(
                "Microsoft Access support requires: pip install -e .[access]"
            ) from error

        if action.kind == ActionType.DONE:
            return self.is_complete()
        if action.kind == ActionType.FAIL:
            return False
        self._window.set_focus()
        try:
            # Grounding is complete before this actuator boundary. Access
            # ignores global keyboard injection in some background-launched
            # Office sessions, so UIA is used only to dispatch input to the
            # control under the already selected visual coordinate. No UIA
            # identity, role, value, or hierarchy is returned to the agent in
            # visual-only mode.
            control = self._control_at_point(action.point) if action.point else None
            if action.kind == ActionType.CLICK:
                if action.point is None:
                    return False
                if control is not None:
                    control.click_input()
                else:
                    pyautogui.click(*self._screen_point(action.point))
            elif action.kind == ActionType.TYPE:
                if action.point is None:
                    return False
                if control is not None:
                    if not self._type_into_control(control, action.text or ""):
                        return False
                else:
                    pyautogui.click(*self._screen_point(action.point))
                    pyautogui.hotkey("ctrl", "a")
                    pyautogui.write(action.text or "", interval=0.01)
                if not self._commit_active_record():
                    return False
                # ``click_input`` leaves the physical pointer over the native
                # editor. Access then shows ControlTipText during the monitor
                # screenshot, and a visual-only detector can mistake that
                # compact overlay for another input. Park the pointer after a
                # mutating TYPE action; explicit HOVER remains untouched and
                # can still reveal tooltip information intentionally.
                try:
                    pyautogui.moveTo(*self._screen_point((8, 8)))
                except Exception:
                    # Pointer cleanup is perceptual stabilization, not part of
                    # command delivery. ActionMonitor still decides acceptance.
                    pass
            elif action.kind == ActionType.HOVER:
                if action.point is None:
                    return False
                pyautogui.moveTo(*self._screen_point(action.point))
            elif action.kind == ActionType.SCROLL:
                _delta_x, delta_y = action.scroll_delta or (0, 520)
                pyautogui.scroll(int(-delta_y / 120) or (-1 if delta_y > 0 else 1))
            elif action.kind == ActionType.WAIT:
                time.sleep(0.5)
            else:
                return False
            if self.action_settle_ms:
                time.sleep(self.action_settle_ms / 1000.0)
            self._step_index += 1
            return True
        except Exception:
            return False

    def is_complete(self) -> bool:
        return bool(
            self.completion_check is not None
            and self.completion_check(self.working_database)
        )

    def close(self) -> None:
        """Release resources owned by this component."""
        self._stop_application()
        if self._temporary_directory is not None:
            # Access can return from Quit just before its process releases the
            # database handle. Give that short asynchronous shutdown a bounded
            # grace period instead of failing cleanup with WinError 32.
            for attempt in range(50):
                try:
                    self._temporary_directory.cleanup()
                    self._temporary_directory = None
                    break
                except PermissionError:
                    if attempt == 49:
                        raise
                    time.sleep(0.1)

    def __enter__(self) -> "AccessDesktopEnvironment":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class NorthwindCustomerEnvironment(AccessDesktopEnvironment):
    """Controlled Access/Northwind experiment for updating one customer city."""

    FORM_NAME = "ResilientCustomerEditor"
    STATE_NODE_ID = "northwind.customer_state"

    def __init__(
        self,
        source_database: str | Path,
        *,
        customer_name: str,
        target_city: str,
        working_database: str | Path | None = None,
        database_reader: AccessDatabaseReader | None = None,
        action_settle_ms: int = 400,
    ) -> None:
        if not customer_name.strip() or not target_city.strip():
            raise ValueError("customer_name and target_city must not be empty")
        self.customer_name = customer_name.strip()
        self.target_city = target_city.strip()
        self.database_reader = database_reader or AccessDatabaseReader()
        super().__init__(
            source_database,
            working_database=working_database,
            setup_application=self._prepare_customer_form,
            state_provider=self._database_state_nodes,
            completion_check=self._database_goal_satisfied,
            action_settle_ms=action_settle_ms,
        )

    @staticmethod
    def _set_control_property(control: Any, name: str, value: Any) -> None:
        control.Properties(name).Value = value

    @staticmethod
    def _create_labeled_editor(
        access: Any,
        form_name: str,
        *,
        field: str,
        row: int,
        locked: bool = False,
    ) -> None:
        """Create a temporary labeled editor used by the controlled Access fixture."""
        ac_detail = 0
        ac_label = 100
        ac_text_box = 109
        top = 500 + row * 650
        label = access.CreateControl(
            form_name, ac_label, ac_detail, "", "", 500, top, 1800, 360
        )
        NorthwindCustomerEnvironment._set_control_property(
            label, "Caption", field
        )
        editor = access.CreateControl(
            form_name,
            ac_text_box,
            ac_detail,
            "",
            field,
            2500,
            top,
            4200,
            360,
        )
        for name, value in (
            ("Name", f"txt{field}"),
            ("ControlTipText", field),
            ("StatusBarText", field),
            ("Locked", locked),
        ):
            NorthwindCustomerEnvironment._set_control_property(
                editor, name, value
            )

    def _prepare_customer_form(self, access: Any) -> None:
        """Prepare customer form for deterministic execution."""
        ac_form = 2
        try:
            access.DoCmd.DeleteObject(ac_form, self.FORM_NAME)
        except Exception:
            pass
        form = access.CreateForm()
        temporary_name = form.Name
        form.RecordSource = "Customers"
        form.Caption = "Resilient Northwind Customer Editor"
        form.DefaultView = 0
        form.Width = 8500
        form.AllowAdditions = False
        form.AllowDeletions = False
        form.AllowEdits = True
        form.DataEntry = False
        form.RecordsetType = 0
        form.Filter = f"[CustomerName]='{_access_text(self.customer_name)}'"
        form.FilterOn = True
        self._create_labeled_editor(
            access, temporary_name, field="CustomerName", row=0, locked=True
        )
        self._create_labeled_editor(
            access, temporary_name, field="City", row=1
        )
        self._create_labeled_editor(
            access, temporary_name, field="Phone", row=2
        )
        self._create_labeled_editor(
            access, temporary_name, field="Email", row=3
        )
        self._persist_created_form(access, temporary_name, self.FORM_NAME)
        access.DoCmd.OpenForm(
            self.FORM_NAME,
        )
        access.Forms(self.FORM_NAME).Controls("txtCity").SetFocus()

    def customer_state(self, database: Path | None = None) -> Mapping[str, str] | None:
        """Read the current customer record used by the private evaluator."""
        fields = ("CustomerName", "City", "Phone", "Email")
        if self._access is not None and (
            database is None or Path(database).resolve() == self.working_database
        ):
            return self.database_reader.fetch_one_from_access(
                self._access,
                table="Customers",
                where_field="CustomerName",
                where_value=self.customer_name,
                fields=fields,
            )
        return self.database_reader.fetch_one(
            database or self.working_database,
            table="Customers",
            where_field="CustomerName",
            where_value=self.customer_name,
            fields=fields,
        )

    def _database_state_nodes(self, database: Path) -> tuple[DOMNode, ...]:
        """Expose durable database state only to private completion checks."""
        state = self.customer_state(database)
        attributes = {
            "record_exists": str(state is not None).lower(),
            "customer_name": self.customer_name,
        }
        if state is not None:
            attributes.update(
                {
                    "customer_name": state["CustomerName"],
                    "city": state["City"],
                    "phone": state["Phone"],
                    "email": state["Email"],
                }
            )
        return (
            DOMNode(
                node_id=self.STATE_NODE_ID,
                tag="database-state",
                role="status",
                name="Customer database state",
                bounds=Rect(1, 1, 2, 2),
                attributes=attributes,
            ),
        )

    def _database_goal_satisfied(self, database: Path) -> bool:
        state = self.customer_state(database)
        return state is not None and state["City"] == self.target_city


class NorthwindCustomerPlanner:
    """Deterministic whole-plan policy for the controlled Northwind task."""

    GOAL_NAME = "northwind_customer_city_updated"

    @classmethod
    def goal(cls, customer_name: str, city: str) -> Goal:
        """Build the typed goal that represents the requested durable state."""
        return Goal(
            cls.GOAL_NAME,
            {"customer_name": customer_name, "city": city},
            instruction=f"Update {customer_name}'s city to {city} in Northwind.",
        )

    @staticmethod
    def _required_parameters(goal: Goal) -> tuple[str, str]:
        """Validate and return the goal parameters required by this planner."""
        if goal.name != NorthwindCustomerPlanner.GOAL_NAME:
            raise ValueError(f"unsupported Northwind goal: {goal.name!r}")
        customer = goal.parameters.get("customer_name", "").strip()
        city = goal.parameters.get("city", "").strip()
        if not customer or not city:
            raise ValueError("Northwind goal requires customer_name and city")
        return customer, city

    def create_plan(self, goal: Goal, graph: SemanticSceneGraph) -> Plan:
        """Create a typed plan for the current goal and world model."""
        customer, city = self._required_parameters(goal)
        state_query = EntityQuery(
            "northwind.customer.state",
            entity_id=NorthwindCustomerEnvironment.STATE_NODE_ID,
            kind=HierarchyNodeKind.STATUS,
            description="Customer database state",
        )
        city_saved = Condition(
            ConditionKind.PROPERTY_EQUALS,
            state_query,
            property_name="city",
            expected_value=city,
            description=f"The database stores {city!r} as the customer city",
        )
        customer_selected = Condition(
            ConditionKind.PROPERTY_EQUALS,
            state_query,
            property_name="customer_name",
            expected_value=customer,
            description="The verifier is observing the requested customer",
        )
        goal_conditions = (customer_selected, city_saved)
        if all(condition.evaluate(graph) for condition in goal_conditions):
            return Plan(goal, (), "deterministic-northwind-planner", goal_conditions)

        city_query = EntityQuery(
            "northwind.customer.city",
            role="textbox",
            observed_name="txtCity",
            description="Customer city",
        )
        step = PlanStep(
            step_id="update-customer-city",
            action=ActionType.TYPE,
            target=city_query,
            value=city,
            preconditions=(
                Condition(ConditionKind.EXISTS, city_query, description="City field exists"),
                Condition(ConditionKind.ENABLED, city_query, description="City field is editable"),
                Condition(ConditionKind.UNBLOCKED, city_query, description="City field is unblocked"),
                customer_selected,
            ),
            postconditions=(
                Condition(
                    ConditionKind.PROPERTY_EQUALS,
                    city_query,
                    property_name="value",
                    expected_value=city,
                    description="The visible City field contains the requested value",
                ),
                customer_selected,
                city_saved,
            ),
            rationale=(
                "Edit the bound City field through the visible Access form and "
                "verify Access's auto-committed database value."
            ),
        )
        return Plan(
            goal,
            (step,),
            "deterministic-northwind-planner",
            goal_conditions,
        )
