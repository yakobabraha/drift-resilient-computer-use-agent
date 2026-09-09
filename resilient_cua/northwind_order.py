"""Controlled order-entry workflow for the classic Northwind ``.mdb``."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import time
from typing import Any, Mapping

from .access_environment import AccessDesktopEnvironment
from .hierarchy import HierarchyNodeKind
from .models import ActionType, DOMNode, Rect
from .planning import (
    Condition,
    ConditionKind,
    ContextQuery,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
)
from .scene_graph import SemanticSceneGraph


@dataclass(frozen=True)
class NorthwindOrderRequest:
    """Semantic order values authorized by the user or benchmark fixture."""

    customer_id: str
    employee_id: str
    shipper_id: str
    product_id: str
    quantity: str
    unit_price: str
    customer_name: str = ""
    employee_name: str = ""
    shipper_name: str = ""
    product_name: str = ""

    def __post_init__(self) -> None:
        required = {
            "customer_id": self.customer_id,
            "employee_id": self.employee_id,
            "shipper_id": self.shipper_id,
            "product_id": self.product_id,
            "quantity": self.quantity,
            "unit_price": self.unit_price,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise ValueError("missing Northwind order values: " + ", ".join(missing))
        if int(self.quantity) <= 0:
            raise ValueError("quantity must be positive")
        if float(self.unit_price) < 0:
            raise ValueError("unit_price must not be negative")

    @property
    def parameters(self) -> Mapping[str, str]:
        return {
            "customer_id": self.customer_id,
            "employee_id": self.employee_id,
            "shipper_id": self.shipper_id,
            "product_id": self.product_id,
            "quantity": self.quantity,
            "unit_price": self.unit_price,
        }


@dataclass(frozen=True)
class NorthwindOrderEvaluation:
    """Private benchmark verdict; never added to an agent observation."""

    success: bool
    actual: Mapping[str, str]
    mismatches: Mapping[str, tuple[str, str]]


class NorthwindOrderEvaluator:
    """Compare durable database state with benchmark-owned expectations."""

    FIELDS = (
        "CustomerID",
        "EmployeeID",
        "ShipVia",
        "ProductID",
        "UnitPrice",
        "Quantity",
    )
    NUMERIC_FIELDS = {"UnitPrice", "Quantity"}

    @staticmethod
    def _equal(field: str, expected: str, actual: str) -> bool:
        if field not in NorthwindOrderEvaluator.NUMERIC_FIELDS:
            return actual == expected
        try:
            return Decimal(actual.replace(",", ".")) == Decimal(
                expected.replace(",", ".")
            )
        except InvalidOperation:
            return False

    def evaluate(
        self,
        actual: Mapping[str, str],
        expected: Mapping[str, str],
    ) -> NorthwindOrderEvaluation:
        mismatches = {
            field: (str(expected.get(field, "")), str(actual.get(field, "")))
            for field in self.FIELDS
            if not self._equal(
                field,
                str(expected.get(field, "")),
                str(actual.get(field, "")),
            )
        }
        return NorthwindOrderEvaluation(
            success=bool(actual) and not mismatches,
            actual=dict(actual),
            mismatches=mismatches,
        )


class NorthwindOrderEnvironment(AccessDesktopEnvironment):
    """Controlled Northwind UI fixture built on the generic Access driver.

    The request and database-state exposure are optional so a general planner
    can receive only pixels/UIA observations and the user's instruction.  The
    deterministic baseline opts into agent-visible database state explicitly.
    """

    MAIN_FORM = "ResilientOrderEntry"
    DETAIL_FORM = "ResilientOrderLines"
    STATE_NODE_ID = "northwind.order_state"

    def __init__(
        self,
        source_database: str | Path,
        *,
        request: NorthwindOrderRequest | None = None,
        working_database: str | Path | None = None,
        action_settle_ms: int = 400,
        mask_control_identity: bool = False,
        expose_database_state: bool = False,
    ) -> None:
        self.request = request
        self.baseline_max_order_id = 0
        self.mask_control_identity = mask_control_identity
        super().__init__(
            source_database,
            working_database=working_database,
            working_suffix=".accdb",
            setup_application=self._prepare_order_forms,
            state_provider=(
                self._database_state_nodes if expose_database_state else None
            ),
            completion_check=(
                self._database_goal_satisfied if request is not None else None
            ),
            action_settle_ms=action_settle_ms,
        )

    def _uia_nodes(
        self,
        origin: tuple[int, int],
        size: tuple[int, int],
    ) -> tuple[DOMNode, ...]:
        nodes = super()._uia_nodes(origin, size)
        if not self.mask_control_identity:
            return nodes
        masked: list[DOMNode] = []
        input_number = 0
        for node in nodes:
            if node.role not in {"textbox", "combobox", "spinbutton"}:
                masked.append(node)
                continue
            input_number += 1
            attributes = dict(node.attributes)
            attributes["automation_id"] = ""
            attributes["identity-masked"] = "true"
            masked.append(
                DOMNode(
                    node_id=f"access-opaque-input-{input_number}",
                    tag=node.tag,
                    role=node.role,
                    name=f"Input {input_number}",
                    bounds=node.bounds,
                    visible=node.visible,
                    enabled=node.enabled,
                    attributes=attributes,
                    parent_id=None,
                )
            )
        return tuple(masked)

    @staticmethod
    def _scalar(database: Path, query: str) -> int:
        try:
            import win32com.client
        except ImportError as error:  # pragma: no cover - Windows dependency
            raise RuntimeError("Northwind Access support requires pywin32") from error
        engine = win32com.client.Dispatch("DAO.DBEngine.120")
        db = engine.OpenDatabase(str(database), False, True)
        recordset = None
        try:
            recordset = db.OpenRecordset(query)
            return 0 if recordset.EOF else int(recordset.Fields(0).Value or 0)
        finally:
            if recordset is not None:
                recordset.Close()
            db.Close()

    def _prepare_working_copy(self) -> None:
        if self.source_database.suffix.casefold() == ".mdb":
            try:
                import win32com.client
            except ImportError as error:  # pragma: no cover - Windows dependency
                raise RuntimeError("Northwind Access support requires pywin32") from error
            self.working_database.parent.mkdir(parents=True, exist_ok=True)
            if self.working_database.exists():
                self.working_database.unlink()
            access = win32com.client.DispatchEx("Access.Application")
            try:
                access.ConvertAccessProject(
                    str(self.source_database),
                    str(self.working_database),
                    12,
                )
            finally:
                access.Quit()
        else:
            super()._prepare_working_copy()
        self.baseline_max_order_id = self._scalar(
            self.working_database,
            "SELECT Max([OrderID]) AS LastOrder FROM [Orders]",
        )

    @staticmethod
    def _delete_form(access: Any, name: str) -> None:
        try:
            access.DoCmd.DeleteObject(2, name)
        except Exception:
            pass

    @staticmethod
    def _create_form(access: Any, *, attempts: int = 4) -> Any:
        """Retry Access's transient RPC server fault during form creation."""

        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return access.CreateForm()
            except Exception as error:  # COM errors do not share a portable type
                last_error = error
                if attempt + 1 < attempts:
                    time.sleep(0.25 * (attempt + 1))
        assert last_error is not None
        raise last_error

    @staticmethod
    def _set_control_property(control: Any, name: str, value: Any) -> None:
        control.Properties(name).Value = value

    @staticmethod
    def _editor(
        access: Any,
        form_name: str,
        *,
        field: str,
        control_name: str,
        label_text: str,
        left: int,
        top: int,
        width: int = 3000,
    ) -> None:
        label = access.CreateControl(
            form_name, 100, 0, "", "", left, top, 1800, 330
        )
        NorthwindOrderEnvironment._set_control_property(
            label, "Caption", label_text
        )
        editor = access.CreateControl(
            form_name, 109, 0, "", field, left + 1900, top, width, 330
        )
        for name, value in (
            ("Name", control_name),
            ("ControlTipText", label_text),
            ("StatusBarText", label_text),
        ):
            NorthwindOrderEnvironment._set_control_property(editor, name, value)

    def _prepare_order_forms(self, access: Any) -> None:
        ac_form = 2
        ac_save_yes = 1
        self._delete_form(access, self.MAIN_FORM)
        self._delete_form(access, self.DETAIL_FORM)

        detail = self._create_form(access)
        detail_name = detail.Name
        detail.RecordSource = "Order Details"
        detail.Caption = "Order line"
        detail.DefaultView = 1
        detail.DataEntry = True
        detail.AllowAdditions = True
        detail.AllowEdits = True
        detail.AllowDeletions = False
        detail.Width = 11500
        self._editor(
            access,
            detail_name,
            field="ProductID",
            control_name="txtProductID",
            label_text="Product ID",
            left=300,
            top=300,
            width=1200,
        )
        self._editor(
            access,
            detail_name,
            field="UnitPrice",
            control_name="txtUnitPrice",
            label_text="Unit price",
            left=3900,
            top=300,
            width=1200,
        )
        self._editor(
            access,
            detail_name,
            field="Quantity",
            control_name="txtQuantity",
            label_text="Quantity",
            left=7400,
            top=300,
            width=1200,
        )
        access.DoCmd.Close(ac_form, detail_name, ac_save_yes)
        access.DoCmd.Rename(self.DETAIL_FORM, ac_form, detail_name)

        main = self._create_form(access)
        main_name = main.Name
        main.RecordSource = "Orders"
        main.Caption = "Resilient Northwind Order Entry"
        main.DefaultView = 0
        main.DataEntry = True
        main.AllowAdditions = True
        main.AllowEdits = True
        main.AllowDeletions = False
        main.Width = 12500
        self._editor(
            access,
            main_name,
            field="CustomerID",
            control_name="txtCustomerID",
            label_text="Customer ID",
            left=500,
            top=500,
        )
        self._editor(
            access,
            main_name,
            field="EmployeeID",
            control_name="txtEmployeeID",
            label_text="Employee ID",
            left=500,
            top=1050,
        )
        self._editor(
            access,
            main_name,
            field="ShipVia",
            control_name="txtShipVia",
            label_text="Shipper ID",
            left=500,
            top=1600,
        )
        subform = access.CreateControl(
            main_name, 112, 0, "", "", 500, 2500, 11200, 2400
        )
        for name, value in (
            ("Name", "subOrderDetails"),
            ("SourceObject", f"Form.{self.DETAIL_FORM}"),
            ("LinkMasterFields", "OrderID"),
            ("LinkChildFields", "OrderID"),
        ):
            self._set_control_property(subform, name, value)
        access.DoCmd.Close(ac_form, main_name, ac_save_yes)
        access.DoCmd.Rename(self.MAIN_FORM, ac_form, main_name)
        access.DoCmd.OpenForm(self.MAIN_FORM)
        access.Forms(self.MAIN_FORM).Controls("txtCustomerID").SetFocus()

    def _order_state(self) -> Mapping[str, str]:
        if self._access is None:
            return {}
        query = (
            "SELECT TOP 1 O.[OrderID], O.[CustomerID], O.[EmployeeID], "
            "O.[ShipVia], D.[ProductID], D.[UnitPrice], D.[Quantity] "
            "FROM [Orders] AS O LEFT JOIN [Order Details] AS D "
            "ON O.[OrderID]=D.[OrderID] "
            f"WHERE O.[OrderID]>{self.baseline_max_order_id} "
            "ORDER BY O.[OrderID] DESC"
        )
        database = self._access.CurrentDb()
        recordset = database.OpenRecordset(query)
        try:
            if recordset.EOF:
                return {}
            names = (
                "OrderID",
                "CustomerID",
                "EmployeeID",
                "ShipVia",
                "ProductID",
                "UnitPrice",
                "Quantity",
            )
            return {
                name: "" if recordset.Fields(name).Value is None else str(
                    recordset.Fields(name).Value
                )
                for name in names
            }
        finally:
            recordset.Close()

    def _database_state_nodes(self, _database: Path) -> tuple[DOMNode, ...]:
        state = self._order_state()
        attributes = {
            "order_exists": str(bool(state)).lower(),
            "baseline_max_order_id": str(self.baseline_max_order_id),
        }
        attributes.update({name.casefold(): value for name, value in state.items()})
        return (
            DOMNode(
                self.STATE_NODE_ID,
                "database-state",
                "status",
                "Northwind order database state",
                Rect(1, 1, 2, 2),
                attributes=attributes,
            ),
        )

    def _database_goal_satisfied(self, _database: Path) -> bool:
        if self.request is None:
            return False
        state = self._order_state()
        expected = self.request.parameters
        return bool(state) and all(
            state.get(field) == expected[value]
            for field, value in (
                ("CustomerID", "customer_id"),
                ("EmployeeID", "employee_id"),
                ("ShipVia", "shipper_id"),
                ("ProductID", "product_id"),
                ("Quantity", "quantity"),
                ("UnitPrice", "unit_price"),
            )
        )

    def order_state(self) -> Mapping[str, str]:
        return self._order_state()


class NorthwindOrderPlanner:
    """Whole-plan deterministic baseline for one Northwind order line."""

    GOAL_NAME = "northwind_order_created"

    @classmethod
    def goal(cls, request: NorthwindOrderRequest) -> Goal:
        customer = request.customer_name or request.customer_id
        employee = request.employee_name or request.employee_id
        shipper = request.shipper_name or request.shipper_id
        product = request.product_name or request.product_id
        return Goal(
            cls.GOAL_NAME,
            request.parameters,
            instruction=(
                f"Create a Northwind order for {customer}, handled by {employee}, "
                f"shipped with {shipper}, containing {request.quantity} units of "
                f"{product} at {request.unit_price} per unit."
            ),
        )

    @staticmethod
    def _field_step(
        step_id: str,
        semantic_id: str,
        value: str,
        description: str,
        *,
        contexts: tuple[ContextQuery, ...] = (),
        postconditions: tuple[Condition, ...] | None = None,
    ) -> PlanStep:
        query = EntityQuery(
            semantic_id,
            role="textbox",
            description=description,
            contexts=contexts,
        )
        return PlanStep(
            step_id,
            ActionType.TYPE,
            query,
            value=value,
            preconditions=(
                Condition(ConditionKind.EXISTS, query),
                Condition(ConditionKind.ENABLED, query),
                Condition(ConditionKind.UNBLOCKED, query),
            ),
            postconditions=postconditions
            if postconditions is not None
            else (
                Condition(
                    ConditionKind.PROPERTY_EQUALS,
                    query,
                    property_name="value",
                    expected_value=value,
                ),
            ),
            rationale=f"Enter the authorized {description.casefold()} value.",
        )

    def create_plan(self, goal: Goal, graph: SemanticSceneGraph) -> Plan:
        if goal.name != self.GOAL_NAME:
            raise ValueError(f"unsupported Northwind order goal: {goal.name!r}")
        value_names = (
            "customer_id",
            "employee_id",
            "shipper_id",
            "product_id",
            "unit_price",
            "quantity",
        )
        values = {name: goal.parameters.get(name, "").strip() for name in value_names}
        if not all(values.values()):
            raise ValueError("Northwind order goal is incomplete")
        state_query = EntityQuery(
            "northwind.order.state",
            entity_id=NorthwindOrderEnvironment.STATE_NODE_ID,
            kind=HierarchyNodeKind.STATUS,
            description="Northwind order database state",
        )
        goal_conditions = tuple(
            Condition(
                ConditionKind.PROPERTY_EQUALS,
                state_query,
                property_name=property_name,
                expected_value=values[value_name],
            )
            for property_name, value_name in (
                ("customerid", "customer_id"),
                ("employeeid", "employee_id"),
                ("shipvia", "shipper_id"),
                ("productid", "product_id"),
                ("unitprice", "unit_price"),
                ("quantity", "quantity"),
            )
        )
        if all(condition.evaluate(graph) for condition in goal_conditions):
            return Plan(
                goal,
                (),
                "deterministic-northwind-order-planner",
                goal_conditions,
            )
        order_context = (
            ContextQuery(
                "northwind.order-entry",
                kind=HierarchyNodeKind.FORM,
                description="Order entry",
            ),
        )
        order_line_context = (
            ContextQuery(
                "northwind.order-lines",
                description="Order line",
            ),
            ContextQuery(
                "northwind.current-order-line",
                kind=HierarchyNodeKind.ROW,
                ordinal=0,
            ),
        )
        specifications = (
            (
                "enter-customer",
                "northwind.order.customer",
                values["customer_id"],
                "Customer ID",
                order_context,
            ),
            (
                "enter-employee",
                "northwind.order.employee",
                values["employee_id"],
                "Employee ID",
                order_context,
            ),
            (
                "enter-shipper",
                "northwind.order.shipper",
                values["shipper_id"],
                "Shipper ID",
                order_context,
            ),
            (
                "enter-product",
                "northwind.order.product",
                values["product_id"],
                "Product ID",
                order_line_context,
            ),
            (
                "enter-unit-price",
                "northwind.order.unit_price",
                values["unit_price"],
                "Unit price",
                order_line_context,
            ),
            (
                "enter-quantity",
                "northwind.order.quantity",
                values["quantity"],
                "Quantity",
                order_line_context,
            ),
        )
        candidate_steps = tuple(
            self._field_step(
                *specification[:4],
                contexts=specification[4],
                # Access renders Currency according to the Windows locale (for
                # example ``18,00 €``), so compare the visible value numerically.
                postconditions=(
                    Condition(
                        ConditionKind.NUMERIC_EQUALS,
                        EntityQuery(
                            specification[1],
                            role="textbox",
                            description=specification[3],
                            contexts=specification[4],
                        ),
                        property_name="value",
                        expected_value=specification[2],
                    ),
                )
                if index == 4
                else goal_conditions
                if index == 5
                else None,
            )
            for index, specification in enumerate(specifications)
        )
        # Replanning is recovery, not a restart.  Keep the original whole-plan
        # ordering but remove any prefix/actions whose effects remain observable.
        steps = tuple(
            step for step in candidate_steps if not step.postconditions_satisfied(graph)
        )
        return Plan(
            goal,
            steps,
            "deterministic-northwind-order-planner",
            goal_conditions,
        )
