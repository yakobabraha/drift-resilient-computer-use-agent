"""Deterministic domain planner for the controlled invoice workflow."""

from __future__ import annotations

from dataclasses import dataclass

from .hierarchy import HierarchyNodeKind
from .models import ActionType
from .planning import (
    Condition,
    ConditionKind,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
)
from .scene_graph import SemanticSceneGraph


class InvoicePlanningError(ValueError):
    """Represent InvoicePlanningError state within the resilient CUA pipeline."""
    pass


@dataclass(frozen=True)
class _InvoiceField:
    """Represent InvoiceField state within the resilient CUA pipeline."""
    parameter: str
    semantic_name: str
    control_name: str
    step_id: str


class InvoicePlanner:
    """Create an auditable plan from an invoice goal and current graph state.

    The planner decides *what* remains to be done. It does not choose screen
    coordinates; grounding remains a responsibility of the reflex/supervisor
    layers. Already-satisfied fields are omitted from the returned plan.
    """

    GOAL_NAME = "invoice_saved"
    FORM_ID = "invoice-form"
    PLANNER_NAME = "deterministic-invoice-planner"
    FIELDS = (
        _InvoiceField("vendor", "Vendor", "vendor", "enter-vendor"),
        _InvoiceField(
            "invoice_number",
            "Invoice number",
            "invoice_number",
            "enter-invoice-number",
        ),
        _InvoiceField("amount", "Amount", "amount", "enter-amount"),
        _InvoiceField("due_date", "Due date", "due_date", "enter-due-date"),
    )

    @classmethod
    def _form_query(cls) -> EntityQuery:
        """Build the query that identifies the invoice form container."""
        return EntityQuery(
            "Invoice form",
            entity_id=cls.FORM_ID,
            kind=HierarchyNodeKind.FORM,
        )

    @classmethod
    def _field_query(cls, field: _InvoiceField) -> EntityQuery:
        """Build a contextual query for one labeled invoice input field."""
        return EntityQuery(
            field.semantic_name,
            kind=HierarchyNodeKind.CONTROL,
            role="textbox",
            within=cls.FORM_ID,
            properties={"name": field.control_name},
        )

    @classmethod
    def _submit_query(cls) -> EntityQuery:
        """Build a safe semantic query for the non-destructive submit control."""
        return EntityQuery(
            "Submit invoice",
            kind=HierarchyNodeKind.CONTROL,
            role="button",
            within=cls.FORM_ID,
            properties={"type": "submit"},
        )

    @staticmethod
    def _status_query() -> EntityQuery:
        """Build the query used to verify the submitted status message."""
        return EntityQuery(
            "Invoice status",
            kind=HierarchyNodeKind.STATUS,
            role="status",
        )

    @staticmethod
    def _exists(query: EntityQuery, description: str) -> Condition:
        return Condition(ConditionKind.EXISTS, query, description=description)

    @staticmethod
    def _enabled(query: EntityQuery, description: str) -> Condition:
        return Condition(ConditionKind.ENABLED, query, description=description)

    @staticmethod
    def _unblocked(query: EntityQuery, description: str) -> Condition:
        return Condition(ConditionKind.UNBLOCKED, query, description=description)

    @staticmethod
    def _value_equals(
        query: EntityQuery, expected: str, description: str
    ) -> Condition:
        """Build a postcondition requiring a field to hold the authorized value."""
        return Condition(
            ConditionKind.PROPERTY_EQUALS,
            query,
            property_name="value",
            expected_value=expected,
            description=description,
        )

    @classmethod
    def _goal_satisfied(cls, graph: SemanticSceneGraph) -> bool:
        """Build the task-level condition proving durable completion."""
        status = cls._status_query()
        complete_flag = Condition(
            ConditionKind.PROPERTY_EQUALS,
            status,
            property_name="data-task-complete",
            expected_value="true",
        )
        saved_text = Condition(
            ConditionKind.NAME_CONTAINS,
            status,
            expected_value="Invoice saved",
        )
        return complete_flag.evaluate(graph) or saved_text.evaluate(graph)

    @classmethod
    def _validate_goal(cls, goal: Goal) -> None:
        """Validate goal before accepting model-produced state."""
        if goal.name != cls.GOAL_NAME:
            raise InvoicePlanningError(
                f"InvoicePlanner cannot handle goal {goal.name!r}"
            )
        missing = [
            field.parameter for field in cls.FIELDS if field.parameter not in goal.parameters
        ]
        if missing:
            raise InvoicePlanningError(
                "invoice goal is missing parameters: " + ", ".join(missing)
            )

    def create_plan(self, goal: Goal, graph: SemanticSceneGraph) -> Plan:
        """Create a typed plan for the current goal and world model."""
        self._validate_goal(goal)
        if self._goal_satisfied(graph):
            return Plan(goal, (), self.PLANNER_NAME)

        form_query = self._form_query()
        form_exists = self._exists(form_query, "Invoice form exists")
        steps: list[PlanStep] = []
        field_value_conditions: list[Condition] = []

        for field in self.FIELDS:
            query = self._field_query(field)
            expected = goal.parameters[field.parameter]
            value_condition = self._value_equals(
                query,
                expected,
                f"{field.semantic_name} contains the requested value",
            )
            field_value_conditions.append(value_condition)
            if value_condition.evaluate(graph):
                continue
            steps.append(
                PlanStep(
                    step_id=field.step_id,
                    action=ActionType.TYPE,
                    target=query,
                    value=expected,
                    preconditions=(
                        form_exists,
                        self._exists(query, f"{field.semantic_name} field exists"),
                        self._enabled(query, f"{field.semantic_name} field is enabled"),
                        self._unblocked(
                            query, f"{field.semantic_name} field is not blocked"
                        ),
                    ),
                    postconditions=(value_condition,),
                )
            )

        submit = self._submit_query()
        status = self._status_query()
        steps.append(
            PlanStep(
                step_id="submit-invoice",
                action=ActionType.CLICK,
                target=submit,
                preconditions=(
                    form_exists,
                    self._exists(submit, "Submit control exists"),
                    self._enabled(submit, "Submit control is enabled"),
                    self._unblocked(submit, "Submit control is not blocked"),
                    *field_value_conditions,
                ),
                postconditions=(
                    Condition(
                        ConditionKind.PROPERTY_EQUALS,
                        status,
                        property_name="data-task-complete",
                        expected_value="true",
                        description="Application reports task completion",
                    ),
                    Condition(
                        ConditionKind.NAME_CONTAINS,
                        status,
                        expected_value="Invoice saved",
                        description="Status confirms that the invoice was saved",
                    ),
                ),
            )
        )
        return Plan(goal, tuple(steps), self.PLANNER_NAME)
