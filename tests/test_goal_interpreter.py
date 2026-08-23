from __future__ import annotations

from types import SimpleNamespace

import pytest

from resilient_cua.goal_interpreter import (
    GoalInterpretationError,
    InvoiceGoalSpec,
    OpenAIInvoiceGoalInterpreter,
    RuleBasedInvoiceGoalInterpreter,
)
from resilient_cua.invoice_workflow import invoice_task_for_goal


def test_rule_based_instruction_becomes_validated_goal_and_bootstrap_task() -> None:
    instruction = (
        "Create an invoice for New Vendor GmbH, invoice number BILL-17, "
        "amount 19,95 euros, due on 2027-01-02, and submit it."
    )
    goal = RuleBasedInvoiceGoalInterpreter().interpret(instruction)

    assert goal.name == "invoice_saved"
    assert goal.parameters == {
        "vendor": "New Vendor GmbH",
        "invoice_number": "BILL-17",
        "amount": "19.95",
        "due_date": "2027-01-02",
    }
    task = invoice_task_for_goal(goal)
    assert [step.value for step in task.steps[:4]] == [
        "New Vendor GmbH",
        "BILL-17",
        "19.95",
        "2027-01-02",
    ]


def test_rule_based_interpreter_rejects_incomplete_instruction() -> None:
    with pytest.raises(GoalInterpretationError, match="amount, due_date"):
        RuleBasedInvoiceGoalInterpreter().interpret(
            "Create an invoice for ACME GmbH, invoice number INV-1"
        )


def test_goal_schema_rejects_invalid_business_values() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        InvoiceGoalSpec(
            vendor="ACME",
            invoice_number="INV-1",
            amount="0",
            due_date="2027-01-02",
        )
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        InvoiceGoalSpec(
            vendor="ACME",
            invoice_number="INV-1",
            amount="10",
            due_date="02.01.2027",
        )


class _FakeResponses:
    def __init__(self) -> None:
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            output_parsed={
                "vendor": "Semantic Supplier AG",
                "invoice_number": "REF-9",
                "amount": "€ 42,50",
                "due_date": "2027-05-06",
            },
            usage=SimpleNamespace(input_tokens=31, output_tokens=12),
        )


def test_openai_interpreter_only_returns_goal_not_ui_actions() -> None:
    responses = _FakeResponses()
    interpreter = OpenAIInvoiceGoalInterpreter(
        model="test-model",
        client=SimpleNamespace(responses=responses),
    )

    goal = interpreter.interpret("Please record this supplier invoice.")

    assert goal.name == "invoice_saved"
    assert goal.parameters["amount"] == "42.50"
    assert responses.kwargs["text_format"] is InvoiceGoalSpec
    assert interpreter.calls == 1
    assert interpreter.input_tokens == 31
    assert interpreter.output_tokens == 12
