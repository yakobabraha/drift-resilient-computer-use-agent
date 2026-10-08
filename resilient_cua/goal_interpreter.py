"""Natural-language entry point for the controlled invoice domain.

The interpreter converts an untrusted user utterance into the architecture's
strict ``Goal`` contract. It deliberately does not create UI actions: the
deterministic planner remains responsible for deciding what to do, and the
Reflex/Supervisor layers remain responsible for grounding those decisions.
"""

from __future__ import annotations

import os
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from pydantic import BaseModel, Field, field_validator

from .planning import Goal


class GoalInterpretationError(ValueError):
    """Raised when an instruction cannot be converted into a safe Goal."""


class GoalInterpreter(Protocol):
    """Define the conversion from natural-language requests to typed goals."""
    def interpret(self, instruction: str) -> Goal: ...


class InvoiceGoalSpec(BaseModel):
    """Validated output contract shared by local and model interpreters."""

    vendor: str = Field(min_length=1)
    invoice_number: str = Field(min_length=1)
    amount: str = Field(min_length=1)
    due_date: str = Field(min_length=1)

    @field_validator("vendor", "invoice_number")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip().strip(".,;")
        if not cleaned:
            raise ValueError("value must not be empty")
        return cleaned

    @field_validator("amount")
    @classmethod
    def _normalise_amount(cls, value: str) -> str:
        """Normalize external values into the canonical internal representation."""
        cleaned = re.sub(r"(?i)\b(?:eur|euro|euros)\b", "", value)
        cleaned = cleaned.replace("€", "").replace(" ", "").replace(",", ".")
        try:
            amount = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError("amount must be a decimal number") from exc
        if amount <= 0:
            raise ValueError("amount must be greater than zero")
        return format(amount, "f")

    @field_validator("due_date")
    @classmethod
    def _validate_due_date(cls, value: str) -> str:
        """Validate due date before accepting model-produced state."""
        cleaned = value.strip().strip(".,;")
        try:
            return date.fromisoformat(cleaned).isoformat()
        except ValueError as exc:
            raise ValueError("due_date must use YYYY-MM-DD") from exc

    def to_goal(self) -> Goal:
        return Goal("invoice_saved", self.model_dump())


class RuleBasedInvoiceGoalInterpreter:
    """API-free parser for the documented invoice instruction format.

    This parser is intentionally narrow and deterministic. It is useful for
    offline demonstrations and tests; the model-backed interpreter handles
    more varied natural language while returning the exact same Goal type.
    """

    _PATTERNS = {
        "vendor": (
            r"(?:invoice\s+for|vendor|supplier)(?:\s+is|\s*:)?\s+"
            r"(.+?)(?=\s*,\s*(?:invoice\s+)?(?:number|reference)\b|"
            r"\s+with\s+(?:invoice\s+)?(?:number|reference)\b)",
        ),
        "invoice_number": (
            r"(?:invoice\s+)?(?:number|reference)(?:\s+is|\s*:)?\s+"
            r"([A-Za-z0-9][A-Za-z0-9._/-]*)",
        ),
        "amount": (
            r"amount(?:\s+is|\s*:)?\s+"
            r"((?:€\s*)?(?:EUR\s*)?[0-9]+(?:[.,][0-9]{1,2})?"
            r"(?:\s*euros?)?)",
        ),
        "due_date": (
            r"(?:due(?:\s+date)?|pay\s+by)(?:\s+is|\s+on|\s*:)?\s+"
            r"(\d{4}-\d{2}-\d{2})",
        ),
    }

    def interpret(self, instruction: str) -> Goal:
        """Convert the supplied instruction into a validated typed goal."""
        if not instruction.strip():
            raise GoalInterpretationError("instruction must not be empty")
        values: dict[str, str] = {}
        missing: list[str] = []
        for field_name, patterns in self._PATTERNS.items():
            match = next(
                (
                    found
                    for pattern in patterns
                    if (found := re.search(pattern, instruction, re.IGNORECASE))
                ),
                None,
            )
            if match is None:
                missing.append(field_name)
            else:
                values[field_name] = match.group(1).strip()
        if missing:
            raise GoalInterpretationError(
                "could not extract required invoice fields: " + ", ".join(missing)
            )
        try:
            return InvoiceGoalSpec.model_validate(values).to_goal()
        except ValueError as exc:
            raise GoalInterpretationError(str(exc)) from exc


_SYSTEM_PROMPT = """You convert a user's invoice-entry request into validated data.
Extract only facts explicitly provided by the user. Never invent a missing value.
Return the due date in ISO YYYY-MM-DD format and the amount as a decimal number.
Do not produce UI actions or a plan; the deterministic InvoicePlanner does that.
"""


class OpenAIInvoiceGoalInterpreter:
    """One-shot semantic adapter from natural language to a strict Goal."""

    def __init__(
        self,
        *,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.getenv("RESILIENT_CUA_GOAL_MODEL", "gpt-5.6")
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @staticmethod
    def _usage_value(usage: Any, name: str) -> int:
        value = getattr(usage, name, 0) if usage is not None else 0
        return int(value or 0)

    def interpret(self, instruction: str) -> Goal:
        """Convert the supplied instruction into a validated typed goal."""
        if not instruction.strip():
            raise GoalInterpretationError("instruction must not be empty")
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": instruction},
            ],
            text_format=InvoiceGoalSpec,
        )
        self.calls += 1
        usage = getattr(response, "usage", None)
        self.input_tokens += self._usage_value(usage, "input_tokens")
        self.output_tokens += self._usage_value(usage, "output_tokens")
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise GoalInterpretationError(
                "the model did not return a complete invoice goal"
            )
        if not isinstance(parsed, InvoiceGoalSpec):
            parsed = InvoiceGoalSpec.model_validate(parsed)
        return parsed.to_goal()
