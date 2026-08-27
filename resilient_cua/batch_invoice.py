"""Validated batch orchestration for the controlled invoice workflow."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from pydantic import ValidationError

from .agent import Environment
from .execution import (
    ExecutionCoordinator,
    ExecutionObserver,
    PlanExecutionResult,
)
from .goal_interpreter import InvoiceGoalSpec
from .models import ActionType, Task, TaskStep
from .planning import Goal


REQUIRED_COLUMNS = ("vendor", "invoice_number", "amount", "due_date")


class InvoiceBatchInputError(ValueError):
    """Raised when a batch file cannot safely become invoice goals."""


@dataclass(frozen=True)
class InvoiceBatchItem:
    """One validated invoice and its stable position in the input batch."""

    position: int
    vendor: str
    invoice_number: str
    amount: str
    due_date: str

    @classmethod
    def from_spec(cls, position: int, spec: InvoiceGoalSpec) -> "InvoiceBatchItem":
        return cls(position, spec.vendor, spec.invoice_number, spec.amount, spec.due_date)

    def to_goal(self) -> Goal:
        return Goal(
            "invoice_saved",
            {
                "vendor": self.vendor,
                "invoice_number": self.invoice_number,
                "amount": self.amount,
                "due_date": self.due_date,
            },
        )

    def to_task(self) -> Task:
        """Create the legacy environment-progress adapter for this row."""
        return Task(
            "controlled-invoice-entry",
            (
                TaskStep("Vendor", ActionType.TYPE, self.vendor),
                TaskStep("Invoice number", ActionType.TYPE, self.invoice_number),
                TaskStep("Amount", ActionType.TYPE, self.amount),
                TaskStep("Due date", ActionType.TYPE, self.due_date),
                TaskStep("Submit invoice", ActionType.CLICK),
            ),
        )


@dataclass(frozen=True)
class InvoiceBatchEntryResult:
    """Outcome and timing for one invoice without hiding partial failures."""

    item: InvoiceBatchItem
    execution: PlanExecutionResult | None
    wall_clock_ms: float
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.execution and self.execution.success)


@dataclass(frozen=True)
class InvoiceBatchResult:
    entries: tuple[InvoiceBatchEntryResult, ...]

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def succeeded(self) -> int:
        return sum(entry.success for entry in self.entries)

    @property
    def failed(self) -> int:
        return self.total - self.succeeded

    @property
    def success(self) -> bool:
        return self.total > 0 and self.failed == 0

    @property
    def wall_clock_ms(self) -> float:
        return sum(entry.wall_clock_ms for entry in self.entries)


def load_invoice_csv(path: str | Path) -> tuple[InvoiceBatchItem, ...]:
    """Load a UTF-8 CSV, validate every row, and reject duplicate invoices."""

    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise InvoiceBatchInputError(f"batch file does not exist: {source}")
    if not source.is_file():
        raise InvoiceBatchInputError(f"batch path is not a file: {source}")

    errors: list[str] = []
    items: list[InvoiceBatchItem] = []
    seen: dict[tuple[str, str], int] = {}
    try:
        handle = source.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise InvoiceBatchInputError(f"cannot read batch file: {exc}") from exc

    with handle:
        reader = csv.DictReader(handle)
        headers = tuple(reader.fieldnames or ())
        missing = [name for name in REQUIRED_COLUMNS if name not in headers]
        if missing:
            raise InvoiceBatchInputError(
                "batch CSV is missing columns: " + ", ".join(missing)
            )
        for position, row in enumerate(reader, start=1):
            line_number = position + 1
            payload = {name: row.get(name, "") for name in REQUIRED_COLUMNS}
            try:
                spec = InvoiceGoalSpec.model_validate(payload)
            except ValidationError as exc:
                messages = "; ".join(
                    f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}"
                    for issue in exc.errors()
                )
                errors.append(f"line {line_number}: {messages}")
                continue

            duplicate_key = (spec.vendor.casefold(), spec.invoice_number.casefold())
            previous = seen.get(duplicate_key)
            if previous is not None:
                errors.append(
                    f"line {line_number}: duplicate vendor/invoice_number "
                    f"from line {previous}"
                )
                continue
            seen[duplicate_key] = line_number
            items.append(InvoiceBatchItem.from_spec(position, spec))

    if errors:
        raise InvoiceBatchInputError("invalid invoice batch:\n" + "\n".join(errors))
    if not items:
        raise InvoiceBatchInputError("batch CSV contains no invoice rows")
    return tuple(items)


ObserverFactory = Callable[[InvoiceBatchItem], ExecutionObserver | None]


class InvoiceBatchProcessor:
    """Process multiple invoice goals while retaining the controller cache."""

    def __init__(
        self,
        coordinator: ExecutionCoordinator,
        *,
        continue_on_error: bool = True,
    ) -> None:
        self.coordinator = coordinator
        self.continue_on_error = continue_on_error

    def process(
        self,
        environment: Environment,
        items: Iterable[InvoiceBatchItem],
        *,
        seed: int = 0,
        vary_seed: bool = False,
        observer_factory: ObserverFactory | None = None,
    ) -> InvoiceBatchResult:
        """Run one verified plan per row and isolate row-level exceptions."""

        entries: list[InvoiceBatchEntryResult] = []
        for offset, item in enumerate(items):
            goal = item.to_goal()
            task = item.to_task()
            observer = observer_factory(item) if observer_factory else None
            started = time.perf_counter()
            try:
                execution = self.coordinator.run(
                    environment,
                    goal,
                    seed=seed + offset if vary_seed else seed,
                    bootstrap_task=task,
                    observer=observer,
                )
                entries.append(
                    InvoiceBatchEntryResult(
                        item,
                        execution,
                        (time.perf_counter() - started) * 1000.0,
                    )
                )
            except Exception as exc:
                if not self.continue_on_error:
                    raise
                entries.append(
                    InvoiceBatchEntryResult(
                        item,
                        None,
                        (time.perf_counter() - started) * 1000.0,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
        return InvoiceBatchResult(tuple(entries))
