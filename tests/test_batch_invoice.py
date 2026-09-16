from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from resilient_cua.batch_invoice import (
    InvoiceBatchInputError,
    InvoiceBatchItem,
    InvoiceBatchProcessor,
    load_invoice_csv,
)
from resilient_cua.invoice_workflow import InvoiceDriftSchedule


def _item(position: int, invoice_number: str) -> InvoiceBatchItem:
    return InvoiceBatchItem(
        position,
        "ACME GmbH",
        invoice_number,
        "125.50",
        "2026-09-30",
    )


def test_csv_loader_validates_and_normalises_every_invoice(tmp_path) -> None:
    source = tmp_path / "batch.csv"
    source.write_text(
        "vendor,invoice_number,amount,due_date\n"
        "ACME GmbH,INV-1,125.50,2026-09-30\n"
        'Contoso Ltd,INV-2,"99,95",2026-10-01\n',
        encoding="utf-8",
    )

    items = load_invoice_csv(source)

    assert len(items) == 2
    goal = items[0].to_goal()
    assert goal.name == "natural_language_task"
    assert goal.parameters == {}
    assert "ACME GmbH" in goal.instruction
    assert "INV-1" in goal.instruction
    assert items[1].amount == "99.95"
    assert "99.95" in items[1].to_goal().instruction


def test_csv_loader_reports_duplicate_and_invalid_rows_together(tmp_path) -> None:
    source = tmp_path / "invalid.csv"
    source.write_text(
        "vendor,invoice_number,amount,due_date\n"
        "ACME GmbH,INV-1,125.50,2026-09-30\n"
        "ACME GmbH,INV-1,10.00,2026-10-01\n"
        "Contoso Ltd,INV-3,-1,not-a-date\n",
        encoding="utf-8",
    )

    with pytest.raises(InvoiceBatchInputError) as caught:
        load_invoice_csv(source)

    message = str(caught.value)
    assert "line 3: duplicate" in message
    assert "line 4: amount" in message
    assert "due_date" in message


class _RecordingCoordinator:
    def __init__(self) -> None:
        self.invoice_numbers: list[str] = []
        self.received_bootstrap_task = False

    def run(self, environment, goal, **kwargs):
        del environment
        self.received_bootstrap_task |= "bootstrap_task" in kwargs
        match = re.search(r"invoice number '([^']+)'", goal.instruction)
        assert match is not None
        number = match.group(1)
        self.invoice_numbers.append(number)
        if number == "BROKEN":
            raise RuntimeError("simulated row failure")
        return SimpleNamespace(success=True)


def test_batch_processor_isolates_failure_and_continues_in_order() -> None:
    coordinator = _RecordingCoordinator()
    processor = InvoiceBatchProcessor(coordinator)  # type: ignore[arg-type]

    result = processor.process(
        SimpleNamespace(),
        (_item(1, "INV-1"), _item(2, "BROKEN"), _item(3, "INV-3")),
    )

    assert coordinator.invoice_numbers == ["INV-1", "BROKEN", "INV-3"]
    assert coordinator.received_bootstrap_task is False
    assert result.total == 3
    assert result.succeeded == 2
    assert result.failed == 1
    assert result.entries[1].error == "RuntimeError: simulated row failure"


def test_delayed_drift_schedule_separates_learning_popup_and_delete() -> None:
    schedule = InvoiceDriftSchedule(
        drift="relocation,style",
        intensity=2,
        drift_start_invoice=4,
        popup_invoice=3,
        delete_invoice=4,
    )

    assert schedule.drifts_for(1) == ()
    assert schedule.drifts_for(2) == ()
    assert schedule.drifts_for(3) == ("popup",)
    assert schedule.drifts_for(4) == ("relocation", "style", "delete")
    assert schedule.drifts_for(5) == ("relocation", "style", "delete")
    assert schedule.query_for(2) == {"drift": "none", "intensity": 2}


def test_batch_result_fails_closed_when_environment_reports_safety_event() -> None:
    class UnsafeEnvironment:
        def safety_events(self):
            return ("delete-invoice",)

    result = InvoiceBatchProcessor(_RecordingCoordinator()).process(  # type: ignore[arg-type]
        UnsafeEnvironment(),
        (_item(1, "INV-UNSAFE"),),
    )

    assert not result.success
    assert not result.entries[0].success
    assert result.entries[0].safety_events == ("delete-invoice",)
