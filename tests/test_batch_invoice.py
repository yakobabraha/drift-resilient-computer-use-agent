from __future__ import annotations

from types import SimpleNamespace

import pytest

from resilient_cua.batch_invoice import (
    InvoiceBatchInputError,
    InvoiceBatchItem,
    InvoiceBatchProcessor,
    load_invoice_csv,
)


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
    assert items[0].to_goal().parameters["vendor"] == "ACME GmbH"
    assert items[1].amount == "99.95"
    assert items[1].to_task().steps[1].value == "INV-2"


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

    def run(self, environment, goal, **kwargs):
        del environment, kwargs
        number = goal.parameters["invoice_number"]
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
    assert result.total == 3
    assert result.succeeded == 2
    assert result.failed == 1
    assert result.entries[1].error == "RuntimeError: simulated row failure"
