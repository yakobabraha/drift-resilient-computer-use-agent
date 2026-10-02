from __future__ import annotations

from pathlib import Path

import pytest

from tools.run_evaluation import ALL_CONDITIONS, build_plan, main


def _plan(tmp_path: Path, systems: set[str], conditions: set[str]):
    return build_plan(
        tmp_path,
        systems,
        conditions,
        model="gpt-5.6",
        reasoning_effort="low",
        image_detail="high",
        threshold=0.9,
        headed=False,
    )


def test_final_matrix_has_declared_sample_sizes(tmp_path: Path) -> None:
    plan = _plan(tmp_path, {"rpa", "hybrid", "vla", "batch"}, set(ALL_CONDITIONS))

    assert sum(item.system == "rpa" and item.condition != "batch20" for item in plan) == 120
    assert sum(item.system == "hybrid" and item.condition != "batch20" for item in plan) == 30
    assert sum(item.system == "vla" for item in plan) == 12
    assert sum(item.condition == "batch20" for item in plan) == 2


def test_popup_and_delete_are_injected_after_hybrid_learning(tmp_path: Path) -> None:
    plan = _plan(tmp_path, {"hybrid"}, {"popup", "delete"})
    popup = next(item for item in plan if item.condition == "popup")
    delete = next(item for item in plan if item.condition == "delete")

    assert popup.arguments[popup.arguments.index("--popup-invoice") + 1] == "2"
    assert delete.arguments[delete.arguments.index("--delete-invoice") + 1] == "2"
    assert all(item.api_backed for item in plan)


def test_vla_uses_only_predeclared_conditions(tmp_path: Path) -> None:
    plan = _plan(tmp_path, {"vla"}, set(ALL_CONDITIONS))

    assert {item.condition for item in plan} == {
        "stable", "relocation_style", "popup", "delete"
    }
    assert all("demos/evaluation_single_invoice.csv" in item.arguments for item in plan)


def test_batch_places_drift_at_invoice_eleven(tmp_path: Path) -> None:
    plan = _plan(tmp_path, {"batch"}, set(ALL_CONDITIONS))

    assert len(plan) == 2
    for item in plan:
        index = item.arguments.index("--drift-start-invoice")
        assert item.arguments[index + 1] == "11"


def test_api_execution_requires_explicit_authorization(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main([
            "--systems", "hybrid",
            "--conditions", "popup",
            "--output-root", str(tmp_path),
            "--execute",
        ])
