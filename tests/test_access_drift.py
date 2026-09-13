from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType

import pytest

from resilient_cua.access_drift import AccessDriftConfig, AccessDriftType
from resilient_cua.northwind_order import NorthwindOrderEnvironment


def _environment(drift: AccessDriftConfig) -> NorthwindOrderEnvironment:
    environment = object.__new__(NorthwindOrderEnvironment)
    environment.drift = drift
    environment.action_settle_ms = 0
    return environment


def test_access_drift_parser_supports_none_aliases_and_all() -> None:
    assert AccessDriftConfig.parse("none").modes == ()
    aliased = AccessDriftConfig.parse("labels, reorder, extra", seed=9, intensity=2)
    assert aliased.names == ("label", "column-reorder", "extra-row")
    assert aliased.seed == 9
    assert aliased.intensity == 2
    assert AccessDriftConfig.parse("all").names == tuple(
        mode.value for mode in AccessDriftType
    )


def test_access_drift_parser_rejects_unknown_modes_and_invalid_intensity() -> None:
    with pytest.raises(ValueError, match="unknown Access drift"):
        AccessDriftConfig.parse("teleport")
    with pytest.raises(ValueError, match="between 1 and 3"):
        AccessDriftConfig.parse("relocation", intensity=4)


def test_seeded_layout_is_reproducible_and_relocation_changes_geometry() -> None:
    stable = _environment(AccessDriftConfig()).resolved_field_layout()
    first = _environment(
        AccessDriftConfig.parse("relocation", seed=42, intensity=2)
    ).resolved_field_layout()
    second = _environment(
        AccessDriftConfig.parse("relocation", seed=42, intensity=2)
    ).resolved_field_layout()

    assert first == second
    assert first["main"][0].left != stable["main"][0].left
    assert first["main"][0].top != stable["main"][0].top
    assert first["detail"][0].left != stable["detail"][0].left


def test_label_drift_and_column_reorder_preserve_field_identity() -> None:
    environment = _environment(
        AccessDriftConfig.parse("label,column-reorder", seed=17, intensity=2)
    )
    layout = environment.resolved_field_layout()

    assert layout["main"][0].field == "CustomerID"
    assert layout["main"][0].label_text == "Client ID"
    detail_fields = tuple(item.field for item in layout["detail"])
    assert set(detail_fields) == {"ProductID", "UnitPrice", "Quantity"}
    assert detail_fields != ("ProductID", "UnitPrice", "Quantity")
    assert {
        item.field: item.control_name for item in layout["detail"]
    } == {
        "ProductID": "txtProductID",
        "UnitPrice": "txtUnitPrice",
        "Quantity": "txtQuantity",
    }


def test_resize_drift_changes_field_widths_without_changing_bindings() -> None:
    stable = _environment(AccessDriftConfig()).resolved_field_layout()
    resized = _environment(
        AccessDriftConfig.parse("resize", seed=17, intensity=2)
    ).resolved_field_layout()

    for section in ("main", "detail"):
        assert [item.field for item in resized[section]] == [
            item.field for item in stable[section]
        ]
        assert all(
            changed.width != original.width
            for changed, original in zip(resized[section], stable[section])
        )


def test_access_observation_metadata_identifies_active_perturbations() -> None:
    drift = AccessDriftConfig.parse("resize,extra-row", seed=3, intensity=1)
    metadata = _environment(drift)._observation_metadata()

    assert metadata == {
        "perturbed": True,
        "drift_modes": ("extra-row", "resize"),
        "drift_seed": 3,
        "drift_intensity": 1,
    }


def test_mdb_conversion_uses_a_disposable_source_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "Northwind.MDB"
    original.write_bytes(b"original database bytes")
    converted = tmp_path / "working.accdb"
    conversion_sources: list[Path] = []

    class FakeAccess:
        def ConvertAccessProject(
            self,
            source: str,
            destination: str,
            _version: int,
        ) -> None:
            conversion_sources.append(Path(source))
            Path(destination).write_bytes(Path(source).read_bytes())
            # Simulate Access touching the file it opened.
            Path(source).write_bytes(b"modified by Access")

        def Quit(self, option: int | None = None) -> None:
            assert option == 2

    client = ModuleType("win32com.client")
    client.DispatchEx = lambda _name: FakeAccess()
    package = ModuleType("win32com")
    package.client = client
    monkeypatch.setitem(sys.modules, "win32com", package)
    monkeypatch.setitem(sys.modules, "win32com.client", client)

    environment = object.__new__(NorthwindOrderEnvironment)
    environment.source_database = original
    environment.working_database = converted
    environment.baseline_max_order_id = 0
    monkeypatch.setattr(environment, "_scalar", lambda *_args: 17)

    environment._prepare_working_copy()

    assert conversion_sources
    assert conversion_sources[0] != original
    assert original.read_bytes() == b"original database bytes"
    assert converted.read_bytes() == b"original database bytes"
    assert environment.baseline_max_order_id == 17
