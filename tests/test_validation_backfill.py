"""Row reconstruction for the colour-validation backfill (no DB)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ftn_detects_sport_equipment.persistence import build_color_rows
from ftn_detects_sport_equipment.validation_backfill import item_to_sport_equipment_row


def _item() -> dict[str, object]:
    return {
        "id": 77, "image_id": 395761, "object_number": 2, "item_name": "black backpack", "qwen_label": "backpack",
        "crop_s3_key": "datasetssport_equipment /395761/cutouts/x.png", "color_is_glossy": False, "color_routing_used": "P2 matte",
        "swatches": [
            (77, 0, "#111111", "#141414", "True Black", "true_color", "True Black", 0.7, 6.0, 0.1, -0.2, 0.22, 296.0),
            (77, 1, "#3a3a3a", "#3a3a3a", "True Color", "true_color", "True Color", 0.3, 24.0, 0.0, 0.0, 0.0, 0.0),
        ],
    }


def test_item_to_sport_equipment_row_rebuilds_notebook_columns(tmp_path: Path) -> None:
    row = item_to_sport_equipment_row(_item(), tmp_path / "cutout.png")
    results = json.loads(row["extracted_color_results"])
    assert [r["hex_final"] for r in results] == ["#111111", "#3a3a3a"]
    assert results[0]["hex_raw"] == "#141414" and results[0]["proportion"] == 0.7
    assert json.loads(row["extracted_lab_lch"])[0]["lab"] == [6.0, 0.1, -0.2]
    assert row["dominant_color_result_type"] == "true_color"
    assert row["object_number"] == 2 and row["cutout_path"].endswith("cutout.png")

    # the validation stage can build its candidates from the rebuilt row
    color_validation = pytest.importorskip("ftn_detects_sport_equipment.color_validation", reason="SportEquipment color implementation is pending")
    candidates = color_validation.build_color_candidates(pd.Series(row))
    assert [c["candidate_id"] for c in candidates] == ["C1", "C2"]

    # and the persistence builder can turn an unvalidated rebuilt row back into swatches
    swatches = build_color_rows(pd.Series(row))
    assert len(swatches) == 2 and swatches[0]["lab_l"] == 6.0 and swatches[0]["removed"] is False


def test_item_without_swatches() -> None:
    item = _item(); item["swatches"] = []
    row = item_to_sport_equipment_row(item, None)
    assert json.loads(row["extracted_color_results"]) == [] and row["dominant_color_result_type"] == ""
