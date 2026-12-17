"""Colour extraction on synthetic cutouts (CPU only, no models)."""

from ast import literal_eval
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from PIL import Image

from ftn_detects_sport_equipment.color_extraction import (
    ColorInterceptors,
    ciede2000,
    extract_colors_for_df,
    extract_colors_for_row,
    lab100_to_rgb_tuple,
    rgb_tuple_to_lab100,
)

def _write_cutout(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (160, 200)) -> None:
    """Solid-colour RGBA cutout with an elliptical alpha mask."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    ellipse = (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) <= 1.0
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., :3] = rgb
    arr[..., 3] = ellipse.astype(np.uint8) * 255
    Image.fromarray(arr, "RGBA").save(path)


def _row(cutout_path: Path, **extra: Any) -> pd.Series:
    base = {
        "image_path": "/tmp/img.jpg",
        "object_id": "img_00001_object_001",
        "object_number": 1,
        "sport_equipment_group": "car gear accessories",
        "item_name": "backpack",
        "cutout_path": str(cutout_path),
        "qwen_label": "backpack",
        "qwen_color": "red",
        "qwen_color_confidence": 0.9,
        "qwen_color_type": "solid",
        "qwen_color_type_confidence": 0.9,
        "qwen_material": "nylon",
        "qwen_material_type": "ripstop",
        "qwen_metallic_type_confidence": 0.0,
        "qwen_is_neon": False,
        "qwen_neon_confidence": 0.0,
        "qwen_is_metallic": False,
        "qwen_metallic_confidence": 0.0,
        "qwen_is_transparent_or_translucent": False,
        "qwen_transparent_or_translucent_confidence": 0.0,
    }
    base.update(extra)
    return pd.Series(base)


def test_lab_roundtrip_and_ciede() -> None:
    lab = rgb_tuple_to_lab100((200, 30, 30))
    rgb = lab100_to_rgb_tuple(lab)
    assert all(abs(a - b) <= 3 for a, b in zip(rgb, (200, 30, 30)))
    assert ciede2000(lab, lab) == 0.0
    assert ciede2000(lab, rgb_tuple_to_lab100((30, 30, 200))) > 30


def test_solid_red_cutout_extracts_red(tmp_path: Path) -> None:
    cutout = tmp_path / "red_cutout.png"
    _write_cutout(cutout, (200, 30, 30))

    result = extract_colors_for_row(_row(cutout), 0, ColorInterceptors())

    assert result["color_extraction_status"] == "SUCCESS"
    hexes = literal_eval(result["extracted_hex_colors"])
    assert hexes, result["color_telemetry"]
    r, g, b = (int(hexes[0][i : i + 2], 16) for i in (1, 3, 5))
    assert r > 150 and g < 80 and b < 80
    props = literal_eval(result["extracted_proportions"])
    assert abs(sum(props) - 1.0) < 0.02
    assert "color_processing_time_seconds" not in result
    assert "routing_reason" in result


def test_missing_cutout_is_skipped(tmp_path: Path) -> None:
    result = extract_colors_for_row(_row(tmp_path / "nope.png"), 0, ColorInterceptors())
    assert result["color_extraction_status"] == "SKIPPED_NO_IMAGE"
    assert result["extracted_hex_colors"] == "[]"


def test_extract_colors_for_df_writes_csv(tmp_path: Path) -> None:
    cutout = tmp_path / "blue_cutout.png"
    _write_cutout(cutout, (20, 40, 210))
    df = pd.DataFrame([
        _row(cutout),
        _row(tmp_path / "missing.png", object_id="img_00001_object_002", object_number=2),
    ])
    csv_path = tmp_path / "out.csv"

    out = extract_colors_for_df(df, csv_path=csv_path)

    assert len(out) == 2
    assert list(out["color_extraction_status"]) == ["SUCCESS", "SKIPPED_NO_IMAGE"]
    assert out["object_id"].tolist() == df["object_id"].tolist()
    assert out["object_number"].tolist() == [1, 2]
    assert csv_path.exists()
    assert pd.read_csv(csv_path).shape[0] == 2
