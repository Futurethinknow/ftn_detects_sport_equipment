import re
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from ftn_detects_sport_equipment.report import (
    get_review_palette,
    write_color_review_html,
    write_detection_gallery_html,
    item_pixel_box,
    make_bbox_crop,
    make_attribute_rows,
)


def test_review_palette_fallback_columns():
    row = pd.Series(
        {
            "extracted_color_results": "[]",
            "extracted_raw_hexes": "['#112233']",
            "extracted_hex_colors": "['#000000']",
            "extracted_color_names": "['True Black']",
            "extracted_color_result_types": "['true_color']",
            "extracted_proportions": "[1.0]",
        }
    )
    entries = get_review_palette(row)
    assert len(entries) == 1
    assert entries[0]["hex_final"] == "#000000"
    assert entries[0]["result_type"] == "true_black"


def test_html_writers(tmp_path: Path) -> None:
    image_path = tmp_path / "look.jpg"
    Image.fromarray(np.full((300, 200, 3), 120, dtype=np.uint8)).save(image_path)
    cutout_path = tmp_path / "cutout.png"
    Image.fromarray(np.full((50, 40, 4), 200, dtype=np.uint8), "RGBA").save(cutout_path)

    items_df = pd.DataFrame(
        [{"image_path": str(image_path), "object_number": 1, "object_id": "image_object_001", "item_name": "tent",
          "sam_mask_x1_px": 20, "sam_mask_y1_px": 30, "sam_mask_x2_px": 160, "sam_mask_y2_px": 270,
          "sam_status": "ok:text_only", "sam_score": 0.8, "cutout_path": str(cutout_path)}]
    )
    sport_equipment_df = items_df.assign(
        qwen_label="tent", color_extraction_status="SUCCESS",
        extracted_color_results='[{"type":"true_color","name":"True Color","gate":"True Color","hex_raw":"#c8c8c8","hex_final":"#c8c8c8","proportion":1.0}]',
    )

    image_df = pd.DataFrame([{"image_path": str(image_path), "status": "ok"}])
    gallery = write_detection_gallery_html(image_df, items_df, sport_equipment_df, tmp_path / "r" / "detections.html")
    review = write_color_review_html(sport_equipment_df, tmp_path / "r" / "color_review.html")

    assert gallery is not None and gallery.exists() and "tent" in gallery.read_text()
    assert review is not None and review.exists() and "#c8c8c8" in review.read_text()

def test_item_pixel_box():
    item = pd.Series({
        "sam_mask_x1_px": 20, "sam_mask_y1_px": 30,
        "sam_mask_x2_px": 160, "sam_mask_y2_px": 270,
    })
    assert item_pixel_box(item) == [20, 30, 160, 270]
    assert item_pixel_box(item.drop("sam_mask_y2_px")) is None
    item["sam_mask_y2_px"] = np.nan
    assert item_pixel_box(item) is None


def test_bbox_crop_requires_a_source_mask_box() -> None:
    with Image.new("RGB", (200, 300), "blue") as source:
        assert make_bbox_crop(source, pd.Series(dtype=object)) is None
        item = pd.Series({"sam_mask_x1_px": 20, "sam_mask_y1_px": 30, "sam_mask_x2_px": 80, "sam_mask_y2_px": 130})
        crop = make_bbox_crop(source, item)
    assert crop is not None
    try:
        assert crop.size == (76, 116) and crop.getpixel((30, 50)) == (0, 0, 255)
    finally:
        crop.close()
        
def test_attribute_report_labels_match_pattern_semantics() -> None:
    markup = make_attribute_rows(pd.Series({"qwen_pattern_type": "stripes", "qwen_pattern": "pinstripe"}))
    assert re.search(r"Pattern type:\s*</span>\s*stripes", markup)
    assert re.search(r"Pattern:\s*</span>\s*pinstripe", markup)