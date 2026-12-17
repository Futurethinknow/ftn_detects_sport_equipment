"""Sport equipment row and SQL contracts without a database or inference models."""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from ftn_detects_sport_equipment import persistence
from ftn_detects_sport_equipment.persistence import AssetKeys, as_bool, as_float, as_int, as_text, build_color_rows, build_item_rows, save_image_results


def items() -> pd.DataFrame:
    return pd.DataFrame([
        {"image_path": "/input/5.jpg", "object_id": "5_00001_object_001", "object_number": 1, "item_name": "black steering wheel", "simple_name": "steering wheel", "sport_equipment_group": "caravan and rv interior", "sport_equipment_group_confidence": 0.91, "item_confidence": 0.8, "sam_status": "ok:text_only", "sam_score": 0.9, "sam_instance_count": 1, "sam_boxes_xyxy_px": "[[10, 20, 80, 90]]", "sam_mask_x1_px": 10, "sam_mask_y1_px": 20, "sam_mask_x2_px": 80, "sam_mask_y2_px": 90, "mask_area_pixels": 1000},
        {"image_path": "/input/5.jpg", "object_id": "5_00001_object_002", "object_number": 2, "item_name": "steering wheel", "sam_status": "duplicate_suppressed", "sam_duplicate_of": "5_00001_object_001"},
    ])


class PersistenceTests(unittest.TestCase):
    def test_value_helpers(self) -> None:
        self.assertIsNone(as_text(np.nan))
        self.assertEqual(as_text(" steering wheel "), "steering wheel")
        self.assertEqual(as_int("3.0"), 3)
        self.assertIsNone(as_int("unknown"))
        self.assertEqual(as_float("0.5"), 0.5)
        self.assertIsNone(as_float(float("inf")))
        self.assertIs(as_bool("false"), False)
        self.assertIsNone(as_bool(pd.NA))

    def test_instance_rows_merge_attributes_and_assets(self) -> None:
        sport_equipment = pd.DataFrame([{"object_number": 1, "qwen_label": "steering wheel", "legacy_name": "steering wheel", "qwen_is_neon": False}])
        rows = build_item_rows(items(), sport_equipment, AssetKeys(crops={1: "sport_equipment/5/cutouts/steering_wheel.png"}))
        self.assertEqual(len(rows), 2)
        first, duplicate = rows
        self.assertEqual(first["object_number"], 1)
        self.assertEqual(first["legacy_name"], "steering wheel")
        self.assertEqual(first["sport_equipment_group"], "caravan and rv interior")
        self.assertEqual(first["sport_equipment_group_confidence"], 0.91)
        self.assertEqual(first["sam_boxes_xyxy_px"], [[10, 20, 80, 90]])
        self.assertEqual(first["crop_s3_key"], "sport_equipment/5/cutouts/steering_wheel.png")
        self.assertIs(first["qwen_is_neon"], False)
        self.assertEqual(duplicate["sam_duplicate_of"], first["object_id"])
        self.assertIsNone(duplicate["qwen_label"])
        self.assertEqual(set(first) - {"colors"}, set(persistence._ITEM_COLUMNS) - {"image_id", "pipeline_version"})


    def test_nullable_attribute_booleans(self) -> None:
        columns = ("qwen_is_neon", "qwen_is_metallic", "qwen_is_transparent", "qwen_is_translucent")
        for value, expected in ((pd.NA, None), (None, None), (False, False), (True, True)):
            with self.subTest(value=value):
                sport_equipment = pd.DataFrame([{"object_number": 1, **dict.fromkeys(columns, value)}]).astype({column: "boolean" for column in columns})
                row = build_item_rows(items().iloc[:1], sport_equipment)[0]
                for column in columns:
                    self.assertIs(row[column], expected)
                    
    def test_writer_uses_sport_equipment_image_counters(self) -> None:
        cursor = Mock()
        cursor.fetchone.return_value = (7,)
        counts = save_image_results(cursor, image_id=5, items_df=items(), sport_equipment_df=None, image_row={"objects_detected": 2, "qwen_detection_raw": "[]"}, asset_keys=None, pipeline_version="test", worker_name="test")
        self.assertEqual(counts, {"items": 2, "colors": 0})
        written = [call.args for call in cursor.execute.call_args_list]
        sql, values = next(call for call in written if "INSERT INTO detections.sport_equipment_processed" in call[0])
        self.assertEqual(values, (5, 2, 1, 1, "[]", "test", "test"))
        self.assertEqual(sql.count("%s"), len(values))
        self.assertIn("objects_detected, sam_objects_segmented", sql)


    def test_color_rows_keep_precomputed_lab(self) -> None:
        row = pd.Series({"extracted_color_results": json.dumps([{"hex_raw": "#112233", "hex_final": "#112233", "proportion": 1.0}]), "extracted_lab_lch": json.dumps([{"lab": [10.0, 2.0, 3.0], "lch": [10.0, 4.0, 30.0]}])})
        swatches = build_color_rows(row)
        self.assertEqual(len(swatches), 1)
        self.assertEqual(swatches[0]["lab_l"], 10.0)
        self.assertFalse(swatches[0]["removed"])
 
    def test_validated_color_mapping_preserves_removed_entries(self) -> None:
        kept = {"candidate_id": "C1", "original_index": 0, "hex_final": "#112233", "proportion": 0.7}
        removed = {"candidate_id": "C2", "original_index": 1, "hex_final": "#000000", "proportion": 0.3, "qwen_classification": "SHADOW"}
        row = pd.Series({"qwen_color_validation_status": "ok", "qwen_color_validation_kept_colors": json.dumps([kept]), "qwen_color_validation_removed_colors": json.dumps([removed]), "extracted_color_results": json.dumps([{**kept, "proportion": 1.0}])})
        with patch.object(persistence, "_lab_from_hex", return_value={"lab_l": 10.0}):
            swatches = build_color_rows(row)
        self.assertEqual([entry["removed"] for entry in swatches], [False, True])
        self.assertEqual(swatches[0]["proportion"], 1.0)
        self.assertEqual(swatches[1]["validation_classification"], "SHADOW")

    def test_empty_rows(self) -> None:
        self.assertEqual(build_item_rows(pd.DataFrame(), None), [])
        
    def test_surface_attributes_are_persisted(self) -> None:
        fields = {"qwen_texture": "matte", "qwen_texture_confidence": 0.9, "qwen_shape": "cylindrical", "qwen_shape_confidence": 0.8, "qwen_is_transparent_raw": "false", "qwen_is_transparent": False, "qwen_transparent_confidence": 0.7, "qwen_is_translucent_raw": "true", "qwen_is_translucent": True, "qwen_translucent_confidence": 0.6, "qwen_optical_type": "translucent", "qwen_material_tint": "tinted", "qwen_background_visible_through": "yes"}
        sport_equipment = pd.DataFrame([{"object_number": 1, **fields}])
        row = build_item_rows(items().iloc[:1], sport_equipment)[0]
        self.assertEqual({column: row[column] for column in fields}, fields)
        self.assertTrue(set(fields) <= set(persistence._ITEM_COLUMNS))
