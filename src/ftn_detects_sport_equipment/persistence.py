"""Persist sport equipment instances, Qwen attributes and optional color results."""

from __future__ import annotations

import ast
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from psycopg2.extensions import cursor as Cursor

import numpy as np
import pandas as pd
from psycopg2.extras import Json, execute_values

from .color.cam16 import rgb_to_cam16
from .color.matching import ColorMatcher

logger = logging.getLogger(__name__)


@dataclass
class AssetKeys:
    """S3 keys of uploaded files, keyed by object number."""

    crops: Dict[int, str] = field(default_factory=dict)
    masks: Dict[int, str] = field(default_factory=dict)
    overlays: Dict[int, str] = field(default_factory=dict)
    evidence: Dict[int, str] = field(default_factory=dict)
    color_references: Dict[int, str] = field(default_factory=dict)


# ── Value helpers ────────────────────────────────────────────────────────────

def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        if pd.isna(value) is True:
            return True
    except (TypeError, ValueError):
        pass
    return False


def as_text(value: Any) -> Optional[str]:
    if _missing(value):
        return None
    text = str(value).strip()
    return text if text and text.lower() != "nan" else None


def as_int(value: Any) -> Optional[int]:
    if _missing(value):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def as_float(value: Any) -> Optional[float]:
    if _missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def as_bool(value: Any) -> Optional[bool]:
    if _missing(value):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "no", "n", "f"}:
        return False
    return None


def parse_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    text = as_text(value)
    if not text:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            continue
    return []


def _hex7(value: Any) -> Optional[str]:
    text = as_text(value)
    if not text:
        return None
    text = text.lower()
    if re.fullmatch(r"[0-9a-f]{6}", text):
        text = "#" + text
    return text if re.fullmatch(r"#[0-9a-f]{6}", text) else None


def _lab_from_hex(hex_code: Optional[str]) -> Dict[str, Optional[float]]:
    if not hex_code:
        return {"lab_l": None, "lab_a": None, "lab_b": None, "lch_c": None, "lch_h": None}
    from .color_extraction import lab_to_lch_tuple, rgb_tuple_to_lab100

    rgb = tuple(int(hex_code[i : i + 2], 16) for i in (1, 3, 5))
    lab = rgb_tuple_to_lab100(rgb)
    _, c, h = lab_to_lch_tuple(lab)
    return {
        "lab_l": round(float(lab[0]), 3),
        "lab_a": round(float(lab[1]), 3),
        "lab_b": round(float(lab[2]), 3),
        "lch_c": round(float(c), 3),
        "lch_h": round(float(h), 3),
    }


# ── Row builders ─────────────────────────────────────────────────────────────


_QWEN_TEXT = (
    "qwen_label", "qwen_color", "qwen_color_type",
    "qwen_material", "qwen_material_type", "qwen_pattern_type", "qwen_pattern",
    "qwen_is_neon_raw", "qwen_is_metallic_raw", "qwen_metallic_type",
    "qwen_is_transparent_raw", "qwen_is_translucent_raw", "qwen_status", "qwen_model_id",
    "qwen_raw_response", "qwen_error", "qwen_texture", "qwen_shape",
    "qwen_optical_type", "qwen_material_tint", "qwen_background_visible_through",
)
_QWEN_FLOAT = (
    "qwen_label_confidence",
    "qwen_color_confidence", "qwen_color_type_confidence", "qwen_material_confidence",
    "qwen_material_type_confidence", "qwen_pattern_type_confidence", "qwen_pattern_confidence",
    "qwen_neon_confidence", "qwen_metallic_confidence", "qwen_metallic_type_confidence",
    "qwen_transparent_confidence", "qwen_translucent_confidence", "qwen_texture_confidence", "qwen_shape_confidence",
    "qwen_optical_type_confidence", "qwen_material_tint_confidence", "qwen_background_visible_through_confidence",
)
_QWEN_BOOL = ("qwen_is_neon", "qwen_is_metallic", "qwen_is_transparent", "qwen_is_translucent")


def build_item_rows(
    items_df: pd.DataFrame,
    sport_equipment_df: Optional[pd.DataFrame],
    asset_keys: Optional[AssetKeys] = None,
) -> List[Dict[str, Any]]:
    """Build sport equipment rows enriched from the matching instance result."""
    rows: List[Dict[str, Any]] = []
    if items_df is None or items_df.empty:
        return rows
    asset_keys = asset_keys or AssetKeys()

    sport_equipment_by_index: Dict[int, pd.Series] = {}
    if sport_equipment_df is not None and not sport_equipment_df.empty and "object_number" in sport_equipment_df.columns:
        for _, frow in sport_equipment_df.iterrows():
            idx = as_int(frow.get("object_number"))
            if idx is not None:
                sport_equipment_by_index[idx] = frow

    for _, item in items_df.iterrows():
        object_number = as_int(item.get("object_number"))
        if object_number is None:
            continue
        f = sport_equipment_by_index.get(object_number, pd.Series(dtype=object))

        row: Dict[str, Any] = {
            "object_number": object_number,
            "item_name": as_text(item.get("item_name")) or "unknown",
            "object_id": as_text(item.get("object_id")),
            "sport_equipment_group": as_text(item.get("sport_equipment_group")),
            "simple_name": as_text(item.get("simple_name")),
            "sport_equipment_group_confidence": as_float(item.get("sport_equipment_group_confidence")),
            "item_confidence": as_float(item.get("item_confidence")),
            "sam_duplicate_of": as_text(item.get("sam_duplicate_of")),
            "legacy_name": as_text(f.get("legacy_name")),
            "x1": as_int(item.get("sam_mask_x1_px")),
            "y1": as_int(item.get("sam_mask_y1_px")),
            "x2": as_int(item.get("sam_mask_x2_px")),
            "y2": as_int(item.get("sam_mask_y2_px")),
            "sam_status": as_text(item.get("sam_status")),
            "sam_score": as_float(item.get("sam_score")),
            "sam_instance_count": as_int(item.get("sam_instance_count")),
            "sam_boxes_xyxy_px": parse_list(item.get("sam_boxes_xyxy_px")) or None,
            "mask_x1": as_int(item.get("sam_mask_x1_px")),
            "mask_y1": as_int(item.get("sam_mask_y1_px")),
            "mask_x2": as_int(item.get("sam_mask_x2_px")),
            "mask_y2": as_int(item.get("sam_mask_y2_px")),
            "mask_area": as_int(item.get("mask_area_pixels")),
            "mask_area_ratio": as_float(item.get("mask_area_ratio")),
            "crop_s3_key": asset_keys.crops.get(object_number),
            "mask_s3_key": asset_keys.masks.get(object_number),
            "overlay_s3_key": asset_keys.overlays.get(object_number),
            "color_reference_s3_key": asset_keys.color_references.get(object_number),
        }

        for column in _QWEN_TEXT:
            row[column] = as_text(f.get(column))
        for column in _QWEN_FLOAT:
            row[column] = as_float(f.get(column))
        for column in _QWEN_BOOL:
            row[column] = as_bool(f.get(column))

        row.update(
            {
                "color_extraction_status": as_text(f.get("color_extraction_status")),
                "color_dominant_type": as_text(f.get("dominant_color_result_type")),
                "color_is_glossy": as_bool(f.get("glossy_state")),
                "color_routing_used": as_text(f.get("routing_reason")),
                "color_telemetry": as_text(f.get("color_telemetry")),
                "color_semantic_metallic": as_bool(f.get("semantic_metallic_prior")),
                "color_semantic_neon": as_bool(f.get("semantic_neon_prior")),
                "color_primary_hint": as_text(f.get("semantic_primary_color_hint")),
                "color_material_hint": as_text(f.get("semantic_material_hint")),
                "lightness_correction_applied": as_bool(f.get("lightness_correction_applied")),
                "lightness_correction_telemetry": as_text(f.get("lightness_correction_telemetry")),
                "lightness_polynomial_shift_applied": as_bool(f.get("lightness_polynomial_shift_applied")),
                "lightness_polynomial_shift_telemetry": as_text(f.get("lightness_polynomial_shift_telemetry")),
                "color_validation_status": as_text(f.get("qwen_color_validation_status")),
                "color_validation_error": as_text(f.get("qwen_color_validation_error")),
                "color_validation_reasoning": as_text(f.get("qwen_color_validation_reasoning")),
                "color_validation_decisions": parse_list(f.get("qwen_color_validation_decisions")) or None,
                "color_validation_kept_count": as_int(f.get("qwen_color_validation_kept_count")),
                "color_validation_removed_count": as_int(f.get("qwen_color_validation_removed_count")),
                "color_validation_raw_response": as_text(f.get("qwen_color_validation_raw_response")),
                "color_validation_evidence_s3_key": asset_keys.evidence.get(object_number),
            }
        )
        row["colors"] = build_color_rows(f) if len(f) else []
        rows.append(row)
    return rows


def _swatch(
    *,
    swatch_index: int,
    candidate_id: Optional[str],
    entry: Dict[str, Any],
    proportion: Optional[float],
    proportion_raw: Optional[float],
    lab: Optional[Dict[str, Any]],
    removed: bool,
) -> Optional[Dict[str, Any]]:
    hex_final = _hex7(entry.get("hex_final")) or _hex7(entry.get("hex_raw"))
    if not hex_final:
        return None
    result_type = as_text(entry.get("type") or entry.get("result_type")) or "true_color"
    lab_values = lab if lab and lab.get("lab_l") is not None else _lab_from_hex(hex_final)
    return {
        "swatch_index": swatch_index,
        "candidate_id": candidate_id,
        "hex_code": hex_final,
        "hex_raw": _hex7(entry.get("hex_raw")),
        "color_name": as_text(entry.get("name")),
        "result_type": result_type,
        "gate_used": as_text(entry.get("gate")),
        "proportion": proportion,
        "proportion_raw": proportion_raw,
        "is_metallic": result_type == "metallic",
        "is_neon": result_type == "neon",
        **lab_values,
        "identity_hex": _hex7((lab or {}).get("identity_hex")) or _hex7(entry.get("identity_hex")),
        "removed": removed,
        "validation_classification": as_text(entry.get("qwen_classification")),
        "validation_confidence": as_text(entry.get("qwen_confidence")),
        "validation_reason": as_text(entry.get("qwen_reason")),
    }


def _lab_entry(entry: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    lab = entry.get("lab") or [None, None, None]
    lch = entry.get("lch") or [None, None, None]
    return {
        "identity_hex": _hex7(entry.get("identity_hex")),
        "lab_l": as_float(lab[0]) if len(lab) > 0 else None,
        "lab_a": as_float(lab[1]) if len(lab) > 1 else None,
        "lab_b": as_float(lab[2]) if len(lab) > 2 else None,
        "lch_c": as_float(lch[1]) if len(lch) > 1 else None,
        "lch_h": as_float(lch[2]) if len(lch) > 2 else None,
    }


def build_color_rows(sport_equipment_row: pd.Series) -> List[Dict[str, Any]]:
    """Swatches for one item: kept ones with post-validation proportions, removed ones flagged."""
    results = parse_list(sport_equipment_row.get("extracted_color_results"))
    lab_list = [_lab_entry(e) for e in parse_list(sport_equipment_row.get("extracted_lab_lch"))]
    validated = as_text(sport_equipment_row.get("qwen_color_validation_status")) == "ok"

    rows: List[Dict[str, Any]] = []

    if validated:
        kept = parse_list(sport_equipment_row.get("qwen_color_validation_kept_colors"))
        removed = parse_list(sport_equipment_row.get("qwen_color_validation_removed_colors"))
        for position, audit in enumerate(kept):
            if not isinstance(audit, dict):
                continue
            cleaned = results[position] if position < len(results) and isinstance(results[position], dict) else {}
            swatch = _swatch(
                swatch_index=as_int(audit.get("original_index")) if audit.get("original_index") is not None else position,
                candidate_id=as_text(audit.get("candidate_id")),
                entry={**audit, **cleaned},
                proportion=as_float(cleaned.get("proportion", audit.get("proportion"))),
                proportion_raw=as_float(audit.get("proportion")),
                lab=lab_list[position] if position < len(lab_list) else None,
                removed=False,
            )
            if swatch:
                rows.append(swatch)
        for position, audit in enumerate(removed):
            if not isinstance(audit, dict):
                continue
            swatch = _swatch(
                swatch_index=as_int(audit.get("original_index")) if audit.get("original_index") is not None else len(kept) + position,
                candidate_id=as_text(audit.get("candidate_id")),
                entry=audit,
                proportion=None,
                proportion_raw=as_float(audit.get("proportion")),
                lab=None,
                removed=True,
            )
            if swatch:
                rows.append(swatch)
    else:
        for position, entry in enumerate(results):
            if not isinstance(entry, dict):
                continue
            proportion = as_float(entry.get("proportion"))
            swatch = _swatch(
                swatch_index=position,
                candidate_id=f"C{position + 1}",
                entry=entry,
                proportion=proportion,
                proportion_raw=proportion,
                lab=lab_list[position] if position < len(lab_list) else None,
                removed=False,
            )
            if swatch:
                rows.append(swatch)

    # Guard the UNIQUE (detection_id, swatch_index) constraint against odd inputs.
    seen: set = set()
    for position, swatch in enumerate(sorted(rows, key=lambda r: r["swatch_index"])):
        if swatch["swatch_index"] in seen:
            swatch["swatch_index"] = max(seen) + 1
        seen.add(swatch["swatch_index"])
    return rows


# ── Writers ──────────────────────────────────────────────────────────────────

_ITEM_COLUMNS = (
    "image_id", "object_number", "item_name",
    "object_id", "sport_equipment_group", "simple_name", "sport_equipment_group_confidence",
    "item_confidence", "sam_duplicate_of", "legacy_name",
    "x1", "y1", "x2", "y2",
    "sam_status", "sam_score", "sam_instance_count", "sam_boxes_xyxy_px",
    "mask_x1", "mask_y1", "mask_x2", "mask_y2", "mask_area", "mask_area_ratio",
    "crop_s3_key", "mask_s3_key", "overlay_s3_key", "color_reference_s3_key",
    *_QWEN_TEXT, *_QWEN_FLOAT, *_QWEN_BOOL,
    "color_extraction_status", "color_dominant_type", "color_is_glossy", "color_routing_used",
    "color_telemetry", "color_semantic_metallic", "color_semantic_neon", "color_primary_hint",
    "color_material_hint", "lightness_correction_applied", "lightness_correction_telemetry",
    "lightness_polynomial_shift_applied", "lightness_polynomial_shift_telemetry",
    "color_validation_status", "color_validation_error", "color_validation_reasoning",
    "color_validation_decisions", "color_validation_kept_count", "color_validation_removed_count",
    "color_validation_raw_response", "color_validation_evidence_s3_key",
    "pipeline_version",
)

COLOR_MATCHING_VERSION = "cam16-ucs-lizzy-ftn5-v1"
COLOR_MATCH_COLUMNS = (
    "ftn_cluster_id", "pantone_id", "archroma_id", "csi_id", "coloro_id", "lizzy_color_id",
    "lizzy_cam16_ucs_distance", "ftn_cluster_cam16_ucs_distance",
    "pantone_swatch_id", "archroma_swatch_id", "csi_swatch_id", "coloro_swatch_id",
)


def enrich_color_row(swatch: Dict[str, Any], matcher: ColorMatcher) -> Dict[str, Any]:
    hex_raw = _hex7(swatch.get("hex_raw"))
    identity_hex = _hex7(swatch.get("identity_hex")) or hex_raw
    if hex_raw is None or identity_hex is None:
        raise ValueError("A valid raw swatch hex is required")

    raw_rgb = [int(hex_raw[i:i + 2], 16) for i in (1, 3, 5)]
    identity_rgb = [int(identity_hex[i:i + 2], 16) for i in (1, 3, 5)]
    jch, jab = rgb_to_cam16(identity_rgb)
    jab = np.round(jab, 6).tolist()
    finish = swatch.get("result_type")
    match = matcher.match(jab, finish if finish in {"metallic", "neon"} else "regular")
    return {
        **swatch, **match, "identity_hex": identity_hex, "cam16_jch": jch.tolist(),
        "jab_cam16_ucs": jab, "final_extracted_rgb": ",".join(map(str, raw_rgb)),
        "final_extracted_jch": None, "color_matching_version": COLOR_MATCHING_VERSION,
        "color_reference_fingerprint": matcher.fingerprint,
    }


_COLOR_COLUMNS = (
    "detection_id", "swatch_index", "candidate_id", "hex_code", "hex_raw", "color_name", "result_type",
    "gate_used", "proportion", "proportion_raw", "is_metallic", "is_neon",
    "lab_l", "lab_a", "lab_b", "lch_c", "lch_h",
    "removed", "validation_classification", "validation_confidence", "validation_reason",
    "final_extracted_rgb", "final_extracted_jch", "identity_hex", "cam16_jch", "jab_cam16_ucs",
    *COLOR_MATCH_COLUMNS, "color_matching_version", "color_reference_fingerprint",
)

_JSONB_COLUMNS = {"sam_boxes_xyxy_px", "color_validation_decisions"}


def _values(row: Dict[str, Any], columns: Sequence[str]) -> tuple:
    out = []
    for column in columns:
        value = row.get(column)
        if column in _JSONB_COLUMNS and value is not None:
            value = Json(value)
        out.append(value)
    return tuple(out)


def _insert_sql(table: str, columns: Sequence[str], returning: bool = False) -> str:
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(['%s'] * len(columns))})"
    )
    return sql + (" RETURNING id" if returning else "")


def delete_image_results(cursor: Cursor, image_id: int) -> None:
    cursor.execute("DELETE FROM detections.sport_equipment_items WHERE image_id = %s", (image_id,))
    cursor.execute("DELETE FROM detections.sport_equipment_processed WHERE image_id = %s", (image_id,))


def save_image_results(
    cursor: Cursor,
    *,
    image_id: int,
    items_df: pd.DataFrame,
    sport_equipment_df: Optional[pd.DataFrame],
    image_row: Optional[Dict[str, Any]],
    asset_keys: Optional[AssetKeys],
    pipeline_version: str,
    worker_name: str,
    color_matcher: Optional[ColorMatcher] = None,
) -> Dict[str, int]:
    """Replace every row for ``image_id`` using an open cursor (caller owns the transaction)."""
    item_rows = build_item_rows(items_df, sport_equipment_df, asset_keys)
    image_row = image_row or {}
    if color_matcher is None and any(item.get("colors") for item in item_rows):
        color_matcher = ColorMatcher.load(cursor)

    delete_image_results(cursor, image_id)

    color_values = []
    for item in item_rows:
        item["image_id"] = image_id
        item["pipeline_version"] = pipeline_version
        cursor.execute(_insert_sql("detections.sport_equipment_items", _ITEM_COLUMNS, returning=True), _values(item, _ITEM_COLUMNS))
        detection_id = cursor.fetchone()[0]
        for swatch in item.get("colors", []):
            swatch["detection_id"] = detection_id
            color_values.append(_values(enrich_color_row(swatch, color_matcher), _COLOR_COLUMNS))

    if color_values:
        execute_values(
            cursor,
            f"INSERT INTO detections.sport_equipment_colors ({', '.join(_COLOR_COLUMNS)}) VALUES %s",
            color_values,
        )

    cutout_count = sum(1 for item in item_rows if str(item.get("sam_status") or "").startswith("ok:"))
    cursor.execute(
        """
        INSERT INTO detections.sport_equipment_processed (
            image_id, status, error, objects_detected, sam_objects_segmented,
            sam_duplicates_removed, qwen_detection_raw, pipeline_version, worker_name, processed_at
        ) VALUES (%s, 'ok', NULL, %s, %s, %s, %s, %s, %s, NOW())
        """,
        (
            image_id,
            as_int(image_row.get("objects_detected")),
            cutout_count,
            sum(item.get("sam_status") == "duplicate_suppressed" for item in item_rows),
            as_text(image_row.get("qwen_detection_raw")),
            pipeline_version,
            worker_name,
        ),
    )
    return {"items": len(item_rows), "colors": len(color_values)}


def mark_processed_error(
    cursor: Cursor,
    *,
    image_id: int,
    status: str,
    error: str,
    pipeline_version: str,
    worker_name: str,
) -> None:
    """Record a permanent failure so the image is not queued again."""
    cursor.execute(
        """
        INSERT INTO detections.sport_equipment_processed (
            image_id, status, error, pipeline_version, worker_name, processed_at
        ) VALUES (%s, %s, %s, %s, %s, NOW())
        ON CONFLICT (image_id) DO UPDATE
            SET status = EXCLUDED.status,
                error = EXCLUDED.error,
                pipeline_version = EXCLUDED.pipeline_version,
                worker_name = EXCLUDED.worker_name,
                processed_at = NOW()
        """,
        (image_id, status, (error or "")[:1000], pipeline_version, worker_name),
    )
