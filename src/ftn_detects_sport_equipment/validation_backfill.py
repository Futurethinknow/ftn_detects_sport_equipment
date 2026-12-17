"""Colour validation as a separate backfill worker (``--mode validate``).

Bulk detection workers run with ``SPORT_EQUIPMENT_COLOR_VALIDATION=false`` and leave
``detections.sport_equipment_items.color_validation_status`` NULL. This worker claims
those items with a lease (``color_validation_claimed_by/at``, sql/003), rebuilds
the notebook's colour columns from ``sport_equipment_colors``, downloads the cutout from
S3, runs the section-20 validation through the Qwen endpoint and writes the
result back: validation columns on the item, and the item's swatch rows
replaced with kept / removed flags and renormalised proportions. Each claim
counts in ``color_validation_attempts``; after SPORT_EQUIPMENT_MAX_ATTEMPTS failures the
item gets ``color_validation_status = 'failed'`` and is no longer claimed.

It needs no GPU model — only the Qwen endpoint, S3 and the database — so it can
run next to the detection worker and overlap with it.
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from psycopg2.extensions import cursor as Cursor

import pandas as pd

from . import db, s3
from .color.matching import ColorMatcher
from .config import SportEquipmentConfig
from .persistence import _COLOR_COLUMNS, _values, as_float, as_int, as_text, build_color_rows, enrich_color_row
from .worker import lease_heartbeat

logger = logging.getLogger(__name__)


def default_worker_name() -> str:
    return f"odv-{socket.gethostname()}"


# ── Claims ───────────────────────────────────────────────────────────────────

def claim_items(cfg: SportEquipmentConfig, batch_size: int, worker_name: str) -> List[Dict]:
    """Lease up to ``batch_size`` items with extracted colours and no validation yet."""
    with db.get_connection() as conn:
        cur = conn.cursor()
        # Items whose last claim expired at the cap (worker crashed) never reach fail_items; mark them here.
        cur.execute(
            """
            UPDATE detections.sport_equipment_items
            SET color_validation_status = 'failed',
                color_validation_error = 'gave up after ' || %s || ' attempts: worker lost the claim',
                color_validation_claimed_by = NULL, color_validation_claimed_at = NULL
            WHERE color_validation_status IS NULL
              AND color_validation_attempts >= %s
              AND (color_validation_claimed_at IS NULL
                   OR color_validation_claimed_at < NOW() - (%s::text || ' minutes')::interval)
            """,
            (cfg.max_attempts, cfg.max_attempts, cfg.claim_timeout_minutes),
        )
        cur.execute(
            """
            WITH to_claim AS (
                SELECT id FROM detections.sport_equipment_items
                WHERE color_extraction_status = 'SUCCESS'
                  AND color_validation_status IS NULL
                  AND crop_s3_key IS NOT NULL
                  AND color_validation_attempts < %s
                  AND (color_validation_claimed_at IS NULL
                       OR color_validation_claimed_at < NOW() - (%s::text || ' minutes')::interval)
                ORDER BY color_validation_attempts, id
                LIMIT %s
                FOR UPDATE SKIP LOCKED
            )
            UPDATE detections.sport_equipment_items it
            SET color_validation_claimed_by = %s, color_validation_claimed_at = NOW(),
                color_validation_attempts = it.color_validation_attempts + 1
            FROM to_claim
            WHERE it.id = to_claim.id
            RETURNING it.id, it.image_id, it.object_number, it.item_name, it.qwen_label, it.crop_s3_key,
                      it.color_is_glossy, it.color_routing_used, it.mask_s3_key, it.color_reference_s3_key,
                      it.qwen_optical_type, it.qwen_material_tint, it.qwen_background_visible_through,
                      it.qwen_material, it.qwen_material_type, it.qwen_color, it.qwen_color_type
            """,
            (cfg.max_attempts, cfg.claim_timeout_minutes, batch_size, worker_name),
        )
        items = [
            {
                "id": r[0], "image_id": r[1], "object_number": r[2], "item_name": r[3], "qwen_label": r[4],
                "crop_s3_key": r[5], "color_is_glossy": r[6], "color_routing_used": r[7],
                "mask_s3_key": r[8], "color_reference_s3_key": r[9],
                "qwen_optical_type": r[10], "qwen_material_tint": r[11], "qwen_background_visible_through": r[12],
                "qwen_material": r[13], "qwen_material_type": r[14], "qwen_color": r[15], "qwen_color_type": r[16],
            }
            for r in cur.fetchall()
        ]
        if items:
            source_ids = list({item["image_id"] for item in items if item["color_reference_s3_key"]})
            sources = {}
            if source_ids:
                cur.execute(f"SELECT id, save_image FROM {cfg.source_table} WHERE id = ANY(%s)", (source_ids,))
                sources = dict(cur.fetchall())
            cur.execute(
                """
                SELECT detection_id, swatch_index, hex_code, hex_raw, color_name, result_type, gate_used,
                       proportion, lab_l, lab_a, lab_b, lch_c, lch_h, identity_hex
                FROM detections.sport_equipment_colors
                WHERE detection_id = ANY(%s) AND NOT removed
                ORDER BY detection_id, swatch_index
                """,
                ([i["id"] for i in items],),
            )
            by_item: Dict[int, List] = {}
            for r in cur.fetchall():
                by_item.setdefault(r[0], []).append(r)
            for item in items:
                item["swatches"] = by_item.get(item["id"], [])
                item["save_image"] = sources.get(item["image_id"])
        cur.close()
    return items


_RENEW_ITEM_LEASES = (
    "UPDATE detections.sport_equipment_items SET color_validation_claimed_at = NOW() "
    "WHERE id = ANY(%s) AND color_validation_claimed_by = %s"
)


def release_items(item_ids: List[int], worker_name: str) -> None:
    if not item_ids:
        return
    with db.get_cursor() as cur:
        cur.execute(
            """
            UPDATE detections.sport_equipment_items
            SET color_validation_claimed_by = NULL, color_validation_claimed_at = NULL
            WHERE id = ANY(%s) AND color_validation_claimed_by = %s
            """,
            (list(item_ids), worker_name),
        )


def fail_items(cfg: SportEquipmentConfig, failures: Dict[int, str], worker_name: str) -> int:
    """Release failed items for retry; mark those out of attempts as failed. Returns the number given up."""
    if not failures:
        return 0
    with db.get_cursor() as cur:
        cur.execute(
            """
            SELECT id FROM detections.sport_equipment_items
            WHERE id = ANY(%s) AND color_validation_claimed_by = %s AND color_validation_attempts >= %s
            """,
            (list(failures), worker_name, cfg.max_attempts),
        )
        exhausted = [row[0] for row in cur.fetchall()]
        for item_id in exhausted:
            cur.execute(
                """
                UPDATE detections.sport_equipment_items
                SET color_validation_status = 'failed', color_validation_error = %s,
                    color_validation_claimed_by = NULL, color_validation_claimed_at = NULL
                WHERE id = %s
                """,
                (f"gave up after {cfg.max_attempts} attempts: {failures[item_id]}"[:1000], item_id),
            )
        if exhausted:
            logger.error("Gave up validating %d items after %d attempts: %s", len(exhausted), cfg.max_attempts, exhausted[:10])
    release_items([item_id for item_id in failures if item_id not in exhausted], worker_name)
    return len(exhausted)


def pending_count(max_attempts: int) -> int:
    with db.get_cursor() as cur:
        cur.execute(
            """
            SELECT count(*) FROM detections.sport_equipment_items
            WHERE color_extraction_status = 'SUCCESS' AND color_validation_status IS NULL AND crop_s3_key IS NOT NULL
              AND color_validation_attempts < %s
            """,
            (max_attempts,),
        )
        return cur.fetchone()[0]


# ── Row reconstruction ───────────────────────────────────────────────────────

def item_to_sport_equipment_row(item: Dict, cutout_path: Optional[Path]) -> Dict:
    """Rebuild the notebook ``sport_equipment_df`` columns the validation stage reads."""
    results, lab_lch = [], []
    for (_, swatch_index, hex_code, hex_raw, name, result_type, gate, proportion, l, a, b, c, h, *identity) in item["swatches"]:
        entry = {
            "type": result_type or "true_color",
            "name": name or "True Color",
            "gate": gate or "True Color",
            "hex_raw": hex_raw or hex_code,
            "hex_final": hex_code,
            "proportion": float(proportion or 0.0),
        }
        if identity and identity[0]:
            entry["identity_hex"] = identity[0]
        results.append(entry)
        lab_lch.append(
            {
                "lab": [as_float(l), as_float(a), as_float(b)],
                "lch": [as_float(l), as_float(c), as_float(h)],
                "hex_raw": entry["hex_raw"],
                "hex_final": hex_code,
                "proportion": entry["proportion"],
                "name": entry["name"],
                "gate": entry["gate"],
                "result_type": entry["type"],
            }
        )
    return {
        "item_id": item["id"],
        "image_id": item["image_id"],
        "object_number": item["object_number"],
        "item_name": item["item_name"],
        "qwen_label": item.get("qwen_label") or "unknown",
        **{name: item.get(name) for name in (
            "qwen_optical_type", "qwen_material_tint", "qwen_background_visible_through",
            "qwen_material", "qwen_material_type", "qwen_color", "qwen_color_type",
        )},
        "glossy_state": item.get("color_is_glossy"),
        "routing_reason": item.get("color_routing_used"),
        "cutout_path": str(cutout_path) if cutout_path else "",
        "extracted_color_results": json.dumps(results),
        "extracted_raw_hexes": json.dumps([r["hex_raw"] for r in results]),
        "extracted_hex_colors": json.dumps([r["hex_final"] for r in results]),
        "extracted_color_names": json.dumps([r["name"] for r in results]),
        "extracted_color_result_types": json.dumps([r["type"] for r in results]),
        "extracted_proportions": json.dumps([r["proportion"] for r in results]),
        "extracted_lab_lch": json.dumps(lab_lch),
        "dominant_color_result_type": results[0]["type"] if results else "",
    }


# ── Persistence ──────────────────────────────────────────────────────────────

def save_validation(cursor: Cursor, row: pd.Series, evidence_s3_key: Optional[str]) -> int:
    """Write one validated row back: item columns + replaced swatch rows. Returns swatch count."""
    item_id = int(row["item_id"])
    decisions = as_text(row.get("qwen_color_validation_decisions"))
    cursor.execute(
        """
        UPDATE detections.sport_equipment_items SET
            color_validation_status = %s,
            color_validation_error = %s,
            color_validation_reasoning = %s,
            color_validation_decisions = %s::jsonb,
            color_validation_kept_count = %s,
            color_validation_removed_count = %s,
            color_validation_raw_response = %s,
            color_validation_evidence_s3_key = %s,
            color_dominant_type = CASE WHEN %s THEN NULL ELSE COALESCE(%s, color_dominant_type) END,
            color_validation_claimed_by = NULL,
            color_validation_claimed_at = NULL
        WHERE id = %s
        """,
        (
            as_text(row.get("qwen_color_validation_status")) or "qwen_error",
            as_text(row.get("qwen_color_validation_error")),
            as_text(row.get("qwen_color_validation_reasoning")),
            decisions if decisions and decisions.startswith("[") else None,
            as_int(row.get("qwen_color_validation_kept_count")),
            as_int(row.get("qwen_color_validation_removed_count")),
            as_text(row.get("qwen_color_validation_raw_response")),
            evidence_s3_key,
            row.get("qwen_color_validation_status") == "ok" and as_int(row.get("qwen_color_validation_kept_count")) == 0,
            as_text(row.get("dominant_color_result_type")),
            item_id,
        ),
    )
    swatches = build_color_rows(row)
    if not swatches:
        return 0
    matcher = ColorMatcher.load(cursor)
    cursor.execute("DELETE FROM detections.sport_equipment_colors WHERE detection_id = %s", (item_id,))
    for swatch in swatches:
        swatch["detection_id"] = item_id
        cursor.execute(
            f"INSERT INTO detections.sport_equipment_colors ({', '.join(_COLOR_COLUMNS)}) VALUES ({', '.join(['%s'] * len(_COLOR_COLUMNS))})",
            _values(enrich_color_row(swatch, matcher), _COLOR_COLUMNS),
        )
    return len(swatches)


# ── Worker ───────────────────────────────────────────────────────────────────

class ValidationBackfill:
    def __init__(self, cfg: SportEquipmentConfig, worker_name: str):
        self.cfg = cfg
        self.worker_name = worker_name
        self._qwen = None

    def _load_qwen(self):
        if self._qwen is None:
            from .qwen import QwenVL

            self._qwen = QwenVL(self.cfg).load()
        return self._qwen

    def process_batch(self, items: List[Dict]) -> Dict:
        from .color_validation import process_colors_with_qwen

        # failed_ids maps item id → error text, used for retries and the final failed status.
        result = {"ok": 0, "failed_ids": {}, "swatches": 0}
        work_dir = Path(tempfile.mkdtemp(prefix=f"{self.worker_name}_", dir=self.cfg.output_root / "validation"))
        rows: List[Dict] = []
        original_paths: Dict[int, Path] = {}
        for item in items:
            try:
                local = work_dir / f"{item['image_id']}__r{item['object_number']:04d}_cutout.png"
                s3.get_client(self.cfg).download_file(self.cfg.s3_output_bucket, item["crop_s3_key"], str(local))
                row = item_to_sport_equipment_row(item, local)
                if item["color_reference_s3_key"]:
                    if not item["save_image"] or not item["mask_s3_key"]:
                        raise ValueError("Original image and mask are required for color validation")
                    image_id = item["image_id"]
                    if image_id not in original_paths:
                        original_paths[image_id] = s3.download_source_image(self.cfg, item["save_image"], work_dir / f"{image_id}_source")
                    source_path = original_paths[image_id]
                    mask_path = local.with_name(f"{local.stem}_mask.png")
                    reference_path = local.with_name(f"{local.stem}_reference.png")
                    client = s3.get_client(self.cfg)
                    client.download_file(self.cfg.s3_output_bucket, item["mask_s3_key"], str(mask_path))
                    client.download_file(self.cfg.s3_output_bucket, item["color_reference_s3_key"], str(reference_path))
                    row.update(image_path=str(source_path), mask_path=str(mask_path), color_reference_path=str(reference_path))
                rows.append(row)
            except Exception as error:
                logger.warning("Item %s: cutout download failed (%s); releasing", item["id"], error)
                result["failed_ids"][item["id"]] = f"cutout download: {error}"

        if not rows:
            shutil.rmtree(work_dir, ignore_errors=True)
            return result

        groups = {False: [], True: []}
        for row in rows:
            groups[bool(row.get("color_reference_path"))].append(row)
        validated = []
        for has_reference, group in groups.items():
            if not group:
                continue
            options = {}
            if has_reference:
                options["source_pixel_limits"] = (self.cfg.qwen_cutout_min_size ** 2, self.cfg.qwen_cutout_max_size ** 2)
            try:
                validated.append(process_colors_with_qwen(
                    pd.DataFrame(group), self._load_qwen(), csv_path=None, batch_size=self.cfg.qwen_batch_size,
                    max_new_tokens=self.cfg.qwen_color_validation_max_new_tokens, evidence_dir=work_dir / "evidence", **options,
                ))
            except Exception as error:
                logger.exception("Validation batch failed; releasing %d items", len(group))
                result["failed_ids"].update(dict.fromkeys((int(r["item_id"]) for r in group), f"validation: {error}"))
        df = pd.concat(validated, ignore_index=True) if validated else pd.DataFrame()

        for _, row in df.iterrows():
            item_id = int(row["item_id"])
            try:
                if row.get("qwen_color_validation_status") in {"qwen_error", "incomplete_response", "preparation_error", "missing_cutout"}:
                    raise RuntimeError(str(row.get("qwen_color_validation_error") or "SportEquipment color validation failed"))
                evidence_key = None
                evidence_path = as_text(row.get("qwen_color_validation_evidence_path"))
                if self.cfg.save_evidence and evidence_path and Path(evidence_path).is_file():
                    evidence_key = s3.upload_file(
                        self.cfg, evidence_path,
                        s3.asset_key(self.cfg, int(row["image_id"]), Path(evidence_path).name, "evidence"),
                    )
                with db.get_cursor() as cur:
                    result["swatches"] += save_validation(cur, row, evidence_key)
                result["ok"] += 1
            except Exception as error:
                logger.exception("Item %s: persisting validation failed; releasing", item_id)
                result["failed_ids"][item_id] = str(error)

        shutil.rmtree(work_dir, ignore_errors=True)
        return result


def run_validation_worker(cfg: SportEquipmentConfig, worker_name: str, batch_size: int, continuous: bool = False) -> None:
    errors = [e for e in cfg.validate_worker() if "SAM3" not in e]
    if errors:
        raise SystemExit("Configuration errors: " + "; ".join(errors))
    db.configure(cfg.database_url)
    (cfg.output_root / "validation").mkdir(parents=True, exist_ok=True)

    logger.info("Starting colour validation worker %s (batch %d, continuous=%s); pending items: %d",
                worker_name, batch_size, continuous, pending_count(cfg.max_attempts))
    backfill = ValidationBackfill(cfg, worker_name)
    stats = {"batches": 0, "ok": 0, "failed": 0, "swatches": 0, "gave_up": 0}
    consecutive_errors = 0
    claimed: set = set()

    while True:
        try:
            items = claim_items(cfg, batch_size, worker_name)
            if not items:
                logger.info("No items pending validation.")
                if not continuous:
                    break
                time.sleep(cfg.queue_empty_sleep_seconds)
                continue
            claimed.update(i["id"] for i in items)

            with lease_heartbeat(cfg, [i["id"] for i in items], worker_name, _RENEW_ITEM_LEASES):
                result = backfill.process_batch(items)
            stats["gave_up"] += fail_items(cfg, result["failed_ids"], worker_name)
            claimed.clear()
            stats["batches"] += 1
            stats["ok"] += result["ok"]
            stats["failed"] += len(result["failed_ids"])
            stats["swatches"] += result["swatches"]
            logger.info(
                "Validation batch done: %d ok, %d failed, %d swatch rows",
                result["ok"], len(result["failed_ids"]), result["swatches"],
            )
            consecutive_errors = 0
        except KeyboardInterrupt:
            logger.info("Validation worker interrupted")
            break
        except Exception as error:
            consecutive_errors += 1
            logger.error("Validation worker loop error (consecutive=%d): %s", consecutive_errors, error, exc_info=True)
            if claimed:
                try:
                    release_items(list(claimed), worker_name)
                finally:
                    claimed.clear()
            if not continuous:
                raise
            time.sleep(min(300, 10 * (2 ** min(consecutive_errors - 1, 5))))

    if claimed:
        release_items(list(claimed), worker_name)
    logger.info("Validation worker stopped: %s (%s)", stats, datetime.now().strftime("%H:%M:%S"))
    db.close_pool()
