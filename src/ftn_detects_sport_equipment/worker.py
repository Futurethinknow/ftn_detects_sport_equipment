"""SportEquipment source-image queue and continuous worker.

Rows in detections.sport_equipment_work_queue are leases claimed with FOR UPDATE SKIP
LOCKED. A worker downloads source images, runs thesport equipment stages with shared
models and persists each image in its own transaction. Unusable source images
are recorded in detections.sport_equipment_processed with status image_error. Every
claim counts as an attempt; an image that fails SPORT_EQUIPMENT_MAX_ATTEMPTS times is
recorded with status failed instead of being retried forever.
"""

from __future__ import annotations

import logging
import shutil
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .qwen import QwenVL
    from .sam3_segmentation import Sam3Runner

import pandas as pd

from . import db, s3
from .config import SportEquipmentConfig
from .persistence import (
    AssetKeys,
    mark_processed_error,
    save_image_results,
)
from .color.matching import ColorMatcher
from .pipeline import SportEquipmentPipeline
from .sam3_segmentation import release_cuda_memory

logger = logging.getLogger(__name__)

_ADVISORY_LOCK_STALE_CLAIMS = 785_240_102


def default_worker_name() -> str:
    return f"od2-{socket.gethostname()}"


# ── Queue ────────────────────────────────────────────────────────────────────

def populate_work_queue(
    cfg: SportEquipmentConfig,
    limit: Optional[int] = None,
    image_ids: Optional[List[int]] = None,
) -> int:
    """Enqueuesport equipment source rows that have not been processed."""
    if not cfg.source_table:
        raise ValueError("SPORT_EQUIPMENT_SOURCE_TABLE is required for queue mode")
    db.configure(cfg.database_url)
    filters = ["i.save_image IS NOT NULL", "btrim(i.save_image) <> ''"]
    params: list = []

    if image_ids:
        filters.append("i.id = ANY(%s)")
        params.append(list(image_ids))

    limit_sql = ""
    if limit:
        limit_sql = "LIMIT %s"
        params.append(int(limit))

    query = f"""
    WITH filtered AS MATERIALIZED (
        SELECT i.id
        FROM {cfg.source_table} i
        WHERE {" AND ".join(filters)}
    ),
    candidates AS (
        SELECT f.id
        FROM filtered f
        WHERE NOT EXISTS (SELECT 1 FROM detections.sport_equipment_processed p WHERE p.image_id = f.id)
          AND NOT EXISTS (SELECT 1 FROM detections.sport_equipment_work_queue q WHERE q.image_id = f.id)
        ORDER BY f.id
        {limit_sql}
    )
    INSERT INTO detections.sport_equipment_work_queue (image_id, enqueued_at)
    SELECT id, NOW() FROM candidates
    ON CONFLICT DO NOTHING
    """

    with db.get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SET LOCAL lock_timeout = '15s'")
        cur.execute(query, params)
        enqueued = cur.rowcount
        cur.close()

    logger.info(
        "Queued %dsport equipment images from %s", enqueued, cfg.source_table,
    )
    return enqueued


def queue_stats(cfg: SportEquipmentConfig) -> Dict[str, int]:
    db.configure(cfg.database_url)
    with db.get_cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*)                                   AS total,
                COUNT(*) FILTER (WHERE claimed_by IS NULL) AS unclaimed,
                COUNT(*) FILTER (WHERE claimed_by IS NOT NULL) AS claimed,
                (SELECT COUNT(*) FROM detections.sport_equipment_processed) AS processed,
                (SELECT COUNT(*) FROM detections.sport_equipment_processed WHERE status <> 'ok') AS processed_errors
            FROM detections.sport_equipment_work_queue
            """
        )
        row = cur.fetchone()
    keys = ["total", "unclaimed", "claimed", "processed", "processed_errors"]
    return dict(zip(keys, row))


def recover_stale_claims(cfg: SportEquipmentConfig) -> tuple:
    """Release expired leases (once per fleet via an advisory lock)."""
    minutes = cfg.claim_timeout_minutes
    if minutes <= 0:
        return 0, 0
    with db.get_connection() as conn:
        cur = conn.cursor()
        # Transaction-scoped lock: released automatically on commit or rollback, so a
        # failed statement can never leave it held on a pooled connection.
        cur.execute("SELECT pg_try_advisory_xact_lock(%s)", (_ADVISORY_LOCK_STALE_CLAIMS,))
        if not cur.fetchone()[0]:
            cur.close()
            return 0, 0
        stale = """
            wq.claimed_by IS NOT NULL
            AND (wq.claimed_at IS NULL OR wq.claimed_at < NOW() - (%s::text || ' minutes')::interval)
        """
        cur.execute(
            f"""
            DELETE FROM detections.sport_equipment_work_queue wq
            WHERE {stale}
              AND EXISTS (SELECT 1 FROM detections.sport_equipment_processed p WHERE p.image_id = wq.image_id)
            """,
            (minutes,),
        )
        removed = cur.rowcount
        cur.execute(
            f"""
            UPDATE detections.sport_equipment_work_queue wq
            SET claimed_by = NULL, claimed_at = NULL
            WHERE {stale}
              AND NOT EXISTS (SELECT 1 FROM detections.sport_equipment_processed p WHERE p.image_id = wq.image_id)
            """,
            (minutes,),
        )
        released = cur.rowcount
        # Images that crashed the worker on every attempt never reach fail_batch; record them here.
        cur.execute(
            """
            WITH exhausted AS (
                DELETE FROM detections.sport_equipment_work_queue
                WHERE claimed_by IS NULL AND attempts >= %s
                RETURNING image_id, last_error
            )
            INSERT INTO detections.sport_equipment_processed (image_id, status, error, pipeline_version, worker_name, processed_at)
            SELECT image_id, 'failed', left('gave up after ' || %s || ' attempts: ' || coalesce(last_error, 'worker lost the claim'), 1000),
                   %s, 'stale-recovery', NOW()
            FROM exhausted
            ON CONFLICT (image_id) DO NOTHING
            """,
            (cfg.max_attempts, cfg.max_attempts, cfg.pipeline_version),
        )
        if cur.rowcount:
            logger.error("Gave up on %d stranded images after %d attempts", cur.rowcount, cfg.max_attempts)
        cur.close()
    return removed, released


def claim_batch(cfg: SportEquipmentConfig, batch_size: int, worker_name: str) -> List[Dict]:
    """Claim up to ``batch_size`` unclaimed images and return their S3 keys."""
    with db.get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            WITH to_claim AS (
                SELECT image_id FROM detections.sport_equipment_work_queue
                WHERE claimed_by IS NULL AND attempts < %s
                ORDER BY attempts, enqueued_at, image_id
                LIMIT %s
                FOR UPDATE SKIP LOCKED
            )
            UPDATE detections.sport_equipment_work_queue wq
            SET claimed_by = %s, claimed_at = NOW(), attempts = wq.attempts + 1
            FROM to_claim
            WHERE wq.image_id = to_claim.image_id
            RETURNING wq.image_id
            """,
            (cfg.max_attempts, batch_size, worker_name),
        )
        claimed_ids = [row[0] for row in cur.fetchall()]
        if not claimed_ids:
            cur.close()
            return []

        cur.execute(
            f"SELECT id, save_image FROM {cfg.source_table} WHERE id = ANY(%s)",
            (claimed_ids,),
        )
        rows = cur.fetchall()
        found = {row[0]: row[1] for row in rows}

        images, unusable = [], []
        for image_id in claimed_ids:
            save_image = found.get(image_id)
            if save_image and str(save_image).strip():
                images.append({"image_id": image_id, "save_image": str(save_image).strip()})
            else:
                unusable.append(image_id)

        if unusable:
            for image_id in unusable:
                mark_processed_error(
                    cur, image_id=image_id, status="image_error",
                    error="missing save_image", pipeline_version=cfg.pipeline_version,
                    worker_name=worker_name,
                )
            cur.execute(
                "DELETE FROM detections.sport_equipment_work_queue WHERE image_id = ANY(%s)",
                (unusable,),
            )
            logger.error("Dropped %d images with no save_image: %s", len(unusable), unusable[:10])
        cur.close()
    return images


def release_batch(image_ids: List[int], worker_name: str) -> None:
    if not image_ids:
        return
    with db.get_cursor() as cur:
        cur.execute(
            """
            UPDATE detections.sport_equipment_work_queue
            SET claimed_by = NULL, claimed_at = NULL
            WHERE image_id = ANY(%s) AND claimed_by = %s
            """,
            (list(image_ids), worker_name),
        )


def fail_batch(cfg: SportEquipmentConfig, failures: Dict[int, str], worker_name: str) -> int:
    """Release failed images for retry; record those out of attempts as failed. Returns the number given up."""
    if not failures:
        return 0
    with db.get_cursor() as cur:
        cur.execute(
            """
            SELECT image_id, attempts FROM detections.sport_equipment_work_queue
            WHERE image_id = ANY(%s) AND claimed_by = %s
            """,
            (list(failures), worker_name),
        )
        exhausted = [image_id for image_id, attempts in cur.fetchall() if attempts >= cfg.max_attempts]
        for image_id in exhausted:
            mark_processed_error(
                cur, image_id=image_id, status="failed",
                error=f"gave up after {cfg.max_attempts} attempts: {failures[image_id]}",
                pipeline_version=cfg.pipeline_version, worker_name=worker_name,
            )
        if exhausted:
            cur.execute(
                "DELETE FROM detections.sport_equipment_work_queue WHERE image_id = ANY(%s) AND claimed_by = %s",
                (exhausted, worker_name),
            )
            logger.error("Gave up on %d images after %d attempts: %s", len(exhausted), cfg.max_attempts, exhausted[:10])
        for image_id, error in failures.items():
            if image_id in exhausted:
                continue
            cur.execute(
                """
                UPDATE detections.sport_equipment_work_queue
                SET claimed_by = NULL, claimed_at = NULL, last_error = %s
                WHERE image_id = %s AND claimed_by = %s
                """,
                ((error or "")[:1000], image_id, worker_name),
            )
    return len(exhausted)


_RENEW_QUEUE_LEASES = "UPDATE detections.sport_equipment_work_queue SET claimed_at = NOW() WHERE image_id = ANY(%s) AND claimed_by = %s"


@contextmanager
def lease_heartbeat(
    cfg: SportEquipmentConfig, image_ids: List[int], worker_name: str, renew_sql: str = _RENEW_QUEUE_LEASES,
) -> Iterator[None]:
    """Renew the batch's leases with one UPDATE per tick so an expired-lease sweep never
    hands a slow but live batch to another worker (ported from levent-v1 queue.heartbeat_batch).
    ``renew_sql`` takes (ids, worker_name); the validation backfill passes its own."""
    if not image_ids or cfg.claim_timeout_minutes <= 0:
        yield
        return
    stop = threading.Event()
    interval = max(1, cfg.claim_timeout_minutes * 60 // 3)

    def renew() -> None:
        while not stop.wait(interval):
            try:
                with db.get_cursor() as cur:
                    cur.execute(renew_sql, (list(image_ids), worker_name))
            except Exception:
                logger.exception("Lease renewal failed; queue writes still check claimed_by")

    thread = threading.Thread(target=renew, name=f"lease-{worker_name}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def remove_from_queue(image_ids: List[int], worker_name: str) -> None:
    if not image_ids:
        return
    with db.get_cursor() as cur:
        cur.execute(
            "DELETE FROM detections.sport_equipment_work_queue WHERE image_id = ANY(%s) AND claimed_by = %s",
            (list(image_ids), worker_name),
        )


# ── Batch processing ─────────────────────────────────────────────────────────

def _image_id_from_path(image_path: str | Path) -> int:
    return int(Path(str(image_path)).stem)


def _rows_for_image(df: Optional[pd.DataFrame], image_id: int) -> pd.DataFrame:
    if df is None or df.empty or "image_path" not in df.columns:
        return pd.DataFrame(columns=list(df.columns) if df is not None else [])
    mask = df["image_path"].astype(str).map(lambda p: _image_id_from_path(p) == image_id)
    return df[mask]


class BatchProcessor:
    """Runs the notebook stages on one claimed batch and persists the results."""

    def __init__(self, cfg: SportEquipmentConfig, worker_name: str) -> None:
        self.cfg = cfg
        self.worker_name = worker_name
        self.work_root = cfg.output_root / "batches"
        self._qwen = None
        self._sam3 = None

    # Models are loaded once and handed to every per-batch pipeline.
    def _models(self) -> tuple[QwenVL, Sam3Runner]:
        if self._qwen is None:
            from .qwen import QwenVL

            self._qwen = QwenVL(self.cfg).load()
        if self._sam3 is None:
            from .sam3_segmentation import Sam3Runner

            self._sam3 = Sam3Runner(self.cfg).load()
        return self._qwen, self._sam3

    def process_batch(self, images: List[Dict]) -> Dict:
        # failed_ids maps image_id → error text, used for retries and the final failed status.
        result = {"succeeded_ids": [], "failed_ids": {}, "image_error_ids": []}

        stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
        work_dir = self.work_root / f"{self.worker_name}_{stamp}"
        input_dir = work_dir / "input"
        output_dir = work_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)

        # 1. Download
        downloaded: Dict[int, Path] = {}
        for image in images:
            image_id = image["image_id"]
            try:
                downloaded[image_id] = s3.download_source_image(self.cfg, image["save_image"], input_dir / str(image_id))
            except Exception as error:
                if s3.is_permanent_image_error(error):
                    logger.error("Image %s unusable (%s); recording image_error", image_id, error)
                    with db.get_cursor() as cur:
                        mark_processed_error(
                            cur, image_id=image_id, status="image_error", error=str(error)[:500],
                            pipeline_version=self.cfg.pipeline_version, worker_name=self.worker_name,
                        )
                    result["image_error_ids"].append(image_id)
                else:
                    logger.warning("Image %s download failed transiently: %s", image_id, error)
                    result["failed_ids"][image_id] = f"download: {error}"

        if not downloaded:
            self._cleanup(work_dir)
            return result

        # 2. Run the notebook stages on the batch folder
        batch_cfg = self.cfg.with_overrides(
            input_dir=input_dir, output_root=output_dir, max_images=None,
            reset_output=True, write_reports=False,
        )
        
        try:
            qwen, sam3 = self._models()
            pipeline = SportEquipmentPipeline(batch_cfg, qwen=qwen, sam3=sam3)
            last_stage = "validate" if self.cfg.run_color_validation else "colors" if self.cfg.run_color_extraction else "attributes"
            state = pipeline.run(from_stage="detect", to_stage=last_stage)
        except Exception as error:
            logger.exception("Pipeline failed for batch %s; releasing %d images", work_dir.name, len(downloaded))
            result["failed_ids"].update(dict.fromkeys(downloaded, f"pipeline: {error}"))
            self._cleanup(work_dir)
            return result

        release_cuda_memory()

        # 3. Persist each image in its own transaction.
        color_matcher = None
        for image_id in downloaded:
            try:
                items = _rows_for_image(state.items_df, image_id)
                sport_equipment = _rows_for_image(state.sport_equipment_df, image_id)
                image_rows = _rows_for_image(state.image_df, image_id)
                image_row = image_rows.iloc[0].to_dict() if not image_rows.empty else {}

                if not image_row or image_row.get("status") not in {"ok", "no_sport_equipment_items"}:
                    raise RuntimeError(str(image_row.get("qwen_detection_error") or "Missing successfulsport equipment detection"))
                if not items.empty and items["sam_status"].fillna("").str.startswith(("error:", "image_error:", "save_error:")).any():
                    raise RuntimeError("SAM3sport equipment segmentation failed; retrying the image")
                if not sport_equipment.empty and not sport_equipment["qwen_status"].eq("ok").all():
                    raise RuntimeError("Qwensport equipment attributes failed; retrying the image")
                
                if (self.cfg.run_color_extraction or self.cfg.run_color_validation) and not sport_equipment.empty:
                    if sport_equipment["color_extraction_status"].fillna("").str.startswith(("FAILED_EXCEPTION:", "SKIPPED_NO_IMAGE")).any():
                        raise RuntimeError("SportEquipment color extraction failed; retrying the image")
                if self.cfg.run_color_validation and not sport_equipment.empty:
                    if sport_equipment["qwen_color_validation_status"].isin({"qwen_error", "incomplete_response", "preparation_error", "missing_cutout"}).any():
                        raise RuntimeError("Qwensport equipment color validation failed; retrying the image")

                asset_keys = self._upload_assets(image_id, items,sport_equipment)

                with db.get_cursor() as cur:
                    if color_matcher is None and not sport_equipment.empty and "extracted_color_results" in sport_equipment.columns:
                        color_matcher = ColorMatcher.load(cur)
                    save_image_results(
                        cur,
                        image_id=image_id,
                        items_df=items,
                        sport_equipment_df=sport_equipment,
                        image_row=image_row,
                        asset_keys=asset_keys,
                        pipeline_version=self.cfg.pipeline_version,
                        worker_name=self.worker_name,
                        color_matcher=color_matcher,
                    )
                result["succeeded_ids"].append(image_id)
            except Exception as error:
                logger.exception("Persisting image %s failed; releasing it", image_id)
                result["failed_ids"][image_id] = str(error)

        self._cleanup(work_dir)
        del state, pipeline
        release_cuda_memory()
        return result

    def _upload_assets(self, image_id: int, items: pd.DataFrame, sport_equipment: pd.DataFrame) -> AssetKeys:
        """Upload the image's files concurrently; one slow PNG no longer serialises the batch."""
        cfg = self.cfg
        keys = AssetKeys()
        if items.empty:
            return keys

        jobs = []  # (local_path, s3_key, target dict, object_number)
        references = {
            int(row["object_number"]): row["color_reference_path"]
            for _, row in sport_equipment.iterrows()
            if cfg.save_crops and pd.notna(row.get("color_reference_path")) and row["color_reference_path"]
        }

        def plan(local: Any, subfolder: str, into: Dict[int, str], object_number: int) -> None:
            local = str(local or "").strip()
            if not local or local.lower() == "nan":
                return
            jobs.append((local, s3.asset_key(cfg, image_id, Path(local).name, subfolder), into, object_number))

        for _, row in items.iterrows():
            if not str(row.get("sam_status", "")).startswith("ok:"):
                continue
            object_number = int(row["object_number"])
            if cfg.save_crops:
                plan(row.get("cutout_path"), "cutouts", keys.crops, object_number)
            if cfg.save_masks or object_number in references:
                plan(row.get("mask_path"), "masks", keys.masks, object_number)
            if object_number in references:
                plan(references[object_number], "color_references", keys.color_references, object_number)
            if cfg.save_overlays:
                plan(row.get("overlay_path"), "overlays", keys.overlays, object_number)

        if cfg.save_evidence and not sport_equipment.empty and "qwen_color_validation_evidence_path" in sport_equipment.columns:
            for _, row in sport_equipment.iterrows():
                plan(row.get("qwen_color_validation_evidence_path"), "evidence", keys.evidence, int(row["object_number"]))

        if not jobs:
            return keys

        def upload(job: tuple[str, str, Dict[int, str], int]) -> None:
            local, s3_key, into, object_number = job
            if s3.upload_file(cfg, local, s3_key):
                into[object_number] = s3_key

        with ThreadPoolExecutor(max_workers=min(cfg.s3_upload_concurrency, len(jobs))) as pool:
            list(pool.map(upload, jobs))  # exceptions propagate → image released for retry
        return keys

    def _cleanup(self, work_dir: Path) -> None:
        if self.cfg.keep_batch_files:
            logger.info("Keeping batch files at %s", work_dir)
            return
        shutil.rmtree(work_dir, ignore_errors=True)


# ── Worker loop ──────────────────────────────────────────────────────────────

def run_worker(cfg: SportEquipmentConfig, worker_name: str, batch_size: int, continuous: bool = False) -> None:
    errors = cfg.validate_worker()
    if errors:
        raise SystemExit("Configuration errors: " + "; ".join(errors))
    db.configure(cfg.database_url)

    logger.info("Starting ftn_detects_sport_equipment worker %s (batch %d, continuous=%s)", worker_name, batch_size, continuous)
    logger.info("Configuration:\n%s", cfg.describe())

    processor = BatchProcessor(cfg, worker_name)
    claimed: set = set()
    stats = {"batches": 0, "processed": 0, "failed": 0, "image_errors": 0, "gave_up": 0}
    recovery_interval = cfg.stale_claim_recovery_interval_minutes * 60
    next_recovery = 0.0
    consecutive_errors = 0

    while True:
        try:
            if time.monotonic() >= next_recovery:
                removed, released = recover_stale_claims(cfg)
                if removed or released:
                    logger.info("Recovered stale claims: %d removed, %d released", removed, released)
                next_recovery = time.monotonic() + recovery_interval

            images = claim_batch(cfg, batch_size, worker_name)
            if not images:
                logger.info("Queue empty.")
                if not continuous:
                    break
                time.sleep(cfg.queue_empty_sleep_seconds)
                consecutive_errors = 0
                continue
            claimed.update(image["image_id"] for image in images)

            with lease_heartbeat(cfg, [image["image_id"] for image in images], worker_name):
                result = processor.process_batch(images)
            stats["batches"] += 1
            stats["processed"] += len(result["succeeded_ids"])
            stats["failed"] += len(result["failed_ids"])
            stats["image_errors"] += len(result["image_error_ids"])
            logger.info(
                "Batch done: %d ok, %d failed, %d image errors",
                len(result["succeeded_ids"]), len(result["failed_ids"]), len(result["image_error_ids"]),
            )

            done = result["succeeded_ids"] + result["image_error_ids"]
            remove_from_queue(done, worker_name)
            stats["gave_up"] += fail_batch(cfg, result["failed_ids"], worker_name)
            claimed.difference_update(done)
            claimed.difference_update(result["failed_ids"])
            consecutive_errors = 0

        except KeyboardInterrupt:
            logger.info("Worker interrupted")
            break
        except Exception as error:
            consecutive_errors += 1
            logger.error("Worker loop error (consecutive=%d): %s", consecutive_errors, error, exc_info=True)
            if claimed:
                try:
                    release_batch(list(claimed), worker_name)
                finally:
                    claimed.clear()
            if not continuous:
                raise
            time.sleep(min(300, 10 * (2 ** min(consecutive_errors - 1, 5))))

    if claimed:
        release_batch(list(claimed), worker_name)
    logger.info("Worker stopped: %s", stats)
    db.close_pool()
