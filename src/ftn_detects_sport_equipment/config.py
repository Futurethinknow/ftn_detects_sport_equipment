"""Runtime configuration for the sport equipment pipeline.

Values come from (lowest to highest priority): the defaults below, a ``.env``
file in the project root, real environment variables with the ``SPORT_EQUIPMENT_``
prefix, and finally explicit CLI flags applied through :meth:`SportEquipmentConfig.with_overrides`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def _env(name: str, default: str | int | float = "") -> str:
    return os.getenv(f"SPORT_EQUIPMENT_{name}", str(default))


def _bool(name: str, default: bool = False) -> bool:
    return _env(name, "true" if default else "false").strip().lower() in {"1", "true", "yes", "y"}


def _optional_int(name: str) -> Optional[int]:
    value = _env(name).strip()
    return int(value) if value else None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}

SPORT_EQUIPMENT_GROUPS = ["sport equipment"]

ITEM_COLUMNS = [
    "sport_equipment_group", "image_name", "image_path", "object_id", "object_number", "item_name", "simple_name",
    "sport_equipment_group_confidence", "item_confidence", "sam_status", "sam_duplicate_of", "sam_score", "sam_instance_count",
    "sam_boxes_xyxy_px", "sam_mask_x1_px", "sam_mask_y1_px", "sam_mask_x2_px", "sam_mask_y2_px",
    "mask_area_pixels", "mask_area_ratio", "mask_path", "cutout_path", "overlay_path",
]

IMAGE_COLUMNS = ["image_name", "image_path", "status", "objects_detected", "qwen_detection_raw", "qwen_detection_error", "sam_objects_segmented", "sam_duplicates_removed"]

@dataclass(frozen=True)
class SportEquipmentConfig:
    # ── Paths ────────────────────────────────────────────────────────────────
    input_dir: Path = field(default_factory=lambda: Path(_env("INPUT_DIR", "./data/input_images")))
    output_root: Path = field(default_factory=lambda: Path(_env("OUTPUT_DIR", "./data/output")))

    # ── Qwen3-VL ─────────────────────────────────────────────────────────────
    max_images: int | None = field(default_factory=lambda: _optional_int("MAX_IMAGES"))
    reset_output: bool = field(default_factory=lambda: _bool("RESET_OUTPUT", True))
    qwen_model_id: str = field(default_factory=lambda: _env("QWEN_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct"))
    qwen_batch_size: int = field(default_factory=lambda: int(_env("QWEN_BATCH_SIZE", 8)))
    qwen_detection_max_new_tokens: int = field(default_factory=lambda: int(_env("QWEN_DETECTION_MAX_NEW_TOKENS", 1536)))
    qwen_sport_equipment_max_new_tokens: int = field(default_factory=lambda: int(_env("QWEN_SPORT_EQUIPMENT_MAX_NEW_TOKENS", 512)))
    qwen_color_validation_max_new_tokens: int = field(default_factory=lambda: int(_env("QWEN_COLOR_VALIDATION_MAX_NEW_TOKENS", 512)))
    qwen_color_validation_reasons: bool = field(default_factory=lambda: _bool("QWEN_COLOR_VALIDATION_REASONS", True))
    qwen_cutout_min_size: int = field(default_factory=lambda: int(_env("QWEN_CUTOUT_MIN_SIZE", 224)))
    qwen_cutout_max_size: int = field(default_factory=lambda: int(_env("QWEN_CUTOUT_MAX_SIZE", 448)))
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    # "local" loads the HF model in-process; "openai" calls an OpenAI-compatible
    # server (vLLM) that already serves it, e.g. http://127.0.0.1:8000/v1 on wintour.
    qwen_backend: str = field(default_factory=lambda: _env("QWEN_BACKEND", "local").strip().lower())
    qwen_api_base: str = field(default_factory=lambda: _env("QWEN_API_BASE"))
    qwen_api_key: str = field(default_factory=lambda: _env("QWEN_API_KEY"))
    qwen_served_model: str = field(default_factory=lambda: _env("QWEN_SERVED_MODEL", "qwen3-vl-8b-instruct"))
    qwen_api_concurrency: int = field(default_factory=lambda: int(_env("QWEN_API_CONCURRENCY", 8)))
    qwen_api_timeout: float = field(default_factory=lambda: float(_env("QWEN_API_TIMEOUT", 300)))

    # ── SAM3 ─────────────────────────────────────────────────────────────────
    sam3_repo: Path = field(default_factory=lambda: Path(_env("SAM3_REPO", "./third_party/sam3")))
    sam3_checkpoint: Path = field(default_factory=lambda: Path(_env("SAM3_CHECKPOINT", "./models/sam3/sam3.pt")))
    sam3_confidence_threshold: float = field(default_factory=lambda: float(_env("SAM3_CONFIDENCE_THRESHOLD", 0.40)))
    sam3_mask_iou_threshold: float = field(default_factory=lambda: float(_env("SAM3_MASK_IOU_THRESHOLD", 0.80)))
    sam3_skip_random_init: bool = field(default_factory=lambda: _bool("SAM3_SKIP_RANDOM_INIT", True))

    # ── Device ───────────────────────────────────────────────────────────────
    # "auto" → cuda if available else cpu
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))

    # ── Stage toggles ────────────────────────────────────────────────────────
    run_color_extraction: bool = field(default_factory=lambda: _bool("COLOR_EXTRACTION", False))
    run_color_validation: bool = field(default_factory=lambda: _bool("COLOR_VALIDATION", False))
    # qwen: Qwen checks every swatch; hybrid: CPU color check decides what it is sure about, Qwen the rest; model: CPU only
    color_validator: str = field(default_factory=lambda: _env("COLOR_VALIDATOR", "qwen"))
    color_check_model: str = field(default_factory=lambda: _env("COLOR_CHECK_MODEL", ""))
    write_reports: bool = field(default_factory=lambda: _bool("WRITE_REPORTS", True))

    # ── Database sink (worker mode) ──────────────────────────────────────────
    # Not prefixed: shared with the other FTN pipelines' .env files.
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    # Source table or view must be schema-qualified and expose id and save_image.
    source_table: str = field(default_factory=lambda: _env("SOURCE_TABLE"))
    aws_access_key_id: str = field(default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID", ""))
    aws_secret_access_key: str = field(default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY", ""))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-2"))
    # Bucket containing the sport equipment source image keys.
    s3_source_bucket: str = field(default_factory=lambda: _env("S3_SOURCE_BUCKET"))
    s3_output_bucket: str = field(default_factory=lambda: _env("S3_OUTPUT_BUCKET", os.getenv("S3_BUCKET_NAME", "")))
    s3_output_prefix: str = field(default_factory=lambda: _env("S3_OUTPUT_PREFIX", "datasets/detects_sport_equipment"))
    save_crops: bool = field(default_factory=lambda: _bool("SAVE_CROPS", True))
    save_masks: bool = field(default_factory=lambda: _bool("SAVE_MASKS", False))
    save_overlays: bool = field(default_factory=lambda: _bool("SAVE_OVERLAYS", False))
    save_evidence: bool = field(default_factory=lambda: _bool("SAVE_EVIDENCE", True))
    s3_upload_concurrency: int = field(default_factory=lambda: int(_env("S3_UPLOAD_CONCURRENCY", 8)))
    pipeline_version: str = field(default_factory=lambda: _env("PIPELINE_VERSION", "qwen-sport-equipment-v1"))
    keep_batch_files: bool = field(default_factory=lambda: _bool("KEEP_BATCH_FILES", False))
    worker_batch_size: int = field(default_factory=lambda: int(_env("WORKER_BATCH_SIZE", 8)))
    claim_timeout_minutes: int = field(default_factory=lambda: int(_env("CLAIM_TIMEOUT_MINUTES", 240)))
    # Claims per image (or per item in the validation backfill) before it is recorded as failed.
    max_attempts: int = field(default_factory=lambda: int(_env("MAX_ATTEMPTS", 3)))
    stale_claim_recovery_interval_minutes: int = field(default_factory=lambda: int(_env("STALE_CLAIM_RECOVERY_INTERVAL_MINUTES", 5)))
    queue_empty_sleep_seconds: int = field(default_factory=lambda: int(_env("QUEUE_EMPTY_SLEEP_SECONDS", 60)))

    def __post_init__(self) -> None:
        for name in ("qwen_batch_size", "qwen_api_concurrency", "s3_upload_concurrency", "worker_batch_size", "qwen_detection_max_new_tokens", "qwen_sport_equipment_max_new_tokens", "max_attempts"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_images is not None and self.max_images <= 0:
           raise ValueError("max_images must be positive")
        if not 0 < self.qwen_cutout_min_size <= self.qwen_cutout_max_size:
            raise ValueError("Invalid Qwen cutout size range")
        if not 0 <= self.sam3_confidence_threshold <= 1 or not 0 <= self.sam3_mask_iou_threshold <= 1:
            raise ValueError("SAM3 thresholds must be between 0 and 1")
        if self.source_table and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*", self.source_table):
            raise ValueError("SPORT_EQUIPMENT_SOURCE_TABLE must be schema.table")

    @property
    def cutout_dir(self) -> Path: return self.output_root / "masked_cutouts"
    @property
    def mask_dir(self) -> Path: return self.output_root / "masks"
    @property
    def overlay_dir(self) -> Path: return self.output_root / "annotated_images"
    @property
    def report_dir(self) -> Path: return self.output_root / "reports"
    @property
    def evidence_dir(self) -> Path: return self.output_root / "qwen_color_validation_evidence"
    @property
    def object_detections_csv(self) -> Path: return self.output_root / "object_detections.csv"
    @property
    def sam3_results_csv(self) -> Path: return self.output_root / "sam3_item_results.csv"
    @property
    def image_results_csv(self) -> Path: return self.output_root / "image_results.csv"
    @property
    def sport_equipment_items_csv(self) -> Path: return self.output_root / "sport_equipment_items.csv"
    @property
    def final_results_csv(self) -> Path: return self.output_root / "final_results.csv"
    @property
    def output_dirs(self) -> tuple[Path, ...]: return self.output_root, self.cutout_dir, self.mask_dir, self.overlay_dir

    def resolved_device(self) -> str:
        if self.device != "auto": return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def with_overrides(self, **overrides: Any) -> "SportEquipmentConfig":
        values = {key: value for key, value in overrides.items() if value is not None}
        for key in ("input_dir", "output_root", "sam3_repo", "sam3_checkpoint"):
            if key in values: values[key] = Path(values[key])
        return replace(self, **values)

    def describe(self) -> str:
        fields = ("input_dir", "output_root", "qwen_backend", "qwen_model_id", "qwen_batch_size", "sam3_checkpoint", "source_table", "s3_source_bucket", "s3_output_prefix", "pipeline_version")
        return "\n".join(f"{key} = {getattr(self, key)}" for key in fields)

    def validate_worker(self) -> list[str]:
        errors = [f"{name} is required" for name, value in (("DATABASE_URL", self.database_url), ("SPORT_EQUIPMENT_SOURCE_TABLE", self.source_table), ("SPORT_EQUIPMENT_S3_SOURCE_BUCKET", self.s3_source_bucket)) if not value]
        if (self.save_crops or self.save_masks or self.save_overlays or self.save_evidence) and not self.s3_output_bucket:
            errors.append("SPORT_EQUIPMENT_S3_OUTPUT_BUCKET is required when saving assets")
        if self.color_validator not in {"qwen", "hybrid", "model"}:
            errors.append("SPORT_EQUIPMENT_COLOR_VALIDATOR must be qwen, hybrid or model")
        elif self.color_validator != "qwen" and not Path(self.color_check_model).is_file():
            errors.append("SPORT_EQUIPMENT_COLOR_CHECK_MODEL must point to a trained model when SPORT_EQUIPMENT_COLOR_VALIDATOR is not qwen")
        return errors
