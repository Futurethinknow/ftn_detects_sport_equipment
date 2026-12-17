"""Command-line entry point: ``ftn_detects_sport_equipment --mode run|queue|worker|stats``."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .config import SportEquipmentConfig
from .pipeline import STAGES
from .utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ftn_detects_sport_equipment",
        description="Sport equipment image pipeline with Qwen detection and attributes, SAM3 cutouts, and optional color processing.",
    )
    parser.add_argument(
        "--mode",
        choices=["run", "queue", "worker", "validate", "stats"],
        default="run",
        help="run: local folder → CSVs (default); queue: enqueue sport equipment source rows; "
        "worker: claim from detections.sport_equipment_work_queue and write to the DB; "
        "validate: backfill Qwen colour validation on items the workers skipped; stats: queue counts",
    )

    local = parser.add_argument_group("run mode (local folder → CSVs)")
    local.add_argument("--input-dir", help="Folder of sport equipment images (recursively scanned)")
    local.add_argument("--output-dir", dest="output_root", help="Output folder for CSVs, cutouts and reports")
    local.add_argument("--max-images", type=int, help="Process only the first N images")
    local.add_argument("--no-reset", dest="reset_output", action="store_const", const=False,
                       help="Do not wipe the output folder before the detect stage")
    local.add_argument("--from-stage", choices=STAGES, default="detect", help="First stage to run (default: detect)")
    local.add_argument("--to-stage", choices=STAGES, help="Last stage (default: report); color stages are opt-in")
    local.add_argument("--no-reports", dest="write_reports", action="store_const", const=False,
                       help="Do not write the HTML reports")

    queue = parser.add_argument_group("queue mode (source table filters)")
    queue.add_argument("--source-table", help="Schema-qualified sport equipment source table or view")
    queue.add_argument("--image-ids", type=int, nargs="+", metavar="ID", help="Explicit source image ids")
    queue.add_argument("--limit", type=int, help="Max images to enqueue")

    worker = parser.add_argument_group("worker mode")
    worker.add_argument("--worker-name", help="Defaults to od2-<hostname> (worker) / odv-<hostname> (validate)")
    worker.add_argument("--batch-size", dest="worker_batch_size", type=int, help="Images per claim (default 8); items per claim in validate mode")
    worker.add_argument("--continuous", action="store_true", help="Keep polling when the queue is empty")
    worker.add_argument("--pipeline-version", help="Tag written to every row (default qwen-sport-equipment-v1)")

    common = parser.add_argument_group("shared")
    common.add_argument("--skip-validation", dest="run_color_validation", action="store_const", const=False,
                        help="Skip the Qwen spatial colour validation stage")
    common.add_argument("--qwen-backend", choices=["local", "openai"], help="local HF model or OpenAI-compatible endpoint (vLLM)")
    common.add_argument("--qwen-api-base", help="Endpoint base URL for --qwen-backend openai, e.g. http://127.0.0.1:8000/v1")
    common.add_argument("--qwen-served-model", help="Served model name at the endpoint (default qwen3-vl-8b-instruct)")
    common.add_argument("--qwen-model-id", help="Hugging Face id of the Qwen3-VL model")
    common.add_argument("--qwen-batch-size", type=int, help="Images / cutouts per Qwen generate call")
    common.add_argument("--sam3-repo", help="Path to the cloned facebookresearch/sam3 repo")
    common.add_argument("--sam3-checkpoint", help="Path to sam3.pt")
    common.add_argument("--sam3-confidence-threshold", type=float, help="SAM3 processor confidence threshold")
    common.add_argument("--sam3-mask-iou-threshold", type=float, help="Mask IoU threshold for duplicate suppression across labels")
    common.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Torch device (default: auto)")
    common.add_argument("--print-config", action="store_true", help="Print the resolved configuration and exit")
    common.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    common.add_argument("--with-colors", dest="run_color_extraction", action="store_const", const=True, help="Enable color extraction after component attribute analysis")
    common.add_argument("--with-validation", dest="run_color_validation", action="store_const", const=True, help="Enable color extraction and Qwen color validation")
    return parser


_CONFIG_KEYS = (
    "input_dir",
    "output_root",
    "max_images",
    "reset_output",
    "run_color_validation",
    "run_color_extraction",
    "write_reports",
    "qwen_model_id",
    "qwen_backend",
    "qwen_api_base",
    "qwen_served_model",
    "qwen_batch_size",
    "sam3_repo",
    "sam3_checkpoint",
    "sam3_confidence_threshold",
    "sam3_mask_iou_threshold",
    "source_table",
    "device",
    "worker_batch_size",
    "pipeline_version",
)


def config_from_args(args: argparse.Namespace) -> SportEquipmentConfig:
    overrides = {key: getattr(args, key, None) for key in _CONFIG_KEYS}
    return SportEquipmentConfig().with_overrides(**overrides)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    cfg = config_from_args(args)
    if args.print_config:
        print(cfg.describe())
        return 0

    if args.mode == "run":
        from .pipeline import run_pipeline

        run_pipeline(cfg, from_stage=args.from_stage, to_stage=args.to_stage)
        return 0

    from . import worker

    if args.mode == "queue":
        if not cfg.database_url:
            parser.error("DATABASE_URL is required for --mode queue")
        count = worker.populate_work_queue(
            cfg,
            limit=args.limit,
            image_ids=args.image_ids,
        )
        print(f"Enqueued {count} images")
        return 0

    if args.mode == "stats":
        if not cfg.database_url:
            parser.error("DATABASE_URL is required for --mode stats")
        for key, value in worker.queue_stats(cfg).items():
            print(f"{key:17s} {value}")
        from . import validation_backfill

        from . import db

        db.configure(cfg.database_url)
        print(f"{'validation_todo':17s} {validation_backfill.pending_count(cfg.max_attempts)}")
        return 0

    if args.mode == "validate":
        from . import validation_backfill

        validation_backfill.run_validation_worker(
            cfg,
            worker_name=args.worker_name or validation_backfill.default_worker_name(),
            batch_size=cfg.worker_batch_size,
            continuous=args.continuous,
        )
        return 0

    worker.run_worker(
        cfg,
        worker_name=args.worker_name or worker.default_worker_name(),
        batch_size=cfg.worker_batch_size,
        continuous=args.continuous,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
