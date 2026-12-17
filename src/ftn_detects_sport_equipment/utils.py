"""Shared helpers (notebook section 7 plus the SAM3 filename helper)."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Sequence
import pandas as pd

from .config import IMAGE_EXTS, SportEquipmentConfig

from PIL import Image, ImageOps

logger = logging.getLogger("ftn_detects_sport_equipment")

def load_rgb_image(image_path):
    with Image.open(image_path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def safe_stem(value: str | Path) -> str:
    text = Path(str(value)).stem
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return text or "image"


def safe_filename(value: str, max_length: int = 64) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
    return value.strip("_")[:max_length] or "item"


def list_image_paths(input_dir: str | Path, exts: Iterable[str] = IMAGE_EXTS) -> List[Path]:
    input_dir = Path(input_dir)
    if not input_dir.is_dir(): raise FileNotFoundError(f"Input directory not found: {input_dir}")
    exts = {e.lower() for e in exts}
    return sorted(path for path in Path(input_dir).rglob("*") if path.is_file() and path.suffix.lower() in exts)


def reset_output_dirs(cfg: SportEquipmentConfig) -> None:
    if cfg.reset_output and cfg.output_root.exists():
        shutil.rmtree(cfg.output_root)
    ensure_output_dirs(cfg)


def ensure_output_dirs(cfg: SportEquipmentConfig) -> None:
    for output_dir in cfg.output_dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
