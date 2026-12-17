"""Text-only segmentation of sport equipment instances in source images."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, ContextManager, Iterator, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from .config import ITEM_COLUMNS, SportEquipmentConfig
from .utils import ensure_output_dirs, safe_filename, load_rgb_image

logger = logging.getLogger(__name__)


# ── Loading ──────────────────────────────────────────────────────────────────

# torch.nn.init functions that fill tensors with random numbers. The SAM3 builder
# constructs every module with these on the CPU and then overwrites all weights
# from the checkpoint, so the work is pure waste — and on the DGX Spark (aarch64)
# CPU random init is pathologically slow (minutes for the full model).
_RANDOM_INIT_FUNCTIONS = (
    "uniform_",
    "normal_",
    "trunc_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "orthogonal_",
)


@contextmanager
def skip_random_init() -> Iterator[None]:
    """Turn torch.nn.init's random fills into no-ops (weights come from the checkpoint)."""
    import torch.nn.init as init

    saved = {name: getattr(init, name) for name in _RANDOM_INIT_FUNCTIONS}

    def _noop(tensor: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        return tensor

    try:
        for name in _RANDOM_INIT_FUNCTIONS:
            setattr(init, name, _noop)
        yield
    finally:
        for name, function in saved.items():
            setattr(init, name, function)


class Sam3Runner:
    """Holds the SAM3 image model + processor."""

    def __init__(self, cfg: SportEquipmentConfig) -> None:
        self.cfg = cfg
        self.device = cfg.resolved_device()
        self.model = None
        self.processor = None

    def load(self) -> "Sam3Runner":
        if self.model is not None and self.processor is not None:
            logger.info("SAM3 already loaded. Reusing existing model.")
            return self

        checkpoint = self.cfg.sam3_checkpoint
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"SAM3 checkpoint not found: {checkpoint} "
                "(set SPORT_EQUIPMENT_SAM3_CHECKPOINT or --sam3-checkpoint)"
            )
        logger.info("SAM3 checkpoint: %s (%.2f GB)", checkpoint, checkpoint.stat().st_size / 1024**3)

        repo = str(self.cfg.sam3_repo)
        if Path(repo).exists() and repo not in sys.path:
            sys.path.insert(0, repo)

        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as error:
            raise ImportError(
                "The sam3 package is not importable. Run scripts/install_sam3.sh "
                "or set SPORT_EQUIPMENT_SAM3_REPO to an existing clone."
            ) from error

        logger.info("Loading SAM3 on %s (skip_random_init=%s) ...", self.device, self.cfg.sam3_skip_random_init)
        init_context = skip_random_init() if self.cfg.sam3_skip_random_init else nullcontext()
        with init_context:
            self.model = build_sam3_image_model(
                checkpoint_path=str(checkpoint),
                load_from_HF=False,
                device=self.device,
                eval_mode=True,
                enable_segmentation=True,
                compile=False,
            )
        self.processor = Sam3Processor(
            self.model,
            device=self.device,
            confidence_threshold=self.cfg.sam3_confidence_threshold,
        )
        logger.info("SAM3 loaded (%s).", type(self.processor).__name__)
        return self

    def autocast_context(self) -> ContextManager[Any]:
        import torch

        if not self.device.startswith("cuda"):
            return nullcontext()
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=autocast_dtype)


# ── Geometry helpers ─────────────────────────────────────────────────────────

def output_to_numpy(output: dict[str, Any]) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    required = ("masks", "boxes", "scores")
    if not all(key in output for key in required):
        return None, None, None

    masks = output["masks"].detach().cpu().numpy()
    boxes = output["boxes"].detach().float().cpu().numpy()
    scores = output["scores"].detach().float().cpu().numpy().reshape(-1)

    if masks.ndim == 4:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, ...]

    return masks.astype(bool), boxes, scores


def suppress_duplicate_masks(candidates: list[dict[str, Any]], iou_threshold: float = 0.80, containment_threshold: float = 0.80) -> list[dict[str, Any]]:
    """Merge contained masks with the same label, then suppress overlaps across all labels."""
    merged = []
    for candidate in sorted(candidates, key=lambda item: item["area"], reverse=True):
        label = str(candidate["row"]["item_name"]).strip().casefold()
        for existing in merged:
            if label != str(existing["row"]["item_name"]).strip().casefold():
                continue
            intersection = np.count_nonzero(candidate["mask"] & existing["mask"])
            if candidate["area"] and intersection / candidate["area"] >= containment_threshold:
                existing["mask"] = existing["mask"] | candidate["mask"]
                existing["area"] = int(np.count_nonzero(existing["mask"]))
                ys, xs = np.where(existing["mask"])
                existing["row"]["sam_boxes_xyxy_px"] = json.dumps([[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]])
                candidate["row"].update({"sam_status": "duplicate_suppressed", "sam_duplicate_of": existing["row"]["object_id"]})
                break
        else:
            merged.append(candidate)

    kept = []
    for candidate in sorted(merged, key=lambda item: (item["row"]["sam_score"], item["row"]["item_confidence"]), reverse=True):
        for existing in kept:
            intersection = np.count_nonzero(candidate["mask"] & existing["mask"])
            union = candidate["area"] + existing["area"] - intersection
            if union and intersection / union >= iou_threshold:
                candidate["row"].update({"sam_status": "duplicate_suppressed", "sam_duplicate_of": existing["row"]["object_id"]})
                break
        else:
            kept.append(candidate)
    return kept


# ── Output files ─────────────────────────────────────────────────────────────

def save_mask_cutout_overlay(
    image: Image.Image,
    mask: np.ndarray,
    file_stem: str,
    cfg: SportEquipmentConfig,
) -> dict[str, Any]:
    image_array = np.asarray(image.convert("RGB"))
    mask = np.asarray(mask, dtype=bool)

    if mask.shape != image_array.shape[:2]:
        mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                image.size,
                resample=Image.Resampling.NEAREST,
            ) 
        ) > 127

    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("SAM3 returned an empty mask")

    mask_x1 = int(xs.min())
    mask_y1 = int(ys.min())
    mask_x2 = int(xs.max()) + 1
    mask_y2 = int(ys.max()) + 1

    alpha = mask.astype(np.uint8) * 255
    padding = max(4, int(0.03 * max(mask_x2 - mask_x1, mask_y2 - mask_y1)))
    crop_box = (
        max(0, mask_x1 - padding),
        max(0, mask_y1 - padding),
        min(image.width, mask_x2 + padding),
        min(image.height, mask_y2 + padding),
    )

    mask_output_path = cfg.mask_dir / f"{file_stem}_mask.png"
    cutout_output_path = cfg.cutout_dir / f"{file_stem}_cutout.png"
    overlay_output_path = cfg.overlay_dir / f"{file_stem}_overlay.jpg"

    Image.fromarray(alpha).save(mask_output_path)

    x1, y1, x2, y2 = crop_box
    rgba = np.dstack((image_array[y1:y2, x1:x2], alpha[y1:y2, x1:x2]))
    Image.fromarray(rgba).save(cutout_output_path)

    overlay_array = image_array.copy()
    overlay_array[mask] = (0.55 * image_array[mask] + 0.45 * np.array([0, 255, 0], dtype=np.uint8)).astype(np.uint8)

    overlay = Image.fromarray(overlay_array)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((mask_x1, mask_y1, mask_x2 - 1, mask_y2 - 1), outline=(255, 230, 0), width=max(2, image.width // 400))
    overlay.save(overlay_output_path, quality=92)

    return {
        "mask_box": [mask_x1, mask_y1, mask_x2, mask_y2],
        "mask_area_pixels": int(mask.sum()),
        "mask_area_ratio": float(mask.mean()),
        "mask_path": str(mask_output_path.resolve()),
        "cutout_path": str(cutout_output_path.resolve()),
        "overlay_path": str(overlay_output_path.resolve()),
    }


# ── Main loop ────────────────────────────────────────────────────────────────

def run_sam3_cutouts(items_df: pd.DataFrame, sam3: Sam3Runner, cfg: SportEquipmentConfig, csv_path: Optional[Path] = None) -> pd.DataFrame:
    import torch

    if sam3.processor is None: raise RuntimeError("SAM3 is not loaded")
    ensure_output_dirs(cfg)
    processor = sam3.processor
    processor.set_confidence_threshold(cfg.sam3_confidence_threshold)
    rows = []
    for image_path, image_items in tqdm(items_df.groupby("image_path", sort=False), total=items_df["image_path"].nunique(), desc="SAM3 source images"):
        source_image, sam_state = None, None
        records, candidates, kept = [], [], []
        image_key = str(image_items.iloc[0]["object_id"]).rsplit("_object_", 1)[0]
        try:
            source_image = load_rgb_image(image_path)
                
            with torch.inference_mode(), sam3.autocast_context():
                sam_state = processor.set_image(source_image)
        except Exception as error:
            for _, item in image_items.iterrows():
                row = item.to_dict()
                row.update(sam_status=f"image_error: {type(error).__name__}: {error}", cutout_path="", mask_path="", overlay_path="")
                rows.append(row)
            if source_image is not None: source_image.close()
            if sam_state is not None: sam_state.clear()
            if csv_path is not None: pd.DataFrame(rows, columns=ITEM_COLUMNS).to_csv(csv_path, index=False)
            continue
        candidates, kept = [], []
        try:
            label_items = image_items.sort_values("item_confidence", ascending=False, kind="stable").drop_duplicates("item_name")
            for _, item in label_items.iterrows():
                row = item.to_dict()
                row.update(sam_status="pending", sam_duplicate_of="", sam_score=np.nan, sam_instance_count=0, mask_area_pixels=0)
                row.update(dict.fromkeys(("sam_boxes_xyxy_px", "mask_path", "cutout_path", "overlay_path"), ""))
                row.update(dict.fromkeys(("sam_mask_x1_px", "sam_mask_y1_px", "sam_mask_x2_px", "sam_mask_y2_px", "mask_area_ratio"), np.nan))
                try:
                    item_name = str(row["item_name"]).strip()
                    if not item_name: raise ValueError("The item name is empty")
                    simple_name = row.get("simple_name", "")
                    simple_name = simple_name.strip() if isinstance(simple_name, str) else ""
                    prompts = [item_name]
                    if simple_name and simple_name.casefold() != item_name.casefold(): prompts.append(simple_name)
                    valid_indices = []
                    
                    for prompt in prompts:
                        processor.reset_all_prompts(sam_state)
                        with torch.inference_mode(), sam3.autocast_context():
                            masks, boxes, scores = output_to_numpy(processor.set_text_prompt(prompt=prompt, state=sam_state))
                        if masks is None: raise ValueError("SAM3 output is missing masks, boxes or scores")
                        if masks.shape[1:] != (source_image.height, source_image.width): raise ValueError("SAM3 masks do not match the source image size")
                        if not len(masks) == len(boxes) == len(scores): raise ValueError("SAM3 output lengths do not match")
                        valid_indices = [
                            index for index, score in enumerate(scores)
                            if np.isfinite(score) and score >= cfg.sam3_confidence_threshold and masks[index].any()
                        ]
                        if valid_indices: break
                    if not valid_indices:
                        row["sam_status"] = "no_masks"
                        records.append({"row": row, "mask": None})
                        continue
                    for index in valid_indices:
                        instance = {
                            **row,
                            "sam_status": "pending:fallback" if prompt != item_name else "pending",
                            "sam_score": float(scores[index]),
                            "sam_instance_count": 1,
                            "sam_boxes_xyxy_px": json.dumps(boxes[index:index + 1].round(2).tolist()),
                        }
                        records.append({"row": instance, "mask": masks[index], "area": int(np.count_nonzero(masks[index]))})
                except Exception as error:
                    row["sam_status"] = f"error: {type(error).__name__}: {error}"
                    records.append({"row": row, "mask": None})
            for number, record in enumerate(records, 1):
                record["row"].update(object_number=number, object_id=f"{image_key}_object_{number:03d}")
            candidates = [record for record in records if record["mask"] is not None]
            kept = suppress_duplicate_masks(candidates, cfg.sam3_mask_iou_threshold)
            for candidate in kept:
                row = candidate["row"]
                try:
                    stem = f"{safe_filename(Path(image_path).stem)}__{image_key.rsplit('_', 1)[-1]}__{row['object_number']:03d}"
                    saved = save_mask_cutout_overlay(source_image, candidate["mask"], stem, cfg)
                    x1, y1, x2, y2 = saved.pop("mask_box")
                    row.update(saved)
                    status = "ok:text_fallback" if row["sam_status"] == "pending:fallback" else "ok:text_only"
                    row.update(sam_status=status, sam_mask_x1_px=x1, sam_mask_y1_px=y1, sam_mask_x2_px=x2, sam_mask_y2_px=y2)
                except Exception as error:
                    row["sam_status"] = f"save_error: {type(error).__name__}: {error}"
            rows.extend(record["row"] for record in records)
        finally:
            source_image.close()
            if sam_state is not None: sam_state.clear()
            records.clear()
            candidates.clear()
            kept.clear()
            masks = boxes = scores = None
        if csv_path is not None: pd.DataFrame(rows, columns=ITEM_COLUMNS).to_csv(csv_path, index=False)
    result = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    if csv_path is not None: result.to_csv(csv_path, index=False)
    return result

def successful_cutouts(items_df: pd.DataFrame) -> pd.DataFrame:
    return items_df.loc[items_df["sam_status"].fillna("").astype(str).str.startswith("ok:")].copy()

def release_cuda_memory() -> None:
    """Return cached CUDA blocks to the system (no-op without CUDA)."""
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available(): torch.cuda.empty_cache()
