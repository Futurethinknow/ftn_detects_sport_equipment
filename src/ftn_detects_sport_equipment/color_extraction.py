"""Dual colour extraction pipeline (notebook section 16, "Pantone-free, Qwen semantic routing only").

Two extraction routes — glossy / k-means (pipeline 1) and matte / JCh histogram
(pipeline 2) — chosen per component by :func:`determine_pipeline_route`, followed
by neon, metallic, true-black and true-white interceptors. Qwen component
attributes act as semantic priors (neon / metallic permission, material hints).

The notebook's calibration and interceptors are used with CAM16 for the matte route.
:func:`extract_colors_for_row` and :func:`extract_colors_for_df` handle orchestration.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import find_peaks, peak_widths
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

logger = logging.getLogger(__name__)

_HAS_SKLEARN = True

# =============================================================================
# GLOBAL CONFIGURATION AND CALIBRATION PARAMETERS
# =============================================================================

ALPHA_THRESH = 15
MIN_VALID_RESOLUTION = 80
DYNAMIC_SHRINK_PCT = 0.05

MIN_PIXELS = 300
MAX_SWATCHES = 10

P1_MAX_COLORS = 3
P1_MIN_FRACTION = 0.015
P1_MIN_CLUSTER_PIXELS = 450
P1_ERODE_PX_BASE = 0
P1_DISABLE_BW = False

P2_THRESHOLD_C = 5
P2_CRITERIUM_LOW_C = 0.9
P2_CRITERIUM_HIGH_C = 0.9
P2_MIN_HISTO_GRAY = 25
P2_PROMINENCE_GRAY = 0.01
P2_NB_OF_FHWB_GRAY = 1
P2_MIN_HISTO_COLOR = 36
P2_MIN_RELATIVE_PIXELS = 0.0
P2_PROMINENCE_COLOR = 2.0
P2_NB_OF_FHWB_COLOR = 2
P2_NUMBER_PX_AVERAGE = 50

P1_MAX_COLORS_SOLID = 5
P1_MAX_COLORS_PATTERN = 10
PATTERN_EDGE_THRESHOLD = 0.22
MERGE_CIEDE2000_THRESH = 5.0

ENABLE_LIGHTNESS_CORRECTION = True
ENABLE_L_VALUE_POLYNOMIAL_SHIFT = True

LIGHTNESS_POLYNOMIAL_A = 0.0027
LIGHTNESS_POLYNOMIAL_B = 0.60
LIGHTNESS_POLYNOMIAL_C = 18.0
LIGHTNESS_POLYNOMIAL_BLEND = 1.0
LIGHTNESS_POLYNOMIAL_LOCK_NEUTRAL_EXTREMES = True

LIGHTNESS_CORRECTION_STRENGTH = 0.55
LIGHTNESS_CORRECTION_SIGMA_FRAC = 0.08
LIGHTNESS_CORRECTION_MAX_DELTA_L = 14.0
LIGHTNESS_CORRECTION_MIN_SPREAD_L = 18.0
LIGHTNESS_CORRECTION_PATTERN_GRADIENT = 170.0
LIGHTNESS_CORRECTION_PATTERN_DAMPING = 0.40
LIGHTNESS_CORRECTION_LOCK_NEUTRAL_EXTREMES = True

ENABLE_LAB_LCH_OUTPUT = True

# =============================================================================
# DATA STRUCTURES & CORE MATH
# =============================================================================

@dataclass
class ColorSwatch:
    lab: Tuple[float, float, float]
    proportion: float
    color_name: Optional[str] = None
    _protected: bool = False
    _preserve_L: bool = False
    jch: Optional[Tuple[float, float, float]] = None
    nb_pixels: int = 0
    bgr: Optional[Tuple[int, int, int]] = None

    @property
    def rgb(self) -> Tuple[int, int, int]:
        if self.bgr is not None:
            return (int(self.bgr[2]), int(self.bgr[1]), int(self.bgr[0]))
        return lab100_to_rgb_tuple(self.lab)

    @property
    def hex_code(self) -> str:
        r, g, b = self.rgb
        return "#" + "".join(f"{c:02x}" for c in (r, g, b))


def lab8_to_lab100(lab8: np.ndarray) -> Tuple[float, float, float]:
    L8, a8, b8 = float(lab8[0]), float(lab8[1]), float(lab8[2])
    return (L8 * 100.0 / 255.0, a8 - 128.0, b8 - 128.0)


def lab100_to_lab8(lab100: Tuple[float, float, float]) -> np.ndarray:
    L, a, b = lab100
    return np.array([
        np.clip(L * 255.0 / 100.0, 0, 255),
        np.clip(a + 128.0, 0, 255),
        np.clip(b + 128.0, 0, 255),
    ], dtype=np.uint8)


def rgb_u8_to_lab8(rgb_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb_u8.astype(np.uint8), cv2.COLOR_RGB2LAB)


def lab100_to_rgb_tuple(lab100: Tuple[float, float, float]) -> Tuple[int, int, int]:
    lab8 = lab100_to_lab8(lab100).reshape(1, 1, 3)
    rgb = cv2.cvtColor(lab8.astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(3)
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def rgb_tuple_to_lab100(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    arr = np.array(rgb, dtype=np.uint8).reshape(1, 1, 3)
    lab8 = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(3)
    return lab8_to_lab100(lab8)


def convert_to_jch(bgr_image: np.ndarray) -> np.ndarray:
    from .color.cam16 import rgb_to_cam16
    return rgb_to_cam16(bgr_image[:, :, [2, 1, 0]])[0]


def JCh_to_BGR(J: float, C: float, h: float) -> Tuple[int, int, int]:
    from .color.cam16 import cam16_jch_to_rgb
    R, G, B = np.rint(cam16_jch_to_rgb([J, C, h]))
    return (int(B), int(G), int(R))


def _hue_deg_ab(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0


def ciede2000(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    avg_L = (L1 + L2) / 2.0
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    avg_C = (C1 + C2) / 2.0

    G = 0.5 * (1 - math.sqrt((avg_C ** 7) / (avg_C ** 7 + 25 ** 7 + 1e-12)))

    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)

    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0:
        dhp = 0.0
    else:
        if abs(h2p - h1p) <= 180:
            dhp = h2p - h1p
        elif h2p <= h1p:
            dhp = h2p - h1p + 360
        else:
            dhp = h2p - h1p - 360

    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))

    avg_Lp = (L1 + L2) / 2.0
    avg_Cp = (C1p + C2p) / 2.0

    if C1p * C2p == 0:
        avg_hp = h1p + h2p
    else:
        if abs(h1p - h2p) <= 180:
            avg_hp = (h1p + h2p) / 2.0
        elif (h1p + h2p) < 360:
            avg_hp = (h1p + h2p + 360) / 2.0
        else:
            avg_hp = (h1p + h2p - 360) / 2.0

    T = (
        1
        - 0.17 * math.cos(math.radians(avg_hp - 30))
        + 0.24 * math.cos(math.radians(2 * avg_hp))
        + 0.32 * math.cos(math.radians(3 * avg_hp + 6))
        - 0.20 * math.cos(math.radians(4 * avg_hp - 63))
    )

    d_ro = 30 * math.exp(-((avg_hp - 275) / 25) ** 2)
    RC = 2 * math.sqrt((avg_Cp ** 7) / (avg_Cp ** 7 + 25 ** 7 + 1e-12))

    SL = 1 + (0.015 * ((avg_Lp - 50) ** 2)) / math.sqrt(20 + ((avg_Lp - 50) ** 2))
    SC = 1 + 0.045 * avg_Cp
    SH = 1 + 0.015 * avg_Cp * T

    RT = -math.sin(math.radians(2 * d_ro)) * RC

    return math.sqrt(
        (dLp / SL) ** 2
        + (dCp / SC) ** 2
        + (dHp / SH) ** 2
        + RT * (dCp / SC) * (dHp / SH)
    )


def lab_to_lch_tuple(lab: Tuple[float, float, float]) -> Tuple[float, float, float]:
    L, a, b = lab
    C = math.hypot(a, b)
    h = (math.degrees(math.atan2(b, a)) + 360.0) % 360.0
    return (float(L), float(C), float(h))





# =============================================================================
# LIGHTNESS CORRECTION
# =============================================================================

def apply_lab_lightness_correction(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    enabled: bool = True,
    is_glossy: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:

    stats = {
        "enabled": bool(enabled),
        "applied": False,
        "reason": "disabled",
        "strength": 0.0,
        "median_L_before": None,
        "median_L_after": None,
        "spread_L_before": None,
        "spread_L_after": None,
        "max_abs_delta_L": 0.0,
    }

    if not enabled:
        return image_rgb, stats

    if image_rgb is None or image_rgb.size == 0 or mask is None or not mask.any():
        stats["reason"] = "empty_image_or_mask"
        return image_rgb, stats

    if int(mask.sum()) < MIN_PIXELS:
        stats["reason"] = "too_few_pixels"
        return image_rgb, stats

    rgb_u8 = image_rgb.astype(np.uint8)
    lab8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    L = lab8[..., 0] * 100.0 / 255.0
    a = lab8[..., 1] - 128.0
    b = lab8[..., 2] - 128.0
    chroma = np.hypot(a, b)

    L_mask = L[mask]

    if L_mask.size == 0:
        stats["reason"] = "empty_L_mask"
        return image_rgb, stats

    spread_before = float(np.percentile(L_mask, 95) - np.percentile(L_mask, 5))
    median_before = float(np.median(L_mask))

    stats["median_L_before"] = median_before
    stats["spread_L_before"] = spread_before

    if spread_before < LIGHTNESS_CORRECTION_MIN_SPREAD_L:
        stats["reason"] = f"low_spread_{spread_before:.1f}"
        return image_rgb, stats

    gx = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    edge_mag = np.hypot(gx, gy)
    structural_gradient = float(np.percentile(edge_mag[mask], 90)) if mask.any() else 0.0

    strength = float(LIGHTNESS_CORRECTION_STRENGTH)

    if is_glossy:
        strength *= 0.85

    if structural_gradient >= LIGHTNESS_CORRECTION_PATTERN_GRADIENT:
        strength *= LIGHTNESS_CORRECTION_PATTERN_DAMPING

    if strength <= 0.0:
        stats["reason"] = "zero_strength"
        return image_rgb, stats

    h, w = mask.shape[:2]
    sigma = max(3.0, float(min(h, w)) * float(LIGHTNESS_CORRECTION_SIGMA_FRAC))

    m = mask.astype(np.float32)

    illum_num = cv2.GaussianBlur(
        (L * m).astype(np.float32),
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT
    )

    illum_den = cv2.GaussianBlur(
        m,
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT
    )

    illum = illum_num / np.maximum(illum_den, 1e-4)
    target_illum = float(np.median(illum[mask]))

    delta_L = target_illum - illum
    delta_L = np.clip(
        delta_L,
        -float(LIGHTNESS_CORRECTION_MAX_DELTA_L),
        float(LIGHTNESS_CORRECTION_MAX_DELTA_L)
    )

    correction_weight = np.zeros_like(L, dtype=np.float32)
    correction_weight[mask] = 1.0

    if LIGHTNESS_CORRECTION_LOCK_NEUTRAL_EXTREMES:
        neutral_extreme = (
            ((L <= 18.0) & (chroma <= 7.0))
            | ((L >= 94.0) & (chroma <= 7.0))
        ) & mask

        correction_weight[neutral_extreme] = 0.0

    L_corr = L.copy()
    L_corr[mask] = L[mask] + correction_weight[mask] * strength * delta_L[mask]
    L_corr = np.clip(L_corr, 0.0, 100.0)

    lab8_corr = lab8.copy()
    lab8_corr[..., 0] = np.clip(np.round(L_corr * 255.0 / 100.0), 0, 255)

    corrected_rgb = cv2.cvtColor(lab8_corr.astype(np.uint8), cv2.COLOR_LAB2RGB)

    L_after = L_corr[mask]

    stats.update({
        "applied": True,
        "reason": "applied",
        "strength": round(float(strength), 3),
        "median_L_after": round(float(np.median(L_after)), 3),
        "spread_L_after": round(float(np.percentile(L_after, 95) - np.percentile(L_after, 5)), 3),
        "max_abs_delta_L": round(float(np.max(np.abs((L_corr - L)[mask]))), 3),
        "structural_gradient": round(float(structural_gradient), 3),
    })

    return corrected_rgb, stats


def format_lightness_correction_stats(stats: Dict[str, Any]) -> str:
    if not stats:
        return "LC: unavailable"

    if not stats.get("applied", False):
        return f"LC: off_or_skipped ({stats.get('reason', 'unknown')})"

    return (
        f"LC: applied "
        f"S:{stats.get('strength')} "
        f"Lmed:{stats.get('median_L_before'):.1f}->{stats.get('median_L_after'):.1f} "
        f"Spr:{stats.get('spread_L_before'):.1f}->{stats.get('spread_L_after'):.1f} "
        f"dMax:{stats.get('max_abs_delta_L')} "
        f"Grad:{stats.get('structural_gradient')}"
    )


def apply_lab_l_polynomial_shift(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    enabled: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:

    stats = {
        "enabled": bool(enabled),
        "applied": False,
        "reason": "disabled",
        "formula": "0.0027*L^2 + 0.60*L + 18",
        "blend": float(LIGHTNESS_POLYNOMIAL_BLEND),
        "median_L_before": None,
        "median_L_after": None,
        "mean_delta_L": 0.0,
        "max_abs_delta_L": 0.0,
        "protected_fraction": 0.0,
    }

    if not enabled:
        return image_rgb, stats

    if image_rgb is None or image_rgb.size == 0 or mask is None or not mask.any():
        stats["reason"] = "empty_image_or_mask"
        return image_rgb, stats

    rgb_u8 = image_rgb.astype(np.uint8)
    lab8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    L = lab8[..., 0] * 100.0 / 255.0
    a = lab8[..., 1] - 128.0
    b = lab8[..., 2] - 128.0
    chroma = np.hypot(a, b)

    apply_mask = mask.astype(bool).copy()

    if not apply_mask.any():
        stats["reason"] = "empty_apply_mask"
        return image_rgb, stats

    protected = np.zeros_like(apply_mask, dtype=bool)

    if LIGHTNESS_POLYNOMIAL_LOCK_NEUTRAL_EXTREMES:
        protected = (
            ((L <= 12.0) & (chroma <= 7.0))
            | ((L >= 96.0) & (chroma <= 7.0))
        ) & apply_mask

        apply_mask &= ~protected

    if not apply_mask.any():
        stats["reason"] = "all_pixels_protected"
        stats["protected_fraction"] = round(float(protected.sum() / (mask.sum() + 1e-6)), 4)
        return image_rgb, stats

    L_before = L[apply_mask].copy()

    L_formula = (
        float(LIGHTNESS_POLYNOMIAL_A) * (L ** 2)
        + float(LIGHTNESS_POLYNOMIAL_B) * L
        + float(LIGHTNESS_POLYNOMIAL_C)
    )
    L_formula = np.clip(L_formula, 0.0, 100.0)

    blend = float(np.clip(LIGHTNESS_POLYNOMIAL_BLEND, 0.0, 1.0))

    L_new = L.copy()
    L_new[apply_mask] = L[apply_mask] + blend * (L_formula[apply_mask] - L[apply_mask])
    L_new = np.clip(L_new, 0.0, 100.0)

    lab8_corr = lab8.copy()
    lab8_corr[..., 0] = np.clip(np.round(L_new * 255.0 / 100.0), 0, 255)

    corrected_rgb = cv2.cvtColor(lab8_corr.astype(np.uint8), cv2.COLOR_LAB2RGB)

    L_after = L_new[apply_mask]
    delta = L_after - L_before

    stats.update({
        "applied": True,
        "reason": "applied",
        "median_L_before": round(float(np.median(L_before)), 3),
        "median_L_after": round(float(np.median(L_after)), 3),
        "mean_delta_L": round(float(np.mean(delta)), 3),
        "max_abs_delta_L": round(float(np.max(np.abs(delta))), 3),
        "protected_fraction": round(float(protected.sum() / (mask.sum() + 1e-6)), 4),
    })

    return corrected_rgb, stats


def format_lightness_polynomial_stats(stats: Dict[str, Any]) -> str:
    if not stats:
        return "Lpoly: unavailable"

    if not stats.get("applied", False):
        return f"Lpoly: off_or_skipped ({stats.get('reason', 'unknown')})"

    return (
        f"Lpoly: applied "
        f"Blend:{stats.get('blend')} "
        f"Lmed:{stats.get('median_L_before'):.1f}->{stats.get('median_L_after'):.1f} "
        f"dMean:{stats.get('mean_delta_L')} "
        f"dMax:{stats.get('max_abs_delta_L')} "
        f"Protected:{stats.get('protected_fraction')}"
    )
    
def parse_boolish(value: Any) -> bool:
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, np.integer)):
        return int(value) == 1

    if isinstance(value, (float, np.floating)):
        return float(value) == 1.0

    text = str(value).strip().lower()

    return text in {
        "true",
        "t",
        "1",
        "yes",
        "y",
    }
    
def parse_score_0_100(value: Any) -> float:
    if value is None:
        return 0.0

    try:
        if pd.isna(value):
            return 0.0
    except Exception:
        pass

    try:
        score = float(str(value).replace("%", "").strip())
    except Exception:
        return 0.0

    if score <= 1.0:
        score *= 100.0

    return score

# =============================================================================
# SEMANTIC ASSIST FLAGS
# =============================================================================

NEON_FLAG_COLUMNS = ["qwen_is_neon"]
METALLIC_FLAG_COLUMNS = ["qwen_is_metallic"]
TRANSPARENT_FLAG_COLUMNS = ["qwen_is_transparent_or_translucent"]
COLOR_HINT_COLUMNS = ["qwen_color", "qwen_color_type", "qwen_metallic_type"]
ACTIVE_VLM_SOURCES = ["qwen_material", "qwen_material_type", "qwen_color_type", "qwen_metallic_type"]
MATERIAL_HINT_COLUMNS = [
    "qwen_material",
    "qwen_material_type",
]



METALLIC_MATERIAL_KEYWORDS = (
    "metal",
    "metallic",
    "stainless steel",
    "steel",
    "titanium",
    "gold",
    "yellow gold",
    "rose gold",
    "white gold",
    "platinum",
    "silver",
    "chrome",
    "brass",
    "bronze",
    "copper",
    "gunmetal",
    "palladium",
    "aluminum",
)

NON_METALLIC_MATERIAL_KEYWORDS = (
    "leather",
    "textile",
    "canvas",
    "coated canvas",
    "suede",
    "patent leather",
    "calfskin",
    "saffiano",
    "rubber",
    "plastic",
    "wood",
    "stone",
    "glass",
    "ceramic",
    "lacquer",
)


def any_boolish(
    row_data: dict,
    columns: Sequence[str],
) -> bool:
    for column in columns:
        if (
            column in row_data
            and parse_boolish(
                row_data.get(column, False)
            )
        ):
            return True

    return False


def semantic_text_blob(
    row_data: dict,
    columns: Sequence[str],
) -> str:
    parts = []

    for column in columns:
        if column not in row_data:
            continue

        value = row_data.get(column)

        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass

        text = str(value or "").strip()

        if text.lower() not in {
            "",
            "unknown",
            "none",
            "nan",
        }:
            parts.append(text)

    return " ".join(parts).lower().strip()

def first_semantic_text(
    row_data: dict,
    columns: Sequence[str],
    default: str = "",
) -> str:
    for column in columns:
        if column not in row_data:
            continue

        value = row_data.get(column)

        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass

        text = str(value or "").strip().lower()

        if text not in {
            "",
            "unknown",
            "none",
            "nan",
        }:
            return text

    return default


def text_contains_any(
    text: str,
    keywords: Sequence[str],
) -> bool:
    normalized_text = str(text or "").lower()

    return any(
        keyword.lower() in normalized_text
        for keyword in keywords
    )


def material_text_for_row(
    row_data: dict,
) -> str:
    return semantic_text_blob(
        row_data,
        MATERIAL_HINT_COLUMNS,
    )


def should_allow_metal(
    row_data: dict,
) -> bool:
    material_text = material_text_for_row(
        row_data
    )
    color_hint = semantic_text_blob(
        row_data,
        COLOR_HINT_COLUMNS,
    )

    explicit_metal_material = text_contains_any(
        material_text,
        METALLIC_MATERIAL_KEYWORDS,
    )
    explicit_nonmetal_material = text_contains_any(
        material_text,
        NON_METALLIC_MATERIAL_KEYWORDS,
    )

    qwen_metallic = parse_boolish(
        row_data.get(
            "qwen_is_metallic",
            False,
        )
    )
    qwen_metallic_confidence = parse_score_0_100(
        row_data.get(
            "qwen_metallic_confidence",
            0.0,
        )
    )

    metallic_color_hint = text_contains_any(
        color_hint,
        (
            "silver",
            "gold",
            "bronze",
            "copper",
            "chrome",
            "gunmetal",
            "rose gold",
            "champagne",
            "metallic",
        ),
    )

    score = 0

    if explicit_metal_material:
        score += 3

    if explicit_nonmetal_material:
        score -= 2

    if qwen_metallic:
        if qwen_metallic_confidence >= 75.0:
            score += 3
        elif qwen_metallic_confidence >= 50.0:
            score += 2
        else:
            score += 1

    if metallic_color_hint:
        score += 1

    return score >= 2

def lab_hue_chroma(lab_tuple: Tuple[float, float, float]) -> Tuple[float, float]:
    _, a, b = lab_tuple
    C = math.hypot(a, b)
    h = (math.degrees(math.atan2(b, a)) + 360.0) % 360.0
    return C, h


def circular_hue_distance(h1: float, h2: float) -> float:
    return min(abs(h1 - h2), 360.0 - abs(h1 - h2))

# =============================================================================
# ROUTING LOGIC
# =============================================================================

NO_COLOR_DETECTION_LABELS = [

]

DEFAULT_GLOSSY_GROUPS = set()


def determine_pipeline_route(
    row_data: dict,
) -> Tuple[bool, str, float]:
    sport_equipment_group = first_semantic_text(
        row_data,
        ("sport_equipment_group",),
    )

    labels = {
        first_semantic_text(
            row_data,
            (column,),
        )
        for column in (
            "qwen_label",
            "item_name",
        )
    }
    labels.discard("")

    surface_hint = semantic_text_blob(
        row_data,
        (
            "qwen_material_type",
            "qwen_color_type",
        ),
    )

    qwen_metallic = parse_boolish(
        row_data.get(
            "qwen_is_metallic",
            False,
        )
    )

    metallic_confidence = parse_score_0_100(
        row_data.get(
            "qwen_metallic_confidence",
            0.0,
        )
    )

    if (
        qwen_metallic
        and metallic_confidence >= 55.0
    ):
        return (
            True,
            "QWEN_METALLIC",
            0.0,
        )

    if text_contains_any(
        surface_hint,
        (
            "glossy",
            "polished",
            "reflective",
            "shiny",
            "metallic",
        ),
    ):
        return (
            True,
            f"QWEN_GLOSSY_SURFACE ({surface_hint})",
            0.0,
        )

    if text_contains_any(
        surface_hint,
        (
            "matte",
            "woven",
            "quilted",
            "suede",
            "rough",
        ),
    ):
        return (
            False,
            f"QWEN_MATTE_SURFACE ({surface_hint})",
            0.0,
        )

    if sport_equipment_group in DEFAULT_GLOSSY_GROUPS:
        return (
            True,
            f"SPORT_EQUIPMENT_GROUP_GLOSSY_DEFAULT ({sport_equipment_group})",
            0.0,
        )

    label_text = " | ".join(
        sorted(labels)
    )

    return (
        False,
        (
            f"QWEN_MATTE "
            f"({sport_equipment_group or 'unknown'} | "
            f"{label_text or 'unknown'})"
        ),
        0.0,
    )

# =============================================================================
# PIPELINE 1 GLOSSY/K-MEANS
# =============================================================================

def core_garment_mask(mask: np.ndarray, erode_px: int = 2) -> np.ndarray:
    if not mask.any() or erode_px <= 0:
        return mask

    ksize = erode_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    return cv2.erode((mask.astype(np.uint8) * 255), kernel, iterations=1).astype(bool)


def bg_black_ratio_lab(lab8_full: np.ndarray, mask: np.ndarray) -> float:
    inv = ~mask

    if not np.any(inv):
        return 0.0

    L = lab8_full[..., 0]
    a0 = lab8_full[..., 1].astype(np.float32) - 128.0
    b0 = lab8_full[..., 2].astype(np.float32) - 128.0

    return float(np.mean(((L <= 18) & (np.hypot(a0, b0) <= 6.0))[inv]))


def masked_edge_density(L8_u8: np.ndarray, mask: np.ndarray) -> float:
    gx = cv2.Sobel(L8_u8, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(L8_u8, cv2.CV_32F, 0, 1, 3)

    e = np.hypot(gx, gy)

    if not mask.any():
        return 0.0

    return float((e[mask] > float(np.percentile(e[mask], 70))).mean())


def true_black_coverage(lab8_full: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0

    L = lab8_full[..., 0].astype(np.float32)
    a0 = lab8_full[..., 1].astype(np.float32) - 128.0
    b0 = lab8_full[..., 2].astype(np.float32) - 128.0

    return float(((L <= 30.0) & (np.hypot(a0, b0) <= 7.5))[mask].mean())


def bright_neutral_cluster(
    L8: np.ndarray,
    a8: np.ndarray,
    b8: np.ndarray,
    mask: np.ndarray
) -> Tuple[np.ndarray, float]:

    if not mask.any():
        return np.zeros_like(mask, bool), 0.0

    chrom = np.hypot(a8.astype(np.float32) - 128.0, b8.astype(np.float32) - 128.0)

    Lcut = float(np.percentile(L8[mask], 85)) if mask.any() else 205.0

    near = (L8 >= max(195.0, Lcut)) & (chrom <= 12.0) & mask

    n, lbl, stats, _ = cv2.connectedComponentsWithStats((near.astype(np.uint8) * 255), 8)

    keep = np.zeros_like(near, bool)
    tot = float(mask.sum())

    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if 0.0030 * tot <= area <= 0.25 * tot:
            keep |= (lbl == i)

    return keep, float(keep.sum()) / (tot + 1e-6)


def white_patch_mask(L8: np.ndarray, a8: np.ndarray, b8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)

    chroma = np.hypot(a8.astype(np.float32) - 128.0, b8.astype(np.float32) - 128.0)

    candidates = (L8 >= 190) & (chroma <= 10.0) & mask

    edges = np.hypot(
        cv2.Sobel(L8.astype(np.uint8), cv2.CV_32F, 1, 0, 3),
        cv2.Sobel(L8.astype(np.uint8), cv2.CV_32F, 0, 1, 3)
    )

    edge_thresh = float(np.percentile(edges[mask], 70)) if mask.any() else 0.0

    patch_seed = candidates & (edges >= edge_thresh)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats((patch_seed.astype(np.uint8) * 255), 8)

    keep = np.zeros_like(mask, dtype=bool)
    tot = float(mask.sum())

    for idx in range(1, n_comp):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if 0.002 * tot <= area <= 0.25 * tot:
            keep |= (labels == idx)

    return keep


def neutral_bimodal_black_white(
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray,
    weights_map: np.ndarray
) -> Tuple[bool, float, float]:

    if not mask.any():
        return False, 0.0, 0.0

    chroma = np.hypot(a[mask] - 128.0, b[mask] - 128.0)
    neutral = chroma <= 9.0

    if not np.any(neutral):
        return False, 0.0, 0.0

    Ln = L[mask].astype(np.float32)[neutral]
    weights = weights_map[mask][neutral].astype(np.float32)

    if Ln.size < 120:
        return False, 0.0, 0.0

    hist, edges = np.histogram(Ln, bins=64, range=(0, 255), weights=weights)

    if hist.sum() <= 0:
        return False, 0.0, 0.0

    hist_smoothed = np.convolve(
        np.r_[hist[0], hist, hist[-1]],
        np.array([0.25, 0.5, 0.25], dtype=np.float32),
        mode="same"
    )[1:-1]

    peaks = [
        (idx, float(hist_smoothed[idx]))
        for idx in range(1, len(hist_smoothed) - 1)
        if hist_smoothed[idx] > hist_smoothed[idx - 1] and hist_smoothed[idx] > hist_smoothed[idx + 1]
    ]

    if len(peaks) < 2:
        return False, 0.0, 0.0

    peaks.sort(key=lambda p: p[1], reverse=True)

    p1, p2 = peaks[0][0], peaks[1][0]

    Lp1 = 0.5 * (edges[p1] + edges[p1 + 1])
    Lp2 = 0.5 * (edges[p2] + edges[p2 + 1])

    if abs(Lp1 - Lp2) < 30.0:
        return False, 0.0, 0.0

    low_idx, high_idx = (p1, p2) if p1 < p2 else (p2, p1)

    valley_idx = int(low_idx + np.argmin(hist_smoothed[low_idx:high_idx + 1]))
    valley_L = 0.5 * (edges[valley_idx] + edges[valley_idx + 1])

    if high_idx - low_idx < 3:
        valley_L = float(
            cv2.threshold(
                np.clip(Ln, 0, 255).astype(np.uint8),
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )[0]
        )

    black_band = Ln <= max(float(min(70.0, np.percentile(Ln, 45))), min(valley_L, 90.0))
    white_band = Ln >= max(float(max(185.0, np.percentile(Ln, 90))), valley_L + 20.0)

    tw = float(weights.sum() + 1e-6)

    black_ratio = weights[black_band].sum() / tw
    white_ratio = weights[white_band].sum() / tw
    chromatic_ratio = (chroma > 9.0).sum() / chroma.size

    trigger = black_ratio >= 0.15 and white_ratio >= 0.02 and chromatic_ratio <= 0.12

    return bool(trigger), black_ratio, white_ratio


def resolve_black_white_mode(
    L8_u8: np.ndarray,
    a8: np.ndarray,
    b8: np.ndarray,
    mask: np.ndarray,
    weights: np.ndarray,
    extra_white: Optional[np.ndarray]
) -> Optional[List[ColorSwatch]]:

    if not mask.any():
        return None

    neutral = (np.hypot(a8.astype(np.float32) - 128.0, b8.astype(np.float32) - 128.0) <= 12.0) & mask

    if not np.any(neutral):
        return None

    thr = cv2.threshold(L8_u8[neutral].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]

    white_sel = neutral & (L8_u8 >= max(float(thr), 250.0))

    if extra_white is not None:
        white_sel |= (extra_white.astype(bool) & mask)

    dark_sel = neutral & ~white_sel

    if not white_sel.any():
        return None

    tw = float(weights[white_sel].sum() + weights[dark_sel].sum() + 1e-6)

    if dark_sel.any():
        d_lab = lab8_to_lab100(np.array([np.median(L8_u8[dark_sel]), 128, 128], np.uint8))
    else:
        d_lab = (10, 0, 0)

    return [
        ColorSwatch(
            lab=d_lab,
            proportion=weights[dark_sel].sum() / tw,
            _protected=True,
            _preserve_L=True
        ),
        ColorSwatch(
            lab=(96.5, 0.0, 0.0),
            proportion=weights[white_sel].sum() / tw,
            _protected=True,
            _preserve_L=True
        )
    ]


def weighted_median(vals: np.ndarray, w: np.ndarray) -> float:
    if vals.size == 0:
        return float("nan")

    order = np.argsort(vals)

    v = vals[order].astype(np.float32)
    ww = w[order].astype(np.float32)

    cw = np.cumsum(ww)
    idx = min(int(np.searchsorted(cw, cw[-1] * 0.5, side="left")), len(v) - 1)

    return float(v[idx])


def hue_peaks(h_degs: np.ndarray, weights: np.ndarray, bins: int = 36) -> List[Tuple[float, float]]:
    if h_degs.size == 0:
        return []

    hist, edges = np.histogram(
        (h_degs % 360.0).astype(np.float32),
        bins=bins,
        range=(0, 360),
        weights=weights.astype(np.float32)
    )

    peaks = [
        (0.5 * (edges[i] + edges[i + 1]), float(hist[i]))
        for i in range(1, len(hist) - 1)
        if hist[i] > hist[i - 1] and hist[i] > hist[i + 1]
    ]

    total = sum(p[1] for p in peaks) or 1.0

    return [(p[0], p[1] / total) for p in peaks]


def weighted_kmeans(
    features: np.ndarray,
    sample_weight: np.ndarray,
    k: int,
    random_state: int = 0
) -> np.ndarray:

    n_samples = features.shape[0]

    if k <= 1 or n_samples == 0:
        return np.zeros((n_samples,), dtype=np.int32)

    km = MiniBatchKMeans(
        n_clusters=min(k, n_samples),
        batch_size=2048,
        max_iter=100,
        n_init=10,
        random_state=random_state
    )

    try:
        return km.fit_predict(
            features.astype(np.float32),
            sample_weight=sample_weight.astype(np.float32)
        ).astype(np.int32)
    except TypeError:
        return km.fit_predict(features.astype(np.float32)).astype(np.int32)


def extract_via_pipeline_1_kmeans(
    image_rgb: np.ndarray,
    mask: np.ndarray
) -> List[ColorSwatch]:

    lab8_full = rgb_u8_to_lab8(image_rgb)

    bg_black = bg_black_ratio_lab(lab8_full, mask)

    core = core_garment_mask(
        mask,
        erode_px=int(
            P1_ERODE_PX_BASE
            + (1 if bg_black >= 0.50 else 0)
            + (1 if bg_black >= 0.75 else 0)
        )
    )

    if not core.any():
        core = mask.copy()

    L8 = lab8_full[..., 0].astype(np.float32)
    a8 = lab8_full[..., 1].astype(np.float32)
    b8 = lab8_full[..., 2].astype(np.float32)

    a0 = a8 - 128.0
    b0 = b8 - 128.0

    edge = masked_edge_density(L8, mask)
    black_cov = true_black_coverage(lab8_full, mask)

    weights_map = np.clip(
        cv2.distanceTransform((mask.astype(np.uint8) * 255), cv2.DIST_L2, 3).astype(np.float32) / 3.0,
        0.35,
        1.0
    )

    bn_mask, bn_frac = bright_neutral_cluster(L8, a8, b8, mask)
    patch_mask = white_patch_mask(L8, a8, b8, mask)

    patch_frac = float(patch_mask.sum()) / (float(mask.sum()) + 1e-6)

    if patch_mask.any():
        weights_map[patch_mask] *= 0.55

    if bn_mask.any():
        weights_map[bn_mask] *= 0.70

    bw_trigger, _, white_prop_bw = neutral_bimodal_black_white(L8, a8, b8, mask, weights_map)

    if (
        bool(bw_trigger and white_prop_bw >= 0.03 and (patch_frac + bn_frac) >= 0.006)
        or bool((bn_frac + patch_frac) >= 0.025 and black_cov >= 0.20)
    ) and not P1_DISABLE_BW:

        bw_sw = resolve_black_white_mode(
            L8.astype(np.uint8),
            a8,
            b8,
            mask,
            weights_map,
            (bn_mask | patch_mask)
        )

        if bw_sw:
            return bw_sw

    core_feats = core & ~((L8 <= 18.0) & (np.hypot(a0, b0) <= 5.0) & core)

    if not core_feats.any():
        core_feats = core

    L_core = L8[core_feats]
    w_core = weights_map[core_feats]
    a_core = a0[core_feats]
    b_core = b0[core_feats]

    spread = float(np.percentile(L_core, 95) - np.percentile(L_core, 5))

    pattern_hint = bool(
        patch_frac >= 0.018
        or edge >= PATTERN_EDGE_THRESHOLD
    )

    chroma_core = np.hypot(a_core, b_core)
    hue_core = _hue_deg_ab(a_core, b_core)

    chromatic_mask = (chroma_core > 12.0) & ~((L_core >= 80.0) & (chroma_core <= 20.0))
    achromatic_mask = ~chromatic_mask

    seeds_lab = []
    tot_w = w_core.sum() + 1e-6

    if np.any(achromatic_mask):
        L_achr = L_core[achromatic_mask]
        w_achr = w_core[achromatic_mask]

        dark_m = L_achr <= 80.0
        if w_achr[dark_m].sum() / tot_w >= 0.005:
            seeds_lab.append([
                weighted_median(L_achr[dark_m], w_achr[dark_m]),
                0.0,
                0.0
            ])

        mid_m = (L_achr > 80.0) & (L_achr < 190.0)
        if w_achr[mid_m].sum() / tot_w >= 0.005:
            seeds_lab.append([
                weighted_median(L_achr[mid_m], w_achr[mid_m]),
                0.0,
                0.0
            ])

        light_m = L_achr >= 190.0
        if w_achr[light_m].sum() / tot_w >= 0.005:
            seeds_lab.append([
                weighted_median(L_achr[light_m], w_achr[light_m]),
                0.0,
                0.0
            ])

    if np.any(chromatic_mask):
        h_chrom = hue_core[chromatic_mask]
        w_chrom = w_core[chromatic_mask]

        hist, edges = np.histogram(h_chrom, bins=72, range=(0, 360), weights=w_chrom)

        sm_hist = np.convolve(
            np.r_[hist[-1], hist, hist[0]],
            np.array([0.15, 0.7, 0.15]),
            mode="same"
        )[1:-1]

        prominence_thresh = max(np.max(sm_hist) * 0.005, 0.01)

        peaks, _ = find_peaks(sm_hist, prominence=prominence_thresh)

        peaks = sorted(peaks, key=lambda p: sm_hist[p], reverse=True)

        for p in peaks:
            peak_h = 0.5 * (edges[p] + edges[p + 1])

            h_dist = np.minimum(
                np.abs(h_chrom - peak_h),
                360.0 - np.abs(h_chrom - peak_h)
            )

            peak_mask = h_dist <= 12.0

            if peak_mask.any() and (w_chrom[peak_mask].sum() / tot_w >= 0.002):
                idx = np.where(chromatic_mask)[0][peak_mask]

                L_peak = L_core[idx]
                w_peak = w_core[idx]

                C_peak = np.hypot(a_core[idx], b_core[idx])

                non_glare = ~(
                    (L_peak >= 82.0)
                    & (C_peak <= 35.0)
                )

                idx = idx[non_glare]
                L_peak = L_core[idx]
                w_peak = w_core[idx]
                C_peak = np.hypot(a_core[idx], b_core[idx])

                if idx.size == 0:
                    continue

                l_spread = float(np.percentile(L_peak, 85) - np.percentile(L_peak, 15))
                peak_weight = float(w_peak.sum() / tot_w)

                if l_spread >= 35.0 and peak_weight >= 0.08:
                    dark_mask = L_peak <= np.percentile(L_peak, 45)
                    light_mask = (
                        (L_peak >= np.percentile(L_peak, 55))
                        & (L_peak <= 82.0)
                    )

                    for tone_mask in [dark_mask, light_mask]:
                        sub_idx = idx[tone_mask]

                        if sub_idx.size > 0 and (w_core[sub_idx].sum() / tot_w >= 0.015):
                            seeds_lab.append([
                                weighted_median(L_core[sub_idx], w_core[sub_idx]),
                                weighted_median(a_core[sub_idx], w_core[sub_idx]),
                                weighted_median(b_core[sub_idx], w_core[sub_idx])
                            ])

                    C_peak = np.hypot(a_core[idx], b_core[idx])

                    vivid_mask = (
                        (L_peak >= np.percentile(L_peak, 55))
                        & (L_peak <= 82.0)
                        & (C_peak >= max(np.percentile(C_peak, 75), 35.0))
                    )

                    sub_idx = idx[vivid_mask]

                    if sub_idx.size > 0 and (w_core[sub_idx].sum() / tot_w >= 0.012):
                        seeds_lab.append([
                            weighted_median(L_core[sub_idx], w_core[sub_idx]),
                            weighted_median(a_core[sub_idx], w_core[sub_idx]),
                            weighted_median(b_core[sub_idx], w_core[sub_idx])
                        ])
                else:
                    seeds_lab.append([
                        weighted_median(L_core[idx], w_core[idx]),
                        weighted_median(a_core[idx], w_core[idx]),
                        weighted_median(b_core[idx], w_core[idx])
                    ])

    if (spread >= 100.0 or edge >= 0.15) and len(seeds_lab) < 2:
        dark_idx = L_core <= np.percentile(L_core, 30)
        light_idx = L_core >= np.percentile(L_core, 70)

        seeds_lab = []

        if dark_idx.any():
            seeds_lab.append([
                weighted_median(L_core[dark_idx], w_core[dark_idx]),
                weighted_median(a_core[dark_idx], w_core[dark_idx]),
                weighted_median(b_core[dark_idx], w_core[dark_idx])
            ])

        if light_idx.any():
            seeds_lab.append([
                weighted_median(L_core[light_idx], w_core[light_idx]),
                weighted_median(a_core[light_idx], w_core[light_idx]),
                weighted_median(b_core[light_idx], w_core[light_idx])
            ])

    if not seeds_lab:
        seeds_lab = [[float(np.median(L_core)), float(np.median(a_core)), float(np.median(b_core))]]

    MAX_INITIAL_SEEDS = 8

    if len(seeds_lab) > MAX_INITIAL_SEEDS:
        seeds_lab = seeds_lab[:MAX_INITIAL_SEEDS]

    k = len(seeds_lab)

    L_scaled = L_core * 0.4
    features = np.stack([L_scaled, a_core, b_core], axis=1)

    init_matrix = np.array(seeds_lab, dtype=np.float32)
    init_matrix[:, 0] *= 0.4

    km = MiniBatchKMeans(
        n_clusters=k,
        init=init_matrix,
        n_init=1,
        batch_size=2048,
        max_iter=100,
        random_state=0
    )

    try:
        labels = km.fit_predict(features.astype(np.float32), sample_weight=w_core.astype(np.float32))
    except TypeError:
        labels = km.fit_predict(features.astype(np.float32))

    clustered = []

    for ci in range(k):
        idx = np.where(labels == ci)[0]

        if idx.size == 0 or float(w_core[idx].sum()) <= 0:
            continue

        p_L = float(np.percentile(L_core[idx], 80))

        a_centered = a_core[idx]
        b_centered = b_core[idx]

        chroma = np.hypot(a_centered, b_centered)
        target_chroma = float(np.percentile(chroma, 80))

        hues = np.arctan2(b_centered, a_centered)
        median_hue = np.arctan2(np.median(np.sin(hues)), np.median(np.cos(hues)))

        p_a = (target_chroma * np.cos(median_hue)) + 128.0
        p_b = (target_chroma * np.sin(median_hue)) + 128.0

        clustered.append(
            ColorSwatch(
                lab=lab8_to_lab100(
                    np.clip(np.round([p_L, p_a, p_b]), 0, 255).astype(np.uint8)
                ),
                proportion=float(w_core[idx].sum() / tot_w)
            )
        )


    clustered = sorted(clustered, key=lambda sw: sw.lab[0])

    res = []

    for c in clustered:
        merged = False

        for r in res:
            L_c, a_c, b_c = c.lab
            L_r, a_r, b_r = r.lab

            C_c = math.hypot(a_c, b_c)
            C_r = math.hypot(a_r, b_r)

            h_c = (math.degrees(math.atan2(b_c, a_c)) + 360.0) % 360.0
            h_r = (math.degrees(math.atan2(b_r, a_r)) + 360.0) % 360.0

            hue_diff = min(abs(h_c - h_r), 360.0 - abs(h_c - h_r))

            both_chromatic = (C_c > 10.0) and (C_r > 10.0)
            both_achromatic = (C_c <= 10.0) and (C_r <= 10.0)
            is_mixed_saturation = (C_c > 10.0) != (C_r > 10.0)

            dist_thresh = MERGE_CIEDE2000_THRESH * 1.5 if c.proportion < 0.04 else MERGE_CIEDE2000_THRESH

            is_perceptual_match = ciede2000(c.lab, r.lab) < dist_thresh
            is_achromatic_glare = both_achromatic and (L_r < 40.0) and (L_c > L_r) and (L_c < 85.0)
            is_chromatic_split = both_chromatic and (hue_diff < 18.0) and (abs(L_c - L_r) < 14.0)
            is_washed_out_glare = is_mixed_saturation and (hue_diff < 20.0) and (abs(L_c - L_r) < 40.0) and (C_c < C_r)

            is_physically_small = c.proportion < 0.08
            is_extreme_flash = (
                (L_r < 40.0)
                and (L_c > 80.0)
                and (C_c < 10.0)
                and (r.proportion > c.proportion * 2.0)
                and is_physically_small
            )

            if (
                is_perceptual_match
                or is_achromatic_glare
                or is_chromatic_split
                or is_washed_out_glare
                or is_extreme_flash
            ):

                if c.proportion > r.proportion:
                    r.lab = c.lab

                r.proportion += c.proportion
                merged = True
                break

        if not merged:
            res.append(c)

    res_filtered = [s for s in res if s.proportion >= 0.02]

    res_filtered = sorted(res_filtered, key=lambda s: s.proportion, reverse=True)

    max_colors = (
        P1_MAX_COLORS_PATTERN
        if (pattern_hint or spread >= 100.0 or edge >= 0.12)
        else P1_MAX_COLORS_SOLID
    )

    res_final = res_filtered[:max_colors]

    if res_final:
        tot_p = sum(s.proportion for s in res_final) + 1e-6

        for s in res_final:
            s.proportion /= tot_p

    return res_final

# =============================================================================
# PIPELINE 2 MATTE/JCH HISTOGRAMS
# =============================================================================

class ColorType(Enum):
    MIXED = 1
    BLACK_AND_WHITE = 2
    COLOR = 3


@dataclass
class JPeak:
    J_value: int
    nb_pixels: int


@dataclass
class HuePeak:
    hue_value: float
    fwhm: float
    left_bound: int
    right_bound: int
    relative_nb_pixels: float


def detect_image_color_type(
    jch_image: np.ndarray,
    threshold_C: int,
    criterium_low_C: float,
    criterium_high_C: float
) -> Tuple[ColorType, np.ndarray, np.ndarray]:

    mask_high_C = jch_image[:, :, 1] > threshold_C
    mask_low_C = jch_image[:, :, 1] <= threshold_C

    low_ratio = np.sum(mask_low_C) / jch_image[:, :, 1].size
    high_ratio = np.sum(mask_high_C) / jch_image[:, :, 1].size

    if low_ratio > criterium_low_C:
        return ColorType.BLACK_AND_WHITE, jch_image[mask_low_C, :], jch_image[mask_high_C, :]

    if high_ratio > criterium_high_C:
        return ColorType.COLOR, jch_image[mask_low_C, :], jch_image[mask_high_C, :]

    return ColorType.MIXED, jch_image[mask_low_C, :], jch_image[mask_high_C, :]


def gray_histogram(
    pixels_low_C: np.ndarray,
    min_histo_gray: int,
    prominence_gray: float
) -> List[JPeak]:

    if pixels_low_C.size == 0:
        return []

    bins = min(64, max(min_histo_gray, 10, len(pixels_low_C[:, 0]) // 500))

    num_pix, bin_edges = np.histogram(
        pixels_low_C[:, 0],
        bins=bins,
        range=(0, 100)
    )

    interior_peaks = find_peaks(
        num_pix,
        prominence=max(prominence_gray * (np.max(num_pix) if len(pixels_low_C[:, 0]) > 0 else 0), 1)
    )[0]

    results = []

    if len(interior_peaks) > 0:
        left_ips, right_ips = peak_widths(num_pix, interior_peaks, rel_height=0.5)[2:]

        for i, p in enumerate(interior_peaks):
            left = max(int(np.floor(left_ips[i])), 0)
            right = min(int(np.ceil(right_ips[i])), len(num_pix) - 1)

            results.append(
                JPeak(
                    J_value=int(round(0.5 * (bin_edges[p + 1] + bin_edges[p]))),
                    nb_pixels=int(np.sum(num_pix[left:right + 1]))
                )
            )

    edge_peaks = []


    if num_pix[0] > num_pix[1] and num_pix[0] > max(prominence_gray * np.max(num_pix), 1):
        edge_peaks.append(0)

    if num_pix[-1] > num_pix[-2] and num_pix[-1] > max(prominence_gray * np.max(num_pix), 1):
        edge_peaks.append(len(num_pix) - 1)

    for p in edge_peaks:
        if p == 0:
            area = int(np.sum(num_pix[0:2]))
        else:
            area = int(np.sum(num_pix[len(num_pix) - 2:len(num_pix)]))

        results.append(
            JPeak(
                J_value=int(round(0.5 * (bin_edges[p + 1] + bin_edges[p]))),
                nb_pixels=area
            )
        )

    return sorted(results, key=lambda jp: jp.nb_pixels, reverse=True)[:5]


def color_histogram(
    pixels_high_C: np.ndarray,
    min_histo_color: int,
    min_rel_pixels: float,
    prominence_color: float
) -> List[HuePeak]:

    if pixels_high_C.size == 0:
        return []

    bins = max(1, min(int(len(pixels_high_C[:, 2]) / 20), min_histo_color))

    num_pix, bining = np.histogram(
        pixels_high_C[:, 2],
        bins=bins,
        range=(0, 360)
    )

    if np.sum(num_pix) <= 0:
        return []

    cy_num = np.concatenate((num_pix[-3:], num_pix, num_pix[:3]))
    cy_h = np.concatenate((bining[1:][-3:] - 360, bining[1:], bining[1:][:3] + 360))

    peaks = find_peaks(cy_num, prominence=prominence_color)[0]

    if len(peaks) == 0:
        return []

    widths, _, left_ips, right_ips = peak_widths(cy_num, peaks, rel_height=0.5)

    results = []

    for p, l, r in zip(peaks, left_ips, right_ips):
        if 3 <= p < len(num_pix) + 3:
            left = int(min(l, r))
            right = int(max(l, r))

            rel = np.sum(cy_num[left:right]) / np.sum(cy_num)

            if rel >= min_rel_pixels:
                results.append(
                    HuePeak(
                        hue_value=cy_h[p] % 360,
                        fwhm=(cy_h[int(r)] - cy_h[int(l)]) % 360,
                        left_bound=left,
                        right_bound=right,
                        relative_nb_pixels=rel
                    )
                )

    return results


def sub_cluster_jch_group(group: np.ndarray, min_px: int = 25) -> List[Tuple[float, float, float, int]]:
    if len(group) == 0:
        return []

    if len(group) < min_px * 2:
        return [
            (
                float(np.percentile(group[:, 0], 85)),
                float(np.percentile(group[:, 1], 85)),
                float(np.median(group[:, 2])),
                len(group)
            )
        ]

    j_vals = group[:, 0]

    hist, bin_edges = np.histogram(j_vals, bins=12, range=(0, 100))

    peaks, _ = find_peaks(hist, prominence=max(np.max(hist) * 0.15, 5.0))

    if len(peaks) == 0:
        return [
            (
                float(np.percentile(group[:, 0], 85)),
                float(np.percentile(group[:, 1], 85)),
                float(np.median(group[:, 2])),
                len(group)
            )
        ]

    results = []

    for p in peaks:
        peak_j = 0.5 * (bin_edges[p] + bin_edges[p + 1])

        sub_mask = np.abs(j_vals - peak_j) <= 12.0
        sub_group = group[sub_mask]

        if len(sub_group) >= min_px:
            avg_j = float(np.percentile(sub_group[:, 0], 90))
            avg_c = float(np.percentile(sub_group[:, 1], 80))
            avg_h = float(
                np.rad2deg(
                    np.arctan2(
                        np.median(np.sin(np.deg2rad(sub_group[:, 2]))),
                        np.median(np.cos(np.deg2rad(sub_group[:, 2])))
                    )
                ) % 360.0
            )

            results.append((avg_j, avg_c, avg_h, len(sub_group)))

    return results


def deduplicate_swatches(
    swatches: List[ColorSwatch],
    de2000_threshold: float = 6.0
) -> List[ColorSwatch]:

    if not swatches:
        return []

    sorted_swatches = sorted(swatches, key=lambda s: s.proportion, reverse=True)
    unique_swatches = []

    for sw in sorted_swatches:
        is_duplicate = False

        for u_sw in unique_swatches:
            dist = ciede2000(sw.lab, u_sw.lab)

            if dist < de2000_threshold:
                u_sw.proportion += sw.proportion
                u_sw.nb_pixels += sw.nb_pixels
                is_duplicate = True
                break

        if not is_duplicate:
            unique_swatches.append(sw)

    return sorted(unique_swatches, key=lambda s: s.proportion, reverse=True)[:MAX_SWATCHES]


def extract_via_pipeline_2_histogram(image_rgb: np.ndarray, mask: np.ndarray) -> List[ColorSwatch]:
    jch_img = convert_to_jch(
        image_rgb[mask]
        .reshape(-1, 3)[:, ::-1]
        .reshape(-1, 1, 3)
        .astype(np.uint8)
    )

    ctype, p_low, p_high = detect_image_color_type(
        jch_img,
        P2_THRESHOLD_C,
        P2_CRITERIUM_LOW_C,
        P2_CRITERIUM_HIGH_C
    )

    j_data = []
    chromatic_clusters = []

    if ctype != ColorType.COLOR:
        j_data = gray_histogram(p_low, P2_MIN_HISTO_GRAY, P2_PROMINENCE_GRAY)

    if ctype != ColorType.BLACK_AND_WHITE:
        for pk in color_histogram(
            p_high,
            P2_MIN_HISTO_COLOR,
            P2_MIN_RELATIVE_PIXELS,
            P2_PROMINENCE_COLOR
        ):

            lower_bound = (pk.hue_value - pk.fwhm * P2_NB_OF_FHWB_COLOR) % 360.0
            upper_bound = (pk.hue_value + pk.fwhm * P2_NB_OF_FHWB_COLOR) % 360.0

            if lower_bound <= upper_bound:
                mask_group = (p_high[:, 2] >= lower_bound) & (p_high[:, 2] <= upper_bound)
            else:
                mask_group = (p_high[:, 2] >= lower_bound) | (p_high[:, 2] <= upper_bound)

            group = p_high[mask_group]

            if len(group) > 0:
                sub_clusters = sub_cluster_jch_group(group, P2_NUMBER_PX_AVERAGE)
                chromatic_clusters.extend(sub_clusters)

    swatches = []

    tot_px = sum(j.nb_pixels for j in j_data) + sum(cnt for _, _, _, cnt in chromatic_clusters) or 1

    for jp in j_data:
        bgr = JCh_to_BGR(jp.J_value, 0, 0)
        lab_val = rgb_tuple_to_lab100(bgr[::-1])

        swatches.append(
            ColorSwatch(
                lab=lab_val,
                proportion=jp.nb_pixels / tot_px,
                jch=(jp.J_value, 0, 0),
                bgr=bgr,
                nb_pixels=jp.nb_pixels
            )
        )

    for avg_j, avg_c, avg_h, cnt in chromatic_clusters:
        bgr = JCh_to_BGR(avg_j, avg_c, avg_h)
        lab_val = rgb_tuple_to_lab100(bgr[::-1])

        swatches.append(
            ColorSwatch(
                lab=lab_val,
                proportion=cnt / tot_px,
                jch=(avg_j, avg_c, avg_h),
                bgr=bgr,
                nb_pixels=cnt
            )
        )

    cleaned_swatches = deduplicate_swatches(swatches, de2000_threshold=5.5)

    filtered_swatches = [sw for sw in cleaned_swatches if sw.proportion >= 0.08]

    if filtered_swatches:
        total_remaining = sum(sw.proportion for sw in filtered_swatches)

        for sw in filtered_swatches:
            sw.proportion = sw.proportion / total_remaining
    else:
        filtered_swatches = cleaned_swatches

    return filtered_swatches[:MAX_SWATCHES]

# =============================================================================
# INTERCEPTORS
# =============================================================================

@dataclass(frozen=True)
class NeonProfile:
    name: str
    h_range: Tuple[int, int]
    rgb_fallback: Tuple[int, int, int]


class NeonColorInterceptor:
    TIER1_MIN_V = 245
    TIER1_MIN_S = 210
    TIER2_MIN_V = 220
    TIER2_MIN_S = 240

    def __init__(self):
        self._neon_profiles = [
            NeonProfile("Neon Red", (0, 4), (255, 45, 45)),
            NeonProfile("Neon Orange", (5, 21), (255, 95, 0)),
            NeonProfile("Neon Yellow", (22, 32), (244, 255, 0)),
            NeonProfile("Neon Lime", (33, 45), (180, 255, 0)),
            NeonProfile("Neon Green", (46, 84), (0, 255, 70)),
            NeonProfile("Neon Cyan", (85, 100), (0, 245, 255)),
            NeonProfile("Neon Blue", (101, 122), (0, 160, 255)),
            NeonProfile("Neon Purple", (123, 155), (180, 60, 255)),
            NeonProfile("Neon Pink", (156, 171), (255, 80, 190)),
            NeonProfile("Neon Red", (172, 180), (255, 45, 45)),
        ]

    def intercept(self, bgr_tuple: Tuple[int, int, int]) -> Optional[Tuple[str, Tuple[int, int, int]]]:
        hsv = cv2.cvtColor(
            np.uint8([[[bgr_tuple[0], bgr_tuple[1], bgr_tuple[2]]]]),
            cv2.COLOR_BGR2HSV
        )[0][0]

        if not (
            (int(hsv[2]) >= self.TIER1_MIN_V and int(hsv[1]) >= self.TIER1_MIN_S)
            or (int(hsv[2]) >= self.TIER2_MIN_V and int(hsv[1]) >= self.TIER2_MIN_S)
        ):
            return None

        for p in self._neon_profiles:
            if p.h_range[0] <= int(hsv[0]) <= p.h_range[1]:
                if p.name == "Neon Yellow" and int(hsv[1]) < 230:
                    return None

                if p.name == "Neon Orange":
                    lab_eval = rgb_tuple_to_lab100(
                        (int(bgr_tuple[2]), int(bgr_tuple[1]), int(bgr_tuple[0]))
                    )

                    C_eval, h_eval = lab_hue_chroma(lab_eval)
                    _, a_eval, b_eval = lab_eval

                    if (
                        int(hsv[1]) < 230
                        or int(hsv[2]) < 225
                        or C_eval < 68.0
                        or a_eval < 32.0
                        or b_eval < 52.0
                        or not (45.0 <= h_eval <= 68.0)
                    ):
                        return None

                if p.name == "Neon Blue" and int(hsv[1]) < 200:
                    return None

                if p.name == "Neon Green" and int(hsv[1]) < 190:
                    return None

                return p.name, p.rgb_fallback

        return None

    def intercept_semantic_assist(
        self,
        lab_tuple: Tuple[float, float, float],
        bgr_tuple: Tuple[int, int, int]
    ) -> Optional[Tuple[str, Tuple[int, int, int]]]:

        hsv = cv2.cvtColor(
            np.uint8([[[bgr_tuple[0], bgr_tuple[1], bgr_tuple[2]]]]),
            cv2.COLOR_BGR2HSV
        )[0][0]

        H = int(hsv[0])
        S = int(hsv[1])
        V = int(hsv[2])

        L, a, b = lab_tuple
        C, lab_h = lab_hue_chroma(lab_tuple)

        if S < 105:
            return None

        if V < 95:
            return None

        if L < 32.0:
            return None

        if C < 28.0:
            return None

        best_match = None
        best_score = float("inf")

        for profile in self._neon_profiles:
            lo, hi = profile.h_range

            expanded_lo = max(0, lo - 6)
            expanded_hi = min(180, hi + 6)

            in_hsv_family = expanded_lo <= H <= expanded_hi

            ref_lab = rgb_tuple_to_lab100(profile.rgb_fallback)
            de = ciede2000(lab_tuple, ref_lab)

            realistic_lab_distance = de <= 24.0

            if profile.name == "Neon Orange":
                realistic_lab_distance = de <= 16.5

                if (
                    S < 185
                    or V < 175
                    or C < 62.0
                    or a < 28.0
                    or b < 48.0
                    or not (45.0 <= lab_h <= 70.0)
                ):
                    continue

            if in_hsv_family and realistic_lab_distance:
                score = de

                if score < best_score:
                    best_score = score
                    best_match = profile

        if best_match is None:
            return None

        return best_match.name, best_match.rgb_fallback


class TrueBlackInterceptor:
    MAX_LUMINANCE = 19.0
    MAX_CHROMA = 6.0

    def intercept(self, lab_tuple: Tuple[float, float, float]) -> Optional[Tuple[str, Tuple[int, int, int]]]:
        L, a, b = lab_tuple
        chroma = math.hypot(a, b)

        if L <= self.MAX_LUMINANCE and chroma <= self.MAX_CHROMA:
            return "True Black", (17, 17, 17)

        return None


class TrueWhiteInterceptor:
    def intercept(self, lab_tuple: Tuple[float, float, float]) -> Optional[Tuple[str, Tuple[int, int, int]]]:
        L, a, b = lab_tuple
        chroma = math.hypot(a, b)

        if L >= 95.0 and chroma <= 7.0:
            return "True White", (246, 246, 246)

        if L >= 90.0 and chroma <= 2.5:
            return "True White", (246, 246, 246)

        return None


@dataclass(frozen=True)
class MetallicProfile:
    name: str
    lab_ref: Tuple[float, float, float]
    canonical_rgb: Tuple[int, int, int]


class MetallicColorInterceptor:
    STRICT_MATERIAL_GATE = False

    METALLIC_MATERIAL_KWS = (
        "metal", "metallic", "metallized", "metalized",
        "iron", "steel", "stainless steel", "chrome",
        "aluminum", "aluminium", "brass", "copper",
        "bronze", "nickel", "silver", "gold",
        "gold tone", "gold-tone", "rose gold", "gunmetal",
        "black nickel", "black stainless", "hardware"
    )

    NON_METALLIC_MATERIAL_KWS = [
    "nylon", "polyester", "Dyneema", "silnylon", "canvas",
    "Cordura", "TPU", "mesh", "plastic", "silicone",
    "rubber", "polycarbonate", "carbon fiber", "fiberglass",
    "PVC", "Hypalon", "neoprene", "EVA foam",
    "wood", "glass", "resin", "fabric"
]

    FAMILY_HINTS = {
        "Silver": (
            "silver", "chrome", "steel", "platinum", "nickel"
        ),
        "Champagne": (
            "champagne", "champagne gold", "pale gold", "light gold", "soft gold"
        ),
        "Gold": (
            "gold", "gold tone", "gold-tone", "yellow gold", "brass"
        ),
        "Rose Gold": (
            "rose gold", "rose-gold", "rosegold", "pink gold", "rose cold"
        ),
        "Copper": (
            "copper",
        ),
        "Bronze": (
            "bronze",
        ),
        "Gunmetal": (
            "gunmetal", "gun metal", "black metal", "dark metal", "steel"
        ),
    }

    def __init__(self):
        self._rules = {
            "Silver": {
                "canonical_rgb": (192, 192, 192),
                "refs": [
                    self._rgb_to_lab100(192, 192, 192),
                    self._rgb_to_lab100(220, 220, 225),
                    self._rgb_to_lab100(143, 143, 142),
                ],
                "tol": 6.0,
                "L": (55.0, 93.0),
                "C": (0.0, 6.5),
                "h": None,
            },
            "Gunmetal": {
                "canonical_rgb": (42, 52, 57),
                "refs": [
                    self._rgb_to_lab100(42, 52, 57),
                    (28.0, -2.0, -4.0),
                    (38.0, 0.0, -4.0),
                ],
                "tol": 5.0,
                "L": (20.0, 46.0),
                "C": (0.0, 7.0),
                "h": None,
            },
            "Gold": {
                "canonical_rgb": (212, 175, 55),
                "refs": [
                    self._rgb_to_lab100(212, 175, 55),
                    (62.0, 7.0, 45.0),
                    (52.0, 9.0, 34.0),
                    (88.0, -1.0, 35.0),
                    (93.0, -2.0, 28.0),
                ],
                "tol": 8.0,
                "L": (50.0, 98.0),
                "C": (20.0, 78.0),
                "h": [(55.0, 118.0)],
            },
            "Rose Gold": {
                "canonical_rgb": (183, 110, 121),
                "refs": [
                    self._rgb_to_lab100(183, 110, 121),
                    (60.0, 24.0, 7.0),
                ],
                "tol": 5.0,
                "L": (45.0, 82.0),
                "C": (18.0, 52.0),
                "h": [(340.0, 360.0), (0.0, 38.0)],
            },
            "Copper": {
                "canonical_rgb": (184, 115, 51),
                "refs": [
                    self._rgb_to_lab100(184, 115, 51),
                    (49.0, 28.0, 36.0),
                ],
                "tol": 5.0,
                "L": (40.0, 76.0),
                "C": (25.0, 72.0),
                "h": [(45.0, 82.0)],
            },
            "Bronze": {
                "canonical_rgb": (139, 111, 78),
                "refs": [
                    self._rgb_to_lab100(139, 111, 78),
                    (58.0, 11.0, 25.0),
                    (48.0, 7.0, 24.0),
                ],
                "tol": 5.0,
                "L": (35.0, 76.0),
                "C": (12.0, 48.0),
                "h": [(45.0, 105.0)],
            },
            "Champagne": {
                "canonical_rgb": (218, 197, 145),
                "refs": [
                    self._rgb_to_lab100(218, 197, 145),
                    self._rgb_to_lab100(247, 231, 206),
                    self._rgb_to_lab100(230, 210, 165),
                    (78.0, 3.0, 24.0),
                    (70.0, 5.0, 22.0),
                    (92.0, -1.0, 25.0),
                ],
                "tol": 7.0,
                "L": (60.0, 98.0),
                "C": (10.0, 48.0),
                "h": [(55.0, 118.0)],
            },
        }

        self._metal_profiles = []

        for name, rule in self._rules.items():
            for ref_lab in rule["refs"]:
                self._metal_profiles.append(
                    MetallicProfile(
                        name=name,
                        lab_ref=ref_lab,
                        canonical_rgb=rule["canonical_rgb"]
                    )
                )

    def _rgb_to_lab100(self, r: int, g: int, b: int) -> Tuple[float, float, float]:
        lab8 = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2Lab)[0][0].astype(np.float32)

        return (
            float(lab8[0] * 100.0 / 255.0),
            float(lab8[1] - 128.0),
            float(lab8[2] - 128.0),
        )

    @staticmethod
    def _contains_any(text: str, terms: Sequence[str]) -> bool:
        text = str(text).lower()

        for term in terms:
            pattern = r"\b" + re.escape(term.lower()) + r"\b"

            if re.search(pattern, text):
                return True

        return False

    @staticmethod
    def _lab_chroma_hue(lab_tuple: Tuple[float, float, float]) -> Tuple[float, float]:
        _, a, b = lab_tuple
        C = math.hypot(a, b)
        h = (math.degrees(math.atan2(b, a)) + 360.0) % 360.0

        return C, h

    @staticmethod
    def _hue_in_ranges(h: float, ranges: Optional[List[Tuple[float, float]]]) -> bool:
        if ranges is None:
            return True

        for lo, hi in ranges:
            if lo <= hi:
                if lo <= h <= hi:
                    return True
            else:
                if h >= lo or h <= hi:
                    return True

        return False

    def _family_allowed_by_text(self, family: str, material_text: str) -> bool:
        material_text = str(material_text).lower().strip()

        has_metallic_finish = self._contains_any(material_text, self.METALLIC_MATERIAL_KWS)
        has_family_hint = self._contains_any(material_text, self.FAMILY_HINTS.get(family, ()))
        has_non_metallic_block = self._contains_any(material_text, self.NON_METALLIC_MATERIAL_KWS)

        if has_non_metallic_block and not has_metallic_finish:
            return False

        if has_metallic_finish:
            return True

        if has_family_hint and not self.STRICT_MATERIAL_GATE:
            return True

        return False

    def _family_from_primary_color_hint(self, row_data: dict) -> Optional[str]:
        hint_text = semantic_text_blob(row_data, COLOR_HINT_COLUMNS)

        if not hint_text:
            return None

        if any(term in hint_text for term in ["rose gold", "rose-gold", "rosegold", "pink gold", "rose cold"]):
            return "Rose Gold"

        if "champagne" in hint_text:
            return "Champagne"

        if "gunmetal" in hint_text or "gun metal" in hint_text:
            return "Gunmetal"

        if any(term in hint_text for term in ["silver", "chrome", "platinum", "nickel", "steel"]):
            return "Silver"

        if "copper" in hint_text:
            return "Copper"

        if "bronze" in hint_text:
            return "Bronze"

        if any(term in hint_text for term in ["gold", "gold tone", "gold-tone", "yellow gold"]):
            return "Gold"

        return None

    def _passes_color_hint_geometry(
        self,
        family: str,
        lab_tuple: Tuple[float, float, float]
    ) -> bool:
        L, a, b = lab_tuple
        C, h = self._lab_chroma_hue(lab_tuple)

        if family == "Silver":
            return 28.0 <= L <= 98.0 and C <= 18.0

        if family == "Gunmetal":
            return 20.0 <= L <= 50.0 and C <= 8.0

        if family == "Gold":
            return 55.0 <= L <= 95.0 and 25.0 <= C <= 80.0 and 65.0 <= h <= 105.0

        if family == "Champagne":
            return 70.0 <= L <= 98.0 and 10.0 <= C <= 40.0 and 65.0 <= h <= 100.0

        if family == "Rose Gold":
            return 50.0 <= L <= 85.0 and 20.0 <= C <= 55.0 and (h >= 340.0 or h <= 35.0)

        if family == "Copper":
            return 40.0 <= L <= 75.0 and 25.0 <= C <= 70.0 and 45.0 <= h <= 75.0

        if family == "Bronze":
            return 35.0 <= L <= 70.0 and 15.0 <= C <= 45.0 and 50.0 <= h <= 95.0

        return False

    def intercept_color_hint_assist(
        self,
        lab_tuple: Tuple[float, float, float],
        is_glossy: bool,
        row_data: dict
    ) -> Optional[Tuple[str, Tuple[int, int, int]]]:
        """
        Semantic color-family metallic assist.
        """
        row_text = str(row_data).lower()
        material_text = material_text_for_row(row_data)

        has_explicit_metal_finish = self._contains_any(material_text, self.METALLIC_MATERIAL_KWS)

        if self._contains_any(material_text, self.NON_METALLIC_MATERIAL_KWS):
            if not has_explicit_metal_finish:
                return None

        semantic_metallic_prior = any_boolish(row_data, METALLIC_FLAG_COLUMNS)

        if not (semantic_metallic_prior or has_explicit_metal_finish or is_glossy):
            return None

        family = self._family_from_primary_color_hint(row_data)

        if family is None:
            return None

        if family not in self._rules:
            return None

        if not self._passes_color_hint_geometry(family, lab_tuple):
            return None

        return family, self._rules[family]["canonical_rgb"]

    def intercept(
        self,
        lab_tuple: Tuple[float, float, float],
        is_glossy: bool,
        row_data
    ) -> Optional[Tuple[str, Tuple[int, int, int]]]:

        row_text = str(row_data).lower()
        material_text = material_text_for_row(row_data)

        if self._contains_any(material_text, self.NON_METALLIC_MATERIAL_KWS):
            if not self._contains_any(material_text, self.METALLIC_MATERIAL_KWS):
                return None

        if not is_glossy:
            return None

        L, a, b = lab_tuple
        C, h = self._lab_chroma_hue(lab_tuple)

        best_name = None
        best_rgb = None
        best_de = float("inf")

        for family, rule in self._rules.items():
            if not self._family_allowed_by_text(family, material_text):
                continue

            L_min, L_max = rule["L"]
            C_min, C_max = rule["C"]

            if not (L_min <= L <= L_max):
                continue

            if not (C_min <= C <= C_max):
                continue

            if not self._hue_in_ranges(h, rule["h"]):
                continue

            for ref_lab in rule["refs"]:
                de = ciede2000(lab_tuple, ref_lab)

                if de < best_de:
                    best_de = de
                    best_name = family
                    best_rgb = rule["canonical_rgb"]

        if best_name is None:
            return None

        if best_de > self._rules[best_name]["tol"]:
            return None

        return best_name, best_rgb

    def intercept_radar_fallback(
        self,
        lab_tuple: Tuple[float, float, float],
        is_glossy: bool,
        row_data
    ) -> Optional[Tuple[str, Tuple[int, int, int]]]:

        row_text = str(row_data).lower()
        material_text = material_text_for_row(row_data)

        if self._contains_any(material_text, self.NON_METALLIC_MATERIAL_KWS):
            if not self._contains_any(material_text, self.METALLIC_MATERIAL_KWS):
                return None

        semantic_metallic_prior = any_boolish(row_data, METALLIC_FLAG_COLUMNS)

        if not is_glossy and not semantic_metallic_prior:
            return None

        text_blob = semantic_text_blob(row_data, COLOR_HINT_COLUMNS)

        warm_hint = any(
            kw in text_blob
            for kw in [
                "champagne", "gold", "gold tone", "gold-tone", "yellow gold",
                "rose gold", "rose-gold", "rosegold", "pink gold", "rose cold",
                "copper", "bronze", "brass",
            ]
        )

        cool_hint = any(
            kw in text_blob
            for kw in [
                "silver", "chrome", "steel", "platinum",
                "nickel", "gunmetal", "gun metal",
            ]
        )

        L, a, b = lab_tuple
        C, h = self._lab_chroma_hue(lab_tuple)

        if cool_hint and not warm_hint:
            candidate_families = ["Silver", "Gunmetal"]
        elif warm_hint and not cool_hint:
            candidate_families = ["Gold", "Champagne", "Rose Gold", "Copper", "Bronze"]
        else:
            candidate_families = ["Silver", "Gunmetal", "Gold", "Champagne", "Rose Gold", "Copper", "Bronze"]

        best_name = None
        best_rgb = None
        best_de = float("inf")

        for family in candidate_families:
            if family not in self._rules:
                continue

            rule = self._rules[family]

            if family == "Silver":
                if not (28.0 <= L <= 98.0):
                    continue
                if C > 18.0:
                    continue
                tol = 10.0

            elif family == "Gunmetal":
                if not (12.0 <= L <= 58.0):
                    continue
                if C > 16.0:
                    continue
                tol = 10.0

            elif family == "Gold":
                if not (42.0 <= L <= 99.0):
                    continue
                if not (6.0 <= C <= 86.0):
                    continue
                if not (50.0 <= h <= 122.0):
                    continue
                tol = 16.0 if warm_hint else 12.0

            elif family == "Champagne":
                if not (55.0 <= L <= 99.0):
                    continue
                if not (3.0 <= C <= 55.0):
                    continue
                if not (50.0 <= h <= 122.0):
                    continue
                tol = 14.0

            elif family == "Rose Gold":
                if not (32.0 <= L <= 88.0):
                    continue
                if not (8.0 <= C <= 62.0):
                    continue
                if not (h >= 335.0 or h <= 45.0):
                    continue
                tol = 14.0

            elif family == "Copper":
                if not (28.0 <= L <= 82.0):
                    continue
                if not (14.0 <= C <= 72.0):
                    continue
                if not (45.0 <= h <= 80.0):
                    continue
                if a < 6.0:
                    continue
                tol = 12.0

            elif family == "Bronze":
                if not (28.0 <= L <= 82.0):
                    continue
                if not (6.0 <= C <= 55.0):
                    continue
                if not (42.0 <= h <= 110.0):
                    continue
                tol = 14.0

            else:
                continue

            for ref_lab in rule["refs"]:
                de = ciede2000(lab_tuple, ref_lab)

                if de <= tol and de < best_de:
                    best_de = de
                    best_name = family
                    best_rgb = rule["canonical_rgb"]

        if best_name is None:
            return None

        return best_name, best_rgb
    
# ============================================================================= 
# SPORT_EQUIPMENT NEUTRAL MASS RECOVERY
# =============================================================================

NEUTRAL_MAX_CHROMA = 12.0
NEUTRAL_MIN_PIXELS = 120

NEUTRAL_BINS = [
    ("True Black",   0.0, 20.0, (17, 17, 17),    0.010),
    ("Charcoal Gray", 20.0, 35.0, (45, 45, 45), 0.015),
    ("Dark Gray",   35.0, 50.0, (80, 80, 80),   0.018),
    ("Gray",        50.0, 72.0, (128, 128, 128), 0.020),
    ("Light Gray",  72.0, 88.0, (190, 190, 190), 0.025),
]

NEUTRAL_CANONICAL_RGB = {
    name: rgb for name, _, _, rgb, _ in NEUTRAL_BINS
}


def swatch_has_neutral_band(swatches, l_min, l_max, chroma_max=NEUTRAL_MAX_CHROMA):
    for sw in swatches:
        L, a, b = sw.lab
        C = math.hypot(a, b)

        if l_min <= L < l_max and C <= chroma_max + 4.0:
            return True

    return False


def recover_neutral_mass_swatches(swatches, image_rgb, raw_mask):
    if raw_mask is None or not raw_mask.any():
        return swatches

    lab_img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    L = lab_img[..., 0] * 100.0 / 255.0
    a = lab_img[..., 1] - 128.0
    b = lab_img[..., 2] - 128.0
    C = np.hypot(a, b)

    neutral_base = raw_mask & (C <= NEUTRAL_MAX_CHROMA)

    if not neutral_base.any():
        return swatches

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    recovered = []
    total_pixels = float(raw_mask.sum() + 1e-6)

    for name, l_min, l_max, canonical_rgb, min_fraction in NEUTRAL_BINS:
        if swatch_has_neutral_band(swatches, l_min, l_max):
            continue

        band_mask = neutral_base & (L >= l_min) & (L < l_max)

        band_mask = cv2.morphologyEx(
            band_mask.astype(np.uint8),
            cv2.MORPH_OPEN,
            kernel,
            iterations=1
        ).astype(bool)

        px_count = int(band_mask.sum())
        fraction = px_count / total_pixels

        if px_count < NEUTRAL_MIN_PIXELS or fraction < min_fraction:
            continue

        rgb_pixels = image_rgb[band_mask]
        median_rgb = np.median(rgb_pixels, axis=0).astype(np.uint8)
        median_rgb_tuple = tuple(int(x) for x in median_rgb)

        recovered.append(
            ColorSwatch(
                lab=rgb_tuple_to_lab100(median_rgb_tuple),
                proportion=float(fraction),
                color_name=name,
                nb_pixels=px_count,
                bgr=(int(median_rgb[2]), int(median_rgb[1]), int(median_rgb[0])),
                _protected=True,
                _preserve_L=True,
            )
        )

    if not recovered:
        return swatches

    recovered_total = min(sum(s.proportion for s in recovered), 0.95)
    existing_total = sum(s.proportion for s in swatches) + 1e-6
    remaining = max(0.0, 1.0 - recovered_total)

    for sw in swatches:
        sw.proportion = float(sw.proportion) / existing_total * remaining

    merged = swatches + recovered
    merged = sorted(merged, key=lambda s: s.proportion, reverse=True)

    return merged[:MAX_SWATCHES]

# =============================================================================
# ORCHESTRATION
# =============================================================================

COLOR_OUTPUT_DEFAULTS: Dict[str, Any] = {
    "color_extraction_status": "PENDING",
    "extracted_hex_colors": "[]",
    "extracted_raw_hexes": "[]",
    "extracted_color_names": "[]",
    "extracted_color_result_types": "[]",
    "extracted_color_results": "[]",
    "dominant_color_result_type": "",
    "extracted_proportions": "[]",
    "color_telemetry": "",
    "extracted_lab_lch": "[]",
    "color_image_source": "",
    "color_reference_path": ""
}


@dataclass
class ColorInterceptors:
    """The four interceptors are stateless after construction; build once per run."""

    neon: NeonColorInterceptor = field(default_factory=NeonColorInterceptor)
    metallic: MetallicColorInterceptor = field(default_factory=MetallicColorInterceptor)
    black: TrueBlackInterceptor = field(default_factory=TrueBlackInterceptor)
    white: TrueWhiteInterceptor = field(default_factory=TrueWhiteInterceptor)
    
    
def needs_optical_review(row):
    return str(row.get("qwen_optical_type", "uncertain")).strip().lower() != "opaque"


def optical_regions(mask):
    ys, xs = np.where(mask)
    width = max(1, round(0.05 * min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return {
        "edge": mask & (distance > 1) & (distance <= width + 1),
        "center": mask & (distance > width + 1),
    }


def extract_optical_candidates(rgb, mask):
    pixels = rgb[mask]
    if not len(pixels):
        return []

    rng = np.random.default_rng(0)
    groups = [rgb[region] for region in optical_regions(mask).values() if region.any()]
    samples = [group[rng.choice(len(group), min(len(group), 5000), replace=False)] for group in groups or [pixels]]
    sample = np.concatenate(samples)
    sample_lab = cv2.cvtColor(sample.astype(np.float32).reshape(-1, 1, 3) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    k = min(5, len(np.unique(sample, axis=0)))
    model = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=1024).fit(sample_lab)
    labs = cv2.cvtColor(pixels.astype(np.float32).reshape(-1, 1, 3) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    labels = model.predict(labs)

    swatches = []
    for label in range(k):
        indices = np.flatnonzero(labels == label)
        if not len(indices):
            continue
        median = np.median(labs[indices], axis=0)
        chosen = indices[np.argmin(np.linalg.norm(labs[indices] - median, axis=1))]
        color = tuple(int(value) for value in pixels[chosen])
        swatches.append(ColorSwatch(
            lab=rgb_tuple_to_lab100(color), proportion=len(indices) / len(pixels),
            bgr=color[::-1], nb_pixels=len(indices),
        ))
    return sorted(swatches, key=lambda sw: sw.proportion, reverse=True)


def extract_colors_for_row(
    row: pd.Series,
    idx: Any,
    interceptors: ColorInterceptors,
    reference_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Extract colors from one sport equipment RGBA cutout, matching the notebook rules."""
    neon_interceptor = interceptors.neon
    metallic_interceptor = interceptors.metallic
    black_interceptor = interceptors.black
    white_interceptor = interceptors.white

    row_data = row.to_dict()
    row_data.update(COLOR_OUTPUT_DEFAULTS)
    optical_review = needs_optical_review(row_data)

    label_value = row_data.get(
        "qwen_label",
        "",
    )

    if (
        pd.isna(label_value)
        or str(label_value).strip().lower()
        in {"", "unknown", "nan"}
    ):
        label_value = row_data.get(
            "item_name",
            "",
        )

    material_value = row_data.get(
        "qwen_material",
        "",
    )

    if (
        pd.isna(material_value)
        or str(material_value).strip().lower()
        in {"", "unknown", "nan"}
    ):
        material_value = ""

    row_data["label"] = (
        str(label_value).strip().lower()
    )
    row_data["verified_material"] = (
        str(material_value).strip().lower()
    )

    row_data["color_extraction_status"] = "PENDING"

    row_data["extracted_hex_colors"] = "[]"
    row_data["extracted_raw_hexes"] = "[]"
    row_data["extracted_color_names"] = "[]"
    row_data["extracted_color_result_types"] = "[]"
    row_data["extracted_color_results"] = "[]"
    row_data["dominant_color_result_type"] = ""
    row_data["extracted_proportions"] = "[]"
    row_data["color_telemetry"] = ""

    if ENABLE_LAB_LCH_OUTPUT:
        row_data["extracted_lab_lch"] = "[]"

    semantic_neon_prior = any_boolish(row_data, NEON_FLAG_COLUMNS)
    semantic_metallic_prior = should_allow_metal(row_data)
    semantic_primary_color_hint = semantic_text_blob(row_data, COLOR_HINT_COLUMNS)

    row_data["semantic_neon_prior"] = semantic_neon_prior
    row_data["semantic_metallic_prior"] = semantic_metallic_prior
    row_data["semantic_primary_color_hint"] = semantic_primary_color_hint


    label = row_data["label"]

    cutout_path_value = row_data.get(
        "cutout_path",
        "",
    )

    if pd.isna(cutout_path_value):
        cutout_path_value = ""

    cutout_path_value = str(
        cutout_path_value
    ).strip()

    cutout_path = (
        Path(cutout_path_value)
        if cutout_path_value
        else None
    )

    if label in NO_COLOR_DETECTION_LABELS:
        row_data["color_extraction_status"] = "SKIPPED_NO_DETECTION"
        return row_data

    if (
        cutout_path is None
        or not cutout_path.is_file()
    ):
         row_data["color_extraction_status"] = "SKIPPED_NO_IMAGE"
         return row_data

    try:
        from PIL import Image

        with Image.open(cutout_path) as source_image:
            image_np = np.array(source_image.convert("RGBA"))
        row_data["color_image_source"] = str(cutout_path.resolve())

        rgb = image_np[..., :3]
        alpha = image_np[..., 3]

        h, w = rgb.shape[:2]

        if h < MIN_VALID_RESOLUTION or w < MIN_VALID_RESOLUTION:
            row_data["color_extraction_status"] = "SKIPPED_LOW_RES"
            return row_data

        raw_mask = alpha > ALPHA_THRESH

        if not raw_mask.any():
            row_data["color_extraction_status"] = "SKIPPED_NO_RAW_MASK"
            return row_data
        
        material_text = material_text_for_row(
            row_data
        )

        is_leather_material = text_contains_any(
            material_text,
            (
                "leather",
                "calfskin",
                "saffiano",
                "suede",
                "patent leather",
                "exotic leather",
                "alligator",
                "crocodile",
            ),
        )

        soft_pixels = ((alpha > ALPHA_THRESH) & (alpha < 245)).sum()
        total_mask_pixels = float(raw_mask.sum() + 1e-6)
        soft_ratio = soft_pixels / total_mask_pixels

        if DYNAMIC_SHRINK_PCT > 0 and not optical_review:
            ys, xs = np.where(raw_mask)

            if len(ys) > 0 and len(xs) > 0:
                short_dim = min(xs.max() - xs.min(), ys.max() - ys.min())
                calc_shrink = int(short_dim * DYNAMIC_SHRINK_PCT)

                if calc_shrink > 0:
                    kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (calc_shrink * 2 + 1, calc_shrink * 2 + 1)
                    )

                    shrunk_mask = cv2.erode(
                        (raw_mask.astype(np.uint8) * 255),
                        kernel,
                        iterations=1
                    ).astype(bool)

                    if shrunk_mask.sum() >= (raw_mask.sum() * 0.60):
                        mask = shrunk_mask
                    else:
                        mask = raw_mask
                else:
                    mask = raw_mask
            else:
                mask = raw_mask
        else:
            mask = raw_mask

        if mask.any() and not optical_review:
            lab_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l_channel = lab_img[..., 0][mask]

            if l_channel.size > 0:
                mask &= (
                    (lab_img[..., 0] >= np.percentile(l_channel, 5))
                    & (lab_img[..., 0] <= np.percentile(l_channel, 98))
                )

        if not mask.any():
            row_data["color_extraction_status"] = "SKIPPED_FILTERED_MASK"
            return row_data

        is_glossy, routing_reason, spread = determine_pipeline_route(row_data)

        row_data["glossy_state"] = is_glossy
        row_data["routing_reason"] = routing_reason

        rgb_for_extraction, lightness_stats = apply_lab_lightness_correction(
            image_rgb=rgb,
            mask=mask,
            enabled=ENABLE_LIGHTNESS_CORRECTION and not optical_review,
            is_glossy=bool(is_glossy)
        )

        row_data["lightness_correction_enabled"] = bool(ENABLE_LIGHTNESS_CORRECTION and not optical_review)
        row_data["lightness_correction_applied"] = bool(lightness_stats.get("applied", False))
        row_data["lightness_correction_telemetry"] = format_lightness_correction_stats(lightness_stats)

        rgb_for_extraction, l_poly_stats = apply_lab_l_polynomial_shift(
            image_rgb=rgb_for_extraction,
            mask=mask,
            enabled=ENABLE_L_VALUE_POLYNOMIAL_SHIFT and not optical_review
        )

        row_data["lightness_polynomial_shift_enabled"] = bool(ENABLE_L_VALUE_POLYNOMIAL_SHIFT and not optical_review)
        row_data["lightness_polynomial_shift_applied"] = bool(l_poly_stats.get("applied", False))
        row_data["lightness_polynomial_shift_telemetry"] = format_lightness_polynomial_stats(l_poly_stats)

        if reference_dir is not None:
            reference_path = reference_dir / f"{idx}_reference.png"
            reference_rgba = np.dstack((rgb_for_extraction, mask.astype(np.uint8) * 255))
            Image.fromarray(reference_rgba).save(reference_path)
            row_data["color_reference_path"] = str(reference_path)

        if optical_review:
            swatches = extract_optical_candidates(rgb, raw_mask)
        else:
            swatches = (
                extract_via_pipeline_1_kmeans(rgb_for_extraction, mask)
                if is_glossy else extract_via_pipeline_2_histogram(rgb_for_extraction, mask)
            )
            swatches = recover_neutral_mass_swatches(
                swatches=swatches, image_rgb=rgb, raw_mask=raw_mask,
            )

        raw_metal_matches = []
        has_colored_metal = False
        has_silver_metal = False
        has_gunmetal = False
        has_true_black = False

        for sw in swatches:
            if optical_review:
                raw_metal_matches.append(None)
                continue

            if sw.lab == (0.0, 0.0, 0.0) and sw.bgr is not None:
                sw.lab = rgb_tuple_to_lab100(sw.rgb)

            if (
                sw.lab[0] <= black_interceptor.MAX_LUMINANCE
                and math.hypot(sw.lab[1], sw.lab[2]) <= black_interceptor.MAX_CHROMA
            ):
                has_true_black = True

            matched_metal = None

            if semantic_metallic_prior:
                matched_metal = metallic_interceptor.intercept_color_hint_assist(
                    sw.lab,
                    is_glossy=is_glossy,
                    row_data=row_data
                )

            if matched_metal is None:
                metal_permission = bool(is_glossy or semantic_metallic_prior)

                matched_metal = metallic_interceptor.intercept(
                    sw.lab,
                    metal_permission,
                    row_data
                )

            if matched_metal is None:
                matched_metal = metallic_interceptor.intercept_radar_fallback(
                    sw.lab,
                    is_glossy=is_glossy,
                    row_data=row_data
                )

            # Matte leather final override
            if matched_metal and (not is_glossy) and is_leather_material:
                matched_metal = None

            if matched_metal and matched_metal[0] == "Gunmetal":
                hint_text = semantic_text_blob(row_data, COLOR_HINT_COLUMNS)
                material_text = material_text_for_row(row_data)

                explicit_gunmetal = any(
                    kw in material_text or kw in hint_text
                    for kw in ["gunmetal", "gun metal", "black metal", "dark metal"]
                )

                if "black" in hint_text and not explicit_gunmetal:
                    matched_metal = None

            raw_metal_matches.append(matched_metal)

            if matched_metal:
                if matched_metal[0] in ["Champagne", "Gold", "Rose Gold", "Copper", "Bronze"]:
                    has_colored_metal = True
                elif matched_metal[0] == "Silver":
                    has_silver_metal = True
                elif matched_metal[0] == "Gunmetal":
                    has_gunmetal = True

        valid_swatches = []
        valid_raw_metals = []

        for sw_idx, sw in enumerate(swatches):
            is_glare_or_bg = False

            L_val, a_val, b_val = sw.lab
            C_val = math.hypot(a_val, b_val)

            if is_glossy and not optical_review and (has_true_black or has_gunmetal):
                if L_val >= 75.0 and C_val <= 12.0 and sw.proportion <= 0.20:
                    is_glare_or_bg = True
                elif L_val >= 92.0 and C_val <= 3.0 and sw.proportion <= 0.65:
                    is_glare_or_bg = True

            if not is_glare_or_bg:
                valid_swatches.append(sw)
                valid_raw_metals.append(raw_metal_matches[sw_idx])

        tot_p = sum(s.proportion for s in valid_swatches) + 1e-6

        for s in valid_swatches:
            s.proportion /= tot_p

        hex_colors = []
        raw_hex_colors = []
        color_names = []
        color_result_types = []
        color_results = []
        proportions = []
        color_telemetry = []
        lab_lch_colors = []

        garment_has_metal = any(m is not None for m in valid_raw_metals)

        for sw_idx, sw in enumerate(valid_swatches):
            original_hex = sw.hex_code
            raw_hex_colors.append(original_hex)

            bgr_eval = (sw.rgb[2], sw.rgb[1], sw.rgb[0])

            matched_name = "Observed Color" if optical_review else None
            matched_metal = None if optical_review else valid_raw_metals[sw_idx]
            gate_used = "Optical Candidate" if optical_review else "True Color"

            if getattr(sw, "_protected", False) and sw.color_name:
                matched_name = str(sw.color_name)

                if matched_name == "True Black":
                    gate_used = "True Black"
                else:
                    gate_used = "Neutral Mass"

                canonical_rgb = NEUTRAL_CANONICAL_RGB.get(matched_name)

                if canonical_rgb:
                    sw.bgr = (canonical_rgb[2], canonical_rgb[1], canonical_rgb[0])

                matched_metal = None

            min_d = float("inf")
            closest_m = "None"

            for p in metallic_interceptor._metal_profiles:
                d = ciede2000(sw.lab, p.lab_ref)

                if d < min_d:
                    min_d = d
                    closest_m = p.name

            if matched_metal:
                metal_text_blob = semantic_text_blob(row_data, COLOR_HINT_COLUMNS)

                warm_metal_hint = any(
                    kw in metal_text_blob
                    for kw in [
                        "champagne", "gold", "gold tone", "gold-tone",
                        "yellow gold", "rose gold", "rose-gold", "rosegold",
                        "pink gold", "rose cold", "copper", "bronze", "brass",
                    ]
                )

                cool_metal_hint = any(
                    kw in metal_text_blob
                    for kw in [
                        "silver", "chrome", "steel", "platinum",
                        "nickel", "gunmetal", "gun metal",
                    ]
                )

                warm_family = matched_metal[0] in [
                    "Champagne", "Gold", "Rose Gold", "Copper", "Bronze"
                ]

                cool_family = matched_metal[0] in ["Silver", "Gunmetal"]

                if warm_family and cool_metal_hint and not warm_metal_hint:
                    matched_metal = None
                elif cool_family and warm_metal_hint and not cool_metal_hint:
                    matched_metal = None
                elif warm_family and has_silver_metal and not warm_metal_hint and sw.proportion < 0.45:
                    matched_metal = None

            # Prevent semantic white / off-white from being converted to Silver.
            hint_text = str(semantic_primary_color_hint).lower()
            L_val, a_val, b_val = sw.lab
            C_val = math.hypot(a_val, b_val)

            is_white_or_light_gray_mass = (
                (L_val >= 88.0 and C_val <= 12.0) or
                (L_val >= 78.0 and C_val <= 5.0)
            )

            if matched_metal and matched_metal[0] == "Silver" and is_white_or_light_gray_mass:
                matched_metal = None

            # Material-driven metal fallback.
            # Allows metallic accents even when primary color hint is black/white/etc.
            L_val, a_val, b_val = sw.lab
            C_val = math.hypot(a_val, b_val)

            hint_text = str(semantic_primary_color_hint).lower()

            is_true_black_candidate = L_val <= 19.0 and C_val <= 6.0
            is_semantic_white_candidate = (
                (L_val >= 88.0 and C_val <= 12.0) or
                (L_val >= 78.0 and C_val <= 5.0)
            )

            if matched_metal and is_semantic_white_candidate:
                matched_metal = None

            if (
                matched_metal is None
                and not optical_review
                and semantic_metallic_prior
                and not is_true_black_candidate
                and not is_semantic_white_candidate
            ):
                material_hint = material_text_for_row(
                    row_data
                )

                if material_hint:
                    metal_row_data = dict(row_data)

                    metal_row_data[
                        "qwen_metallic_type"
                    ] = material_hint

                    matched_metal = metallic_interceptor.intercept_color_hint_assist(
                        sw.lab,
                        is_glossy=is_glossy,
                        row_data=metal_row_data
                    )

                    if matched_metal is None:
                        matched_metal = metallic_interceptor.intercept(
                            sw.lab,
                            True,
                            metal_row_data
                        )

                    if matched_metal is None:
                        matched_metal = metallic_interceptor.intercept_radar_fallback(
                            sw.lab,
                            is_glossy=True,
                            row_data=metal_row_data
                        )

            # Matte leather should not be classified as metallic.
            if (
                matched_metal
                and not is_glossy
                and is_leather_material
            ):
                matched_metal = None

            if matched_metal and (not is_glossy) and is_leather_material:
                matched_metal = None

            # GATE 1: Metallic
            if matched_metal:
                matched_name, canonical_rgb = matched_metal
                sw.bgr = (canonical_rgb[2], canonical_rgb[1], canonical_rgb[0])

                if semantic_metallic_prior and semantic_primary_color_hint:
                    gate_used = "Metal Color Hint"
                elif semantic_metallic_prior:
                    gate_used = "Metal Assist"
                else:
                    gate_used = "Metal"

            # GATE 2: Neon
            if not matched_name:
                matched_neon = neon_interceptor.intercept(bgr_eval)

                if matched_neon is None and semantic_neon_prior:
                    matched_neon = neon_interceptor.intercept_semantic_assist(sw.lab, bgr_eval)

                if matched_neon:
                    matched_name, canonical_rgb = matched_neon
                    sw.bgr = (canonical_rgb[2], canonical_rgb[1], canonical_rgb[0])
                    gate_used = "Neon Assist" if semantic_neon_prior else "Neon"

            # GATE 3: True Black
            if not matched_name:
                matched_black = black_interceptor.intercept(sw.lab)

                if matched_black:
                    matched_name, canonical_rgb = matched_black
                    sw.bgr = (canonical_rgb[2], canonical_rgb[1], canonical_rgb[0])
                    gate_used = "True Black"

            # GATE 4: True White
            if not matched_name:
                matched_white = white_interceptor.intercept(sw.lab)

                if matched_white:
                    hint_text = str(semantic_primary_color_hint).lower()

                    if not garment_has_metal or "white" in hint_text:
                        matched_name, canonical_rgb = matched_white
                        sw.bgr = (canonical_rgb[2], canonical_rgb[1], canonical_rgb[0])
                        gate_used = "True White"

            # GATE 5: True Color
            if not matched_name:
                matched_name = "True Color"
                gate_used = "True Color"

            if gate_used in {"Metal", "Metal Assist", "Metal Color Hint"}:
                color_result_type = "metallic"
            elif gate_used in {"Neon", "Neon Assist"}:
                color_result_type = "neon"
            else:
                color_result_type = "true_color"

            sw.color_name = matched_name

            color_names.append(matched_name)
            color_result_types.append(color_result_type)

            hex_colors.append(sw.hex_code)
            proportions.append(round(float(sw.proportion), 3))

            color_results.append({
                "type": str(color_result_type),
                "name": str(matched_name),
                "gate": str(gate_used),
                "hex_raw": str(original_hex),
                "hex_final": str(sw.hex_code),
                "proportion": round(float(sw.proportion), 4),
            })

            chroma_val = math.hypot(sw.lab[1], sw.lab[2])
            hue_val = (math.degrees(math.atan2(sw.lab[2], sw.lab[1])) + 360.0) % 360.0
            mass_pct = sw.proportion * 100.0

            telemetry_str = (
                f"{original_hex} [{mass_pct:.1f}%] "
                f"(L:{sw.lab[0]:.0f} C:{chroma_val:.1f} h:{hue_val:.0f}°) "
                f"Hint:{semantic_primary_color_hint or 'none'} "
                f"Rdr:{closest_m}@{min_d:.1f} -> FINAL: {matched_name} [{gate_used}]"
            )

            color_telemetry.append(telemetry_str)

            if ENABLE_LAB_LCH_OUTPUT:
                L_lab, a_lab, b_lab = sw.lab
                L_lch, C_lch, h_lch = lab_to_lch_tuple(sw.lab)

                lab_lch_colors.append({
                    "lab": [
                        round(float(L_lab), 3),
                        round(float(a_lab), 3),
                        round(float(b_lab), 3)
                    ],
                    "lch": [
                        round(float(L_lch), 3),
                        round(float(C_lch), 3),
                        round(float(h_lch), 3)
                    ],
                    "hex_raw": str(original_hex),
                    "hex_final": str(sw.hex_code),
                    "proportion": round(float(sw.proportion), 4),
                    "name": str(matched_name),
                    "gate": str(gate_used),
                    "result_type": str(color_result_type),
                })


        row_data["extracted_hex_colors"] = str(hex_colors)
        row_data["extracted_raw_hexes"] = str(raw_hex_colors)
        row_data["extracted_color_names"] = str(color_names)
        row_data["extracted_color_result_types"] = str(color_result_types)
        row_data["extracted_color_results"] = str(color_results)
        row_data["dominant_color_result_type"] = color_result_types[0] if color_result_types else ""
        row_data["extracted_proportions"] = str(proportions)

        if ENABLE_LAB_LCH_OUTPUT:
            row_data["extracted_lab_lch"] = str(lab_lch_colors)

        row_data["is_glossy_material"] = is_glossy
        row_data["routing_logic_used"] = routing_reason
        row_data["color_extraction_status"] = "SUCCESS"
        row_data["color_telemetry"] = " || ".join(color_telemetry)

    except Exception as e:
        error_msg = str(e).replace(",", ";")
        row_data["color_extraction_status"] = f"FAILED_EXCEPTION: {error_msg[:100]}"

        logger.warning("Color extraction error on %s: %s", row_data.get("object_id", idx), error_msg)

    return row_data



def extract_colors_for_df(
    df: pd.DataFrame,
    csv_path: Optional[Path] = None,
    interceptors: Optional[ColorInterceptors] = None,
    reference_dir: Optional[Path] = None
) -> pd.DataFrame:
    """Section 16 orchestration: enrich every row of ``df`` with extracted colours."""
    if df is None or df.empty:
        logger.info("No sport equipment rows to extract colours from.")
        out = df.copy() if df is not None else pd.DataFrame()
        for column, default in COLOR_OUTPUT_DEFAULTS.items():
            if column not in out.columns:
                out[column] = default
        if csv_path is not None:
            out.to_csv(csv_path, index=False)
        return out

    interceptors = interceptors or ColorInterceptors()
    logger.info("Extracting colors for %d sport equipment items...", len(df))

    enriched_rows: List[Dict[str, Any]] = []
    if reference_dir is not None:
        reference_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Color extraction"):
        enriched_rows.append(extract_colors_for_row(row, idx, interceptors, reference_dir=reference_dir))

    result = pd.DataFrame(enriched_rows, index=df.index)
    if csv_path is not None:
        result.to_csv(csv_path, index=False)

    logger.info(
        "Color extraction status: %s",
        result["color_extraction_status"].value_counts(dropna=False).to_dict(),
    )
    return result
