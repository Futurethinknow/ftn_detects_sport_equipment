"""CPU color check: scores each swatch's chance of being a shadow/reflection/skin pixel group and decides keep/remove.

Swatches whose score falls in the uncertain band are left to Qwen (see ``color_validation.process_colors_with_qwen``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from .features import item_features, swatch

REMOVE_AREA_CAP = 0.5
DEFAULT_MODEL = Path(__file__).parent / "models" / "sport_equipment_color_check.joblib"


@dataclass
class CheckResult:
    decisions: Dict[str, Dict[str, str]]  # candidate_id -> {classification, confidence, reason}, same shape as Qwen's
    uncertain: bool
    scores: List[float]


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "t", "1", "yes"}


class ColorCheck:
    def __init__(self, model: Any, threshold: float, band: float, version: str):
        self.model, self.threshold, self.band, self.version = model, threshold, band, version

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "ColorCheck":
        path = Path(path) if path else DEFAULT_MODEL
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(joblib.load(path), float(meta["threshold"]), float(meta["band"]), str(meta["version"]))

    def score(self, image, candidates: List[Dict[str, Any]], metallic: Any) -> List[float]:
        cands = [swatch(c["result"]["hex_final"] if c["result"].get("hex_final") else c["result"]["hex_raw"],
                        c["result"]["proportion"], c["result"].get("gate")) for c in candidates]
        if len(cands) < 2:
            return [0.0] * len(cands)
        return [float(p) for p in self.model.predict_proba(np.array(item_features(image, truthy(metallic), cands)))[:, 1]]

    def check(self, image, candidates: List[Dict[str, Any]], metallic: Any) -> CheckResult:
        scores = self.score(image, candidates, metallic)
        shares = [float(c["result"]["proportion"]) for c in candidates]
        removed = decide(scores, shares, self.threshold)
        uncertain = any(abs(s - self.threshold) < self.band and i not in removed_largest(shares) for i, s in enumerate(scores))
        decisions = {}
        for i, cand in enumerate(candidates):
            if i in removed:
                decisions[cand["candidate_id"]] = {"classification": "SHADOW", "confidence": "high",
                                                    "reason": f"cpu_color_check {self.version} score={scores[i]:.2f}"}
            else:
                decisions[cand["candidate_id"]] = {"classification": "KEEP", "confidence": "high",
                                                    "reason": f"cpu_color_check {self.version} score={scores[i]:.2f}"}
        return CheckResult(decisions, uncertain, scores)


def removed_largest(shares: List[float]) -> set:
    return {max(range(len(shares)), key=lambda i: shares[i])} if shares else set()


def decide(scores: List[float], shares: List[float], threshold: float) -> set:
    """Remove the highest-scoring swatches above the threshold; never the largest and never more than half the area."""
    total = sum(shares) or 1.0
    largest = removed_largest(shares)
    removed, area = set(), 0.0
    for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
        if scores[i] < threshold:
            break
        if i in largest:
            continue
        if area + shares[i] / total <= REMOVE_AREA_CAP:
            removed.add(i)
            area += shares[i] / total
    return removed
