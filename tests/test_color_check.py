from __future__ import annotations

import numpy as np
from PIL import Image

from ftn_detects_sport_equipment.color_check.features import item_features, swatch
from ftn_detects_sport_equipment.color_check.model import ColorCheck, decide


class StubModel:
    """Scores the darkest swatch (lowest L, first feature) as a shadow."""

    def predict_proba(self, X):
        scores = np.where(X[:, 0] < 30, 0.9, 0.05)
        return np.stack([1 - scores, scores], axis=1)


def cutout() -> Image.Image:
    image = Image.new("RGBA", (60, 60), (200, 40, 40, 255))
    image.paste((20, 5, 5, 255), (0, 40, 60, 60))
    return image


def candidates():
    return [
        {"candidate_id": "C1", "original_index": 0, "result": {"hex_final": "#c82828", "proportion": 0.7, "gate": "True Color"}},
        {"candidate_id": "C2", "original_index": 1, "result": {"hex_final": "#140505", "proportion": 0.3, "gate": "True Black"}},
    ]


def test_features_have_same_width_for_every_swatch() -> None:
    cands = [swatch("#c82828", 0.7, "True Color"), swatch("#140505", 0.3, "True Black")]
    feats = item_features(cutout(), False, cands)
    assert len(feats) == 2 and len(feats[0]) == len(feats[1])


def test_check_removes_dark_swatch_and_keeps_largest() -> None:
    check = ColorCheck(StubModel(), threshold=0.5, band=0.1, version="t")
    result = check.check(cutout(), candidates(), False)
    assert result.decisions["C1"]["classification"] == "KEEP"
    assert result.decisions["C2"]["classification"] == "SHADOW" and result.decisions["C2"]["confidence"] == "high"
    assert not result.uncertain


def test_score_near_threshold_is_uncertain() -> None:
    check = ColorCheck(StubModel(), threshold=0.9, band=0.1, version="t")
    assert check.check(cutout(), candidates(), False).uncertain


def test_decide_never_removes_largest_or_more_than_half_the_area() -> None:
    assert decide([0.95, 0.9], [0.7, 0.3], 0.5) == {1}
    assert decide([0.9, 0.95, 0.95], [0.4, 0.35, 0.25], 0.5) == {1}
    assert decide([0.9], [1.0], 0.5) == set()


def test_single_swatch_is_kept() -> None:
    check = ColorCheck(StubModel(), threshold=0.5, band=0.1, version="t")
    result = check.check(cutout(), candidates()[:1], False)
    assert result.decisions["C1"]["classification"] == "KEEP"
