"""Nearest colour-catalog IDs (Pantone / Archroma / CSI / Coloro) for swatches.

Vendored from ftn_classifier.color.catalog_ids. Swatches get their catalog ids
at write time so a separate backfill is never required for new rows. The
matching maths lives in ..catalog_math so the inline path and the backfill
path cannot drift apart.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Catalog name -> source table. Order fixes the column order callers get back.
CATALOGS: Tuple[Tuple[str, str], ...] = (
    ("pantone", "pantone_colors"),
    ("archroma", "archroma_colors"),
    ("csi", "csi_colors"),
    ("coloro", "coloro_colors"),
)

# (lab array, id list) per catalog name.
Palettes = Dict[str, Tuple[np.ndarray, List[int]]]


def load_palettes(cur) -> Optional[Palettes]:
    """Load all four catalogs once. Returns None if they are unreadable.

    Returning None rather than raising is deliberate: a missing grant on the
    catalog tables must not stop colour extraction itself. The caller writes
    NULL catalog ids and logs, and pantone_backfill can fill them in later.
    """
    from ..catalog_math import _load_catalog, _load_pantones

    palettes: Palettes = {}
    try:
        lab, ids = _load_pantones(cur, None)
        palettes["pantone"] = (lab, list(ids))
        for name, table in CATALOGS[1:]:
            lab, ids = _load_catalog(cur, table)
            palettes[name] = (lab, list(ids))
    except Exception as exc:                                   # noqa: BLE001
        logger.warning("colour catalogs unavailable, ids will be NULL: %s", exc)
        return None

    logger.info(
        "loaded colour catalogs: %s",
        ", ".join(f"{n}={len(palettes[n][1])}" for n, _ in CATALOGS if n in palettes),
    )
    return palettes


def nearest_ids(
    lab_values: Sequence[Sequence[float]],
    palettes: Optional[Palettes],
    metric: str = "ciede2000",
) -> List[Tuple[Optional[int], ...]]:
    """Map each Lab triple to (pantone_id, archroma_id, csi_id, coloro_id).

    Rows whose Lab is missing or non-finite get all-None.
    """
    n = len(lab_values)
    if not n:
        return []
    if not palettes:
        return [(None, None, None, None)] * n

    from ..catalog_math import _nearest_pantone_ids

    arr = np.asarray(lab_values, dtype=np.float64)
    valid = np.isfinite(arr).all(axis=1) if arr.ndim == 2 and arr.shape[1] == 3 \
        else np.zeros(n, dtype=bool)

    out: List[List[Optional[int]]] = [[None, None, None, None] for _ in range(n)]
    if not valid.any():
        return [tuple(r) for r in out]

    subset = arr[valid]
    positions = np.flatnonzero(valid)

    for col, (name, _table) in enumerate(CATALOGS):
        entry = palettes.get(name)
        if not entry or not len(entry[1]):
            continue
        lab, ids = entry
        try:
            matched = _nearest_pantone_ids(subset, lab, ids, metric=metric)
        except Exception as exc:                               # noqa: BLE001
            logger.warning("%s matching failed, leaving NULL: %s", name, exc)
            continue
        for pos, cid in zip(positions, matched):
            out[pos][col] = cid

    return [tuple(r) for r in out]
