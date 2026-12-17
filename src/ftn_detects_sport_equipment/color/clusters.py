"""FTN colour-cluster matching helpers.

Vendored from ftn_home_interior_fast.cluster_backfill so the inline colour
writer and the cluster backfill in this project share one implementation
without importing the monorepo.

True Black rows map directly to cluster 167. Metallic and neon rows map their
canonical semantic family to a fixed cluster id (falling back to the nearest
centroid if that id is missing). Every other swatch converts its JCh to
Cartesian J-a-b and takes the nearest non-special centroid.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_JCH_RE = re.compile(r"([-+]?\d*\.?\d+).*?([-+]?\d*\.?\d+).*?([-+]?\d*\.?\d+)")

_METALLIC_CANONICAL_RGB = {
    "silver": (192, 192, 192),
    "gunmetal": (42, 52, 57),
    "gold": (212, 175, 55),
    "rose gold": (183, 110, 121),
    "copper": (184, 115, 51),
    "bronze": (139, 111, 78),
    "champagne": (218, 197, 145),
}

_NEON_CANONICAL_RGB = {
    "neon red": (255, 45, 45),
    "neon orange": (255, 95, 0),
    "neon yellow": (244, 255, 0),
    "neon lime": (180, 255, 0),
    "neon green": (0, 255, 70),
    "neon cyan": (0, 245, 255),
    "neon blue": (0, 160, 255),
    "neon purple": (180, 60, 255),
    "neon pink": (255, 80, 190),
}

_SPECIAL_CLUSTER_IDS = {
    "true black": 167,
    "silver": 251,
    "gunmetal": 252,
    "gold": 253,
    "rose gold": 254,
    "copper": 255,
    "bronze": 256,
    "champagne": 257,
    "neon red": 258,
    "neon orange": 259,
    "neon yellow": 260,
    "neon lime": 261,
    "neon green": 262,
    "neon cyan": 263,
    "neon blue": 264,
    "neon purple": 265,
    "neon pink": 266,
}


def _parse_jch(value) -> Optional[tuple[float, float, float]]:
    """Parse DB text/list JCh payloads into a numeric triple."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))

    match = _JCH_RE.search(str(value))
    if not match:
        return None
    return (float(match.group(1)), float(match.group(2)), float(match.group(3)))


def _jch_to_jab(jch: np.ndarray) -> np.ndarray:
    """Convert JCh polar coordinates to Cartesian J-a-b coordinates."""
    h_rad = np.radians(jch[:, 2])
    return np.column_stack((
        jch[:, 0],
        jch[:, 1] * np.cos(h_rad),
        jch[:, 1] * np.sin(h_rad),
    )).astype(np.float32)


def _rgb_to_jch(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    from colorspacious import cspace_convert

    jch = cspace_convert(list(rgb), "sRGB255", "JCh")
    return (float(jch[0]), float(jch[1]), float(jch[2]))


def _nearest_cluster_ids(points_jab: np.ndarray, cluster_jab: np.ndarray, cluster_ids: list[int]) -> list[int]:
    diff = points_jab[:, np.newaxis, :] - cluster_jab[np.newaxis, :, :]
    dist2 = (diff ** 2).sum(axis=2)
    nearest_idx = dist2.argmin(axis=1)
    return [cluster_ids[i] for i in nearest_idx]


def _load_clusters(cur) -> tuple[np.ndarray, list[int], dict[str, int], set[int]]:
    """Load FTN cluster centroids and semantic special-colour lookup."""
    cur.execute(
        """
        SELECT id, jch
          FROM ftn_clusters
         WHERE jch IS NOT NULL
           AND array_length(jch, 1) >= 3
         ORDER BY id
        """
    )
    rows = cur.fetchall()
    if not rows:
        raise RuntimeError("ftn_clusters returned 0 rows with valid jch; cannot proceed")
    cluster_ids = [r[0] for r in rows]
    cluster_jch = np.array([[r[1][0], r[1][1], r[1][2]] for r in rows], dtype=np.float32)
    cluster_jab = _jch_to_jab(cluster_jch)

    special_lookup: dict[str, int] = {}
    for name, rgb in {**_METALLIC_CANONICAL_RGB, **_NEON_CANONICAL_RGB}.items():
        explicit_cluster_id = _SPECIAL_CLUSTER_IDS.get(name)
        if explicit_cluster_id in cluster_ids:
            special_lookup[name] = explicit_cluster_id
        else:
            point = _jch_to_jab(np.array([_rgb_to_jch(rgb)], dtype=np.float32))
            special_lookup[name] = _nearest_cluster_ids(point, cluster_jab, cluster_ids)[0]

    special_cluster_ids = set(special_lookup.values())
    logger.info("Loaded %d ftn_cluster centroids", len(cluster_ids))
    logger.info("Resolved %d metallic/neon semantic colour names", len(special_lookup))
    return cluster_jab, cluster_ids, special_lookup, special_cluster_ids


def _assign_rows(
    rows: list[tuple],
    cluster_jab: np.ndarray,
    cluster_ids: list[int],
    special_lookup: dict[str, int],
    special_cluster_ids: set[int],
) -> list[tuple[int, int]]:
    """Map swatch rows to cluster ids.

    Each row is (swatch_id, result_type, metallic_color_type, neon_type,
    final_extracted_jch[, color_name[, gate_used]]).
    """
    assignments: list[tuple[int, int]] = []
    true_color_refs: list[tuple[int, tuple[float, float, float]]] = []

    for row in rows:
        swatch_id, result_type, metallic_color_type, neon_type, final_extracted_jch, *extra = row
        color_name = extra[0] if len(extra) >= 1 else None
        gate_used = extra[1] if len(extra) >= 2 else None
        kind = str(result_type or "").strip().lower()

        if (
            str(color_name or "").strip().lower() == "true black"
            or str(gate_used or "").strip().lower() == "true black"
        ):
            assignments.append((swatch_id, _SPECIAL_CLUSTER_IDS["true black"]))
            continue

        if kind == "metallic":
            key = str(metallic_color_type or "").strip().lower()
            if key in special_lookup:
                assignments.append((swatch_id, special_lookup[key]))
                continue

        if kind == "neon":
            key = str(neon_type or "").strip().lower()
            if key in special_lookup:
                assignments.append((swatch_id, special_lookup[key]))
                continue

        parsed = _parse_jch(final_extracted_jch)
        if parsed is not None:
            true_color_refs.append((swatch_id, parsed))

    if true_color_refs:
        true_cluster_ids = []
        true_cluster_points = []
        for cluster_id, point in zip(cluster_ids, cluster_jab):
            if cluster_id not in special_cluster_ids:
                true_cluster_ids.append(cluster_id)
                true_cluster_points.append(point)

        match_cluster_ids = true_cluster_ids or cluster_ids
        match_cluster_jab = (
            np.array(true_cluster_points, dtype=np.float32)
            if true_cluster_points
            else cluster_jab
        )
        points = _jch_to_jab(np.array([ref[1] for ref in true_color_refs], dtype=np.float32))
        nearest = _nearest_cluster_ids(points, match_cluster_jab, match_cluster_ids)
        assignments.extend((swatch_id, cluster_id) for (swatch_id, _), cluster_id in zip(true_color_refs, nearest))

    return assignments


def _fmt_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h}h{m:02d}m"
