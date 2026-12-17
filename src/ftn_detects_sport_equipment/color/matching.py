"""CAM16-UCS matching against the versioned Lizzy palette and FTN set 5.

Catalog identifiers are labels of the selected Lizzy color, not independent
nearest-neighbour searches. Both query and reference coordinates must use the
platform's CAM16-UCS conversion and viewing conditions.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict

import numpy as np


_FINISH = {"true_color": "regular", "metallics": "metallic"}
_SYSTEMS = ("pantone", "archroma", "csi", "coloro")


def _finish(value):
    value = str(value or "regular").strip().lower()
    return _FINISH.get(value, value)


def _vector(value):
    try:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            return None
        return vector
    except (TypeError, ValueError):
        return None


def _code_key(code):
    match = re.fullmatch(r"(\d+)([NM]?)", str(code), re.IGNORECASE)
    if not match:
        raise ValueError(f"invalid Lizzy color code: {code!r}")
    return int(match.group(1)), match.group(2).upper()


class ColorMatcher:
    """Immutable in-memory references loaded once per worker."""

    def __init__(self, colors, clusters, labels):
        # Rows: (database id, text code, finish, Jab), (cluster id, finish, Jab),
        # and (color id, catalog system, new swatch id, legacy catalog id).
        self.colors = defaultdict(list)
        self.clusters = defaultdict(list)
        self.labels = defaultdict(dict)
        for color_id, code, finish, jab in colors:
            point = _vector(jab)
            pool = _finish(finish)
            if point is not None and pool in ("regular", "neon", "metallic"):
                self.colors[pool].append((int(color_id), str(code), point))
        for cluster_id, finish, jab in clusters:
            point = _vector(jab)
            pool = _finish(finish)
            if point is not None and pool in ("regular", "neon", "metallic"):
                self.clusters[pool].append((int(cluster_id), point))
        for color_id, system, swatch_id, legacy_id in labels:
            if str(system).lower() in _SYSTEMS:
                color_id, system = int(color_id), str(system).lower()
                label = (int(swatch_id), int(legacy_id) if legacy_id is not None else None)
                if system in self.labels[color_id] and self.labels[color_id][system] != label:
                    raise ValueError(f"ambiguous {system} labels for Lizzy color {color_id}")
                self.labels[color_id][system] = label
        for pool in self.colors:
            self.colors[pool].sort(key=lambda row: _code_key(row[1]))
        for pool in self.clusters:
            self.clusters[pool].sort(key=lambda row: row[0])
        if not self.colors["regular"] or not self.clusters["regular"]:
            raise ValueError("CAM16-UCS Lizzy and FTN set 5 regular references are required")
        self.color_points = {pool: np.stack([row[2] for row in rows])
                             for pool, rows in self.colors.items() if rows}
        self.cluster_points = {pool: np.stack([row[1] for row in rows])
                               for pool, rows in self.clusters.items() if rows}
        snapshot = {
            "colors": [[pool, row[0], row[1], row[2].tolist()]
                       for pool in sorted(self.colors) for row in self.colors[pool]],
            "clusters": [[pool, row[0], row[1].tolist()]
                         for pool in sorted(self.clusters) for row in self.clusters[pool]],
            "labels": [[color_id, system, *ids]
                       for color_id, values in sorted(self.labels.items())
                       for system, ids in sorted(values.items())],
        }
        self.fingerprint = hashlib.sha256(json.dumps(
            snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, cur):
        cur.execute("""
            SELECT id, code, color_type, jab_cam16_ucs
              FROM color.colors
             WHERE source = 'csv' AND jab_cam16_ucs IS NOT NULL
             ORDER BY id
        """)
        colors = cur.fetchall()
        cur.execute("""
            SELECT k.cluster_id, k.cluster_type, k.jab_cam16_ucs
              FROM color.clusters k
              JOIN color.cluster_sets s ON s.id = k.cluster_set_id
             WHERE s.id = 5 AND s.code = 'ftn_256' AND k.jab_cam16_ucs IS NOT NULL
             ORDER BY k.cluster_id
        """)
        clusters = cur.fetchall()
        # Active rules may only cover legacy FTN colors. Prefer a rule that has
        # actual Lizzy labels, then the newest cluster-pool draft, as in the API.
        cur.execute("""
            WITH selected AS (
                SELECT DISTINCT ON (sys.code) m.id, sys.code
                  FROM color.system_mappings m
                  JOIN color.systems sys ON sys.id = m.system_id
                 WHERE m.cluster_set_id = 5
                   AND sys.code IN ('pantone', 'archroma', 'csi', 'coloro')
                   AND (m.status = 'active' OR (m.status = 'draft' AND m.method = 'cluster_pool'))
                   AND EXISTS (
                       SELECT 1 FROM color.color_labels l
                       JOIN color.colors c ON c.id = l.color_id AND c.source = 'csv'
                       JOIN color.swatches sw ON sw.id = l.swatch_id AND sw.system_id = m.system_id
                       WHERE l.mapping_id = m.id
                   )
                 ORDER BY sys.code, (m.status = 'active') DESC, m.id DESC
            )
            SELECT l.color_id, selected.code, sw.id, sw.legacy_id
              FROM selected
              JOIN color.color_labels l ON l.mapping_id = selected.id
              JOIN color.swatches sw ON sw.id = l.swatch_id
              JOIN color.colors c ON c.id = l.color_id AND c.source = 'csv'
             ORDER BY l.color_id, selected.code
        """)
        matcher = cls(colors, clusters, cur.fetchall())
        # A partial palette gives plausible but incorrect nearest neighbours.
        # Validate the complete documented reference before processing any item.
        expected = {"regular": 6685, "neon": 90, "metallic": 120}
        actual = {pool: len(matcher.colors[pool]) for pool in expected}
        color_ids = [row[0] for pool in matcher.colors.values() for row in pool]
        codes = [row[1] for pool in matcher.colors.values() for row in pool]
        suffix = {"regular": "", "neon": "N", "metallic": "M"}
        code_types_valid = all(_code_key(code)[1] == suffix[pool]
                               for pool, rows in matcher.colors.items()
                               for _, code, _ in rows)
        cluster_ids = [row[0] for pool in matcher.clusters.values() for row in pool]
        if (actual != expected or len(colors) != sum(expected.values())
                or len(set(color_ids)) != len(color_ids) or len(set(codes)) != len(codes)
                or not code_types_valid):
            raise ValueError(f"incomplete or duplicate CAM16-UCS Lizzy palette: {actual}")
        if (len(clusters) != 256 or len(cluster_ids) != 256
                or len(set(cluster_ids)) != 256):
            raise ValueError("incomplete or duplicate CAM16-UCS FTN set 5 clusters (expected 256)")
        return matcher

    def match(self, jab, finish="regular"):
        """Return independent Lizzy and legacy cluster matches and Lizzy labels.

        The query is rounded to six decimals once; exact-distance ties go to
        the lowest numeric identifier. Missing finish pools fail explicitly.
        """
        query = _vector(jab)
        pool = _finish(finish)
        if query is None:
            raise ValueError("CAM16-UCS Jab must contain three finite values")
        if pool not in ("regular", "neon", "metallic"):
            raise ValueError(f"unknown color finish: {finish!r}")
        colors, clusters = self.colors[pool], self.clusters[pool]
        if not colors or not clusters:
            raise ValueError(f"missing CAM16-UCS reference pool for {pool}")
        query = np.round(query, 6)
        # References are ordered by ID, so argmin preserves the specified tie rule.
        color = colors[int(np.argmin(np.sum((self.color_points[pool] - query) ** 2, axis=1)))]
        cluster = clusters[int(np.argmin(np.sum((self.cluster_points[pool] - query) ** 2, axis=1)))]
        result = {
            "lizzy_color_id": color[1],
            "lizzy_cam16_ucs_distance": round(float(np.linalg.norm(query - color[2])), 4),
            "ftn_cluster_id": cluster[0],
            "ftn_cluster_cam16_ucs_distance": round(float(np.linalg.norm(query - cluster[1])), 4),
        }
        for system in _SYSTEMS:
            swatch_id, legacy_id = self.labels[color[0]].get(system, (None, None))
            result[f"{system}_swatch_id"] = swatch_id
            result[f"{system}_id"] = legacy_id
        return result
