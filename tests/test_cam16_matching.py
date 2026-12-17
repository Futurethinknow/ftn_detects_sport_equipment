import unittest

import numpy as np

from ftn_detects_sport_equipment.color.matching import ColorMatcher


class TestColorMatcher(unittest.TestCase):
    def setUp(self):
        self.matcher = ColorMatcher(
            colors=[
                (2, "2", "regular", [50, 2, 0]),
                (1, "1", "regular", [50, 0, 0]),
                (3, "6686M", "metallic", [50, 0, 0]),
                (4, "6756N", "neon", [50, 0, 0]),
            ],
            clusters=[
                (14, "regular", [50, 1, 0]),
                (3, "regular", [50, 1, 0]),
                (251, "metallic", [50, 0, 0]),
                (258, "neon", [50, 0, 0]),
            ],
            labels=[(1, "pantone", 1000, 100), (1, "coloro", 1001, None),
                    (2, "pantone", 2000, 200), (3, "archroma", 3000, 300)],
        )

    def test_lizzy_and_legacy_cluster_are_independent_and_ties_are_deterministic(self):
        result = self.matcher.match([50, 1, 0], "regular")
        self.assertEqual(result["lizzy_color_id"], "1")
        self.assertEqual(result["lizzy_cam16_ucs_distance"], 1.0)
        self.assertEqual(result["ftn_cluster_id"], 3)
        self.assertEqual(result["ftn_cluster_cam16_ucs_distance"], 0.0)
        self.assertEqual(result["pantone_id"], 100)
        self.assertEqual(result["pantone_swatch_id"], 1000)
        self.assertEqual(result["coloro_swatch_id"], 1001)
        self.assertIsNone(result["coloro_id"])
        self.assertIsNone(result["csi_id"])

    def test_finish_limits_both_pools_and_preserves_special_code(self):
        result = self.matcher.match([50, 0, 0], "metallic")
        self.assertEqual(result["lizzy_color_id"], "6686M")
        self.assertEqual(result["ftn_cluster_id"], 251)
        self.assertEqual(result["archroma_id"], 300)
        self.assertIsNone(result["pantone_id"])
        self.assertEqual(self.matcher.match([50, 0, 0], "neon")["lizzy_color_id"], "6756N")

    def test_nonfinite_input_and_missing_finish_pool_fail(self):
        with self.assertRaises(ValueError):
            self.matcher.match([float("nan"), 0, 0])
        matcher = ColorMatcher([(1, "1", "regular", [0, 0, 0])], [(1, "regular", [0, 0, 0])], [])
        with self.assertRaises(ValueError):
            matcher.match([0, 0, 0], "neon")

    def test_vectorized_search_agrees_with_exhaustive_distance(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(150, 3)) * 20
        matcher = ColorMatcher(
            [(i + 1, str(i + 1), "regular", p) for i, p in enumerate(points)],
            [(i + 1, "regular", p) for i, p in enumerate(points)], [],
        )
        for point in rng.normal(size=(10, 3)) * 20:
            rounded = np.round(point, 6)
            best = min(range(len(points)), key=lambda i: (sum((points[i] - rounded) ** 2), i)) + 1
            result = matcher.match(point)
            self.assertEqual(result["lizzy_color_id"], str(best))
            self.assertEqual(result["ftn_cluster_id"], best)

    def test_loader_rejects_partial_and_duplicate_reference_data(self):
        class Cursor:
            def __init__(self, colors, clusters):
                self.results = iter((colors, clusters, []))

            def execute(self, _query):
                pass

            def fetchall(self):
                return next(self.results)

        colors = [(i, str(i), "regular", [1, 2, 3]) for i in range(1, 6686)]
        colors += [(i, f"{i}N", "neon", [1, 2, 3]) for i in range(6756, 6846)]
        colors += [(i, f"{i}M", "metallic", [1, 2, 3]) for i in range(6686, 6756)]
        colors += [(i, f"{i}M", "metallic", [1, 2, 3]) for i in range(6846, 6896)]
        clusters = [(i, "regular", [1, 2, 3]) for i in range(1, 257)]
        self.assertIsInstance(ColorMatcher.load(Cursor(colors, clusters)), ColorMatcher)
        with self.assertRaisesRegex(ValueError, "Lizzy palette"):
            ColorMatcher.load(Cursor(colors[:-1], clusters))
        with self.assertRaisesRegex(ValueError, "Lizzy palette"):
            ColorMatcher.load(Cursor(colors[:-1] + [colors[-2]], clusters))
        with self.assertRaisesRegex(ValueError, "FTN set 5"):
            ColorMatcher.load(Cursor(colors, clusters[:-1]))
        with self.assertRaisesRegex(ValueError, "FTN set 5"):
            ColorMatcher.load(Cursor(colors, clusters[:-1] + [clusters[-2]]))

    def test_fingerprint_tracks_reference_content_not_row_order(self):
        colors = [(1, "1", "regular", [50, 0, 0]), (2, "2", "regular", [51, 0, 0])]
        clusters = [(1, "regular", [50, 0, 0]), (2, "regular", [51, 0, 0])]
        labels = [(1, "pantone", 100, 10), (2, "coloro", 200, None)]
        fingerprint = ColorMatcher(colors, clusters, labels).fingerprint
        self.assertEqual(fingerprint, ColorMatcher(colors[::-1], clusters[::-1], labels[::-1]).fingerprint)
        self.assertNotEqual(fingerprint, ColorMatcher(colors, clusters, [(1, "pantone", 101, 10), labels[1]]).fingerprint)
        self.assertNotEqual(fingerprint, ColorMatcher(colors, [(1, "regular", [52, 0, 0]), clusters[1]], labels).fingerprint)
        self.assertNotEqual(fingerprint, ColorMatcher([(1, "1", "regular", [49, 0, 0]), colors[1]], clusters, labels).fingerprint)


if __name__ == "__main__":
    unittest.main()
