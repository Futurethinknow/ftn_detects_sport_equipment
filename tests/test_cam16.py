import unittest

import numpy as np

from ftn_detects_sport_equipment.color.cam16 import cam16_jch_to_rgb, rgb_to_cam16


class CAM16Test(unittest.TestCase):
    def test_documented_blue_iolite(self):
        _, jab = rgb_to_cam16([26, 76, 139])
        np.testing.assert_allclose(jab, [34.259196, -3.303335, -23.405955], atol=1e-6)

    def test_batch_round_trip(self):
        rgb = np.array([[26, 76, 139], [255, 0, 0], [0, 0, 0], [255, 255, 255]])
        jch, jab = rgb_to_cam16(rgb)
        self.assertEqual(jab.shape, (4, 3))
        np.testing.assert_allclose(cam16_jch_to_rgb(jch), rgb, atol=1e-5)

    def test_invalid_rgb(self):
        for rgb in ([256, 0, 0], [float("nan"), 0, 0], [1, 2]):
            with self.subTest(rgb=rgb), self.assertRaises(ValueError):
                rgb_to_cam16(rgb)


if __name__ == "__main__":
    unittest.main()
