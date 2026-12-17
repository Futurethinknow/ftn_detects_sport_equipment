"""FTN's sRGB to CAM16 and CAM16-UCS conversion contract."""
from __future__ import annotations

import numpy as np

_WHITE = np.array([95.04559270516715, 100.0, 108.90577507598785])
_RGB_TO_XYZ = np.array([
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
])
_L_A = 64 / (5 * np.pi)


def rgb_to_cam16(rgb):
    """Convert sRGB 0–255 to raw CAM16 JCh and CAM16-UCS Jab.

    Accepts a triple or an array ending in three channels; results have the
    same shape. Keep full precision here and round only at the match boundary.
    """
    from colour import JMh_CAM16_to_CAM16UCS, XYZ_to_CAM16
    from colour.utilities import domain_range_scale

    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim == 0 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError("sRGB must contain finite RGB triples in the range 0–255")
    u = rgb / 255.0
    linear = np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)
    xyz = 100 * (linear @ _RGB_TO_XYZ.T)
    with domain_range_scale("reference"):
        cam = XYZ_to_CAM16(xyz, _WHITE, _L_A, 20, compute_H=False)
        jch = np.stack((cam.J, cam.C, cam.h), axis=-1)
        jab = JMh_CAM16_to_CAM16UCS(np.stack((cam.J, cam.M, cam.h), axis=-1))
    return jch, jab


def cam16_jch_to_rgb(jch):
    """Convert CAM16 JCh to clipped sRGB 0–255 under the same conditions."""
    from colour import CAM16_to_XYZ, CAM_Specification_CAM16
    from colour.utilities import domain_range_scale

    jch = np.asarray(jch, dtype=np.float64)
    if jch.ndim == 0 or jch.shape[-1] != 3 or not np.isfinite(jch).all():
        raise ValueError("CAM16 JCh must contain finite triples")
    with domain_range_scale("reference"):
        xyz = CAM16_to_XYZ(CAM_Specification_CAM16(J=jch[..., 0], C=jch[..., 1], h=jch[..., 2]), _WHITE, _L_A, 20)
    linear = np.clip((xyz / 100) @ np.linalg.inv(_RGB_TO_XYZ).T, 0, 1)
    rgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.clip(rgb * 255, 0, 255)
