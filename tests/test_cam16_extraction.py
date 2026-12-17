from types import SimpleNamespace

import numpy as np
import pytest

from ftn_detects_sport_equipment import color_extraction as color_core
from ftn_detects_sport_equipment.color.cam16 import rgb_to_cam16


@pytest.mark.parametrize('module', [color_core])
def test_histogram_jch_uses_cam16_and_inverts(module):
    rgb = np.array([[[26, 76, 139]]], dtype=np.uint8)
    jch = module.convert_to_jch(rgb[:, :, ::-1])[0, 0]
    expected, jab = rgb_to_cam16(rgb[0, 0])
    np.testing.assert_allclose(jch, expected, atol=1e-9)
    np.testing.assert_allclose(jab, [34.259196, -3.303335, -23.405955], atol=1e-6)
    assert module.JCh_to_BGR(*jch) == (139, 76, 26)


@pytest.mark.parametrize('module', [color_core])
def test_histogram_swatch_uses_actual_cielab(monkeypatch, module):
    rgb = np.full((10, 10, 3), 128, dtype=np.uint8)
    mask = np.ones((10, 10), dtype=bool)
    peak = SimpleNamespace(J_value=50, nb_pixels=100)
    monkeypatch.setattr(module, 'detect_image_color_type',
                        lambda *args: (module.ColorType.BLACK_AND_WHITE, [], []))
    monkeypatch.setattr(module, 'gray_histogram', lambda *args: [peak])
    swatch = module.extract_via_pipeline_2_histogram(rgb, mask)[0]
    np.testing.assert_allclose(swatch.lab, module.rgb_tuple_to_lab100(swatch.rgb), atol=1e-9)
    assert abs(swatch.lab[0] - peak.J_value) > 0.01


def test_uses_identity_from_lab_metadata_before_the_raw_hex():
    import pandas as pd
    from unittest.mock import Mock

    from ftn_detects_sport_equipment.persistence import build_color_rows, enrich_color_row

    row = pd.Series({
        "extracted_color_results": [{"hex_raw": "#8a6230", "hex_final": "#202020", "proportion": 1.0}],
        "extracted_lab_lch": [{"lab": [12, 0, 0], "lch": [12, 0, 0], "identity_hex": "#202020"}],
    })
    matcher = Mock(fingerprint="reference")
    matcher.match.return_value = {}
    swatch = enrich_color_row(build_color_rows(row)[0], matcher)

    assert swatch["identity_hex"] == "#202020"
    assert swatch["final_extracted_rgb"] == "138,98,48"
    _, jab = rgb_to_cam16([32, 32, 32])
    np.testing.assert_allclose(matcher.match.call_args.args[0], np.round(jab, 6), atol=1e-6)
