"""Sport equipment attribute parsing and source-image preparation."""

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from ftn_detects_sport_equipment.sport_equipment_attributes import (
    QWEN_SPORT_EQUIPMENT_COLUMNS,
    QWEN_STATUS_ERROR,
    QWEN_STATUS_OK,
    default_qwen_sport_equipment_result,
    ensure_qwen_sport_equipment_columns,
    parse_qwen_sport_equipment_response,
)


def generation_result(payload: Any, confidence: float = 0.9) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False)
    logprob = math.log(confidence)
    return {
        "text": text,
        "token_details": [
            {"text": char, "logprob": logprob, "start": index, "end": index + 1}
            for index, char in enumerate(text)
        ],
    }


PAYLOAD = ["Exercise Bike", "black", "solid", "plastic", "glossy", False, True, "silver", "opaque", "tinted", "no", "solid", "solid color", "matte", "cylindrical"]


def test_parse_full_response() -> None:
    result = parse_qwen_sport_equipment_response(generation_result(PAYLOAD), model_id="test/model")

    assert result["qwen_status"] == QWEN_STATUS_OK
    assert result["qwen_model_id"] == "test/model"
    assert result["qwen_label"] == "exercise bike"
    assert result["qwen_label_confidence"] == 0.9
    assert result["qwen_color_confidence"] == 0.9
    assert result["qwen_is_metallic"] is True
    assert result["qwen_is_metallic_raw"] == "true"
    assert result["qwen_is_neon"] is False
    assert result["qwen_pattern"] == "solid"
    assert result["qwen_pattern_type"] == "solid"
    assert result["qwen_error"] == ""


def test_missing_fields_are_rejected() -> None:
    result = parse_qwen_sport_equipment_response(generation_result(PAYLOAD[:-1]), model_id="m")

    assert result["qwen_status"] == QWEN_STATUS_ERROR
    assert result["qwen_label"] == "unknown"
    assert result["qwen_error"] == "Expected a flat JSON array of 15 elements"
    assert result["qwen_model_id"] == "m"


def test_invalid_boolean_is_rejected() -> None:
    payload = PAYLOAD.copy()
    payload[5] = "false"
    result = parse_qwen_sport_equipment_response(generation_result(payload), model_id="m")

    assert result["qwen_status"] == QWEN_STATUS_ERROR
    assert result["qwen_error"] == "Invalid value for attribute: is_neon"


def test_empty_and_garbage_responses() -> None:
    empty = parse_qwen_sport_equipment_response({"text": "", "token_details": []}, model_id="m")
    assert empty["qwen_status"] == QWEN_STATUS_ERROR
    assert empty["qwen_error"]

    garbage = parse_qwen_sport_equipment_response({"text": "not json", "token_details": []}, model_id="m")
    assert garbage["qwen_status"] == QWEN_STATUS_ERROR
    assert garbage["qwen_raw_response"] == "not json"

    invalid_result = parse_qwen_sport_equipment_response("not a generation result", model_id="m")
    assert invalid_result["qwen_status"] == QWEN_STATUS_ERROR
    assert invalid_result["qwen_error"] == "Invalid generation result"


def test_default_result_has_all_columns() -> None:
    result = default_qwen_sport_equipment_result("boom", model_id="m")
    assert set(QWEN_SPORT_EQUIPMENT_COLUMNS) <= set(result)

    df = ensure_qwen_sport_equipment_columns(pd.DataFrame({"cutout_path": ["a"]}))
    assert set(QWEN_SPORT_EQUIPMENT_COLUMNS) <= set(df.columns)
    assert pd.isna(df.loc[0, "qwen_is_neon"])
    
    
def test_confidence_uses_the_matching_json_field() -> None:
    payload = PAYLOAD.copy()
    payload[0], payload[3], payload[4] = "material", "leather", "leather"
    result = generation_result(payload, confidence=0.9)
    start = result["text"].index('"leather"') + 1
    for token in result["token_details"]:
        if start <= token["start"] < start + len("leather"):
            token["logprob"] = math.log(0.6)

    parsed = parse_qwen_sport_equipment_response(result, model_id="test/model")
    assert parsed["qwen_status"] == QWEN_STATUS_OK
    assert parsed["qwen_material_confidence"] == pytest.approx(0.6)
    assert parsed["qwen_material_type_confidence"] == pytest.approx(0.9)  

@pytest.mark.parametrize("column", ["qwen_is_neon", "qwen_is_metallic", "qwen_is_transparent", "qwen_is_translucent"])
def test_unknown_booleans_are_distinct_from_false(column: str) -> None:
    failed = default_qwen_sport_equipment_result("generation failed")
    payload = PAYLOAD.copy()
    payload[5], payload[6], payload[8] = False, False, "opaque"
    valid = parse_qwen_sport_equipment_response(generation_result(payload))
    df = ensure_qwen_sport_equipment_columns(pd.DataFrame([failed, valid]))
    assert pd.isna(df.at[0, column]) and df.at[0, column + "_raw"] == ""
    assert not bool(df.at[1, column]) and df.at[1, column + "_raw"] == "false"
    assert str(df[column].dtype) == "boolean"


def test_generation_error_is_preserved() -> None:
    result = parse_qwen_sport_equipment_response({"text": "", "token_details": [], "error": "CUDA out of memory"}, model_id="m")
    assert result["qwen_status"] == QWEN_STATUS_ERROR
    assert result["qwen_error"] == "CUDA out of memory" and result["qwen_model_id"] == "m"


def test_pattern_family_and_specific_design_are_preserved() -> None:
    payload = PAYLOAD.copy()
    payload[11], payload[12] = "pinstripe", "stripe"
    result = parse_qwen_sport_equipment_response(generation_result(payload))
    assert result["qwen_pattern_type"] == "pinstripe" and result["qwen_pattern"] == "stripe"


def test_attributes_use_scene_and_target(tmp_path: Path) -> None:
    from PIL import Image
    from ftn_detects_sport_equipment.sport_equipment_attributes import process_sport_equipment_df_with_qwen

    cutout = tmp_path / "cutout.png"
    with Image.new("RGBA", (40, 40), "blue") as image:
        image.save(cutout)

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    with Image.new("RGB", (40, 40), "blue") as image:
        image.save(source)
    with Image.new("L", (40, 40), 255) as image:
        image.save(mask)

    def generate(images: list[Any], prompts: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        scene, target = images[0]
        assert scene.getpixel((0, 0)) == (255, 215, 0)
        assert target.getpixel((target.width // 2, target.height // 2)) == (0, 0, 255)
        assert kwargs["schema"]["minItems"] == 15
        assert "visual analyst specializing in gym equipment" in prompts[0]
        return [generation_result(PAYLOAD)]

    qwen = SimpleNamespace(model_id="m", generate_batch=Mock(side_effect=generate))
    rows = pd.DataFrame([{"item_name": "exercise bike", "cutout_path": str(cutout), "image_path": str(source), "mask_path": str(mask)}])
    result = process_sport_equipment_df_with_qwen(rows, qwen)
    assert result.at[0, "qwen_status"] == QWEN_STATUS_OK
    assert result.at[0, "qwen_label"] == "exercise bike" and result.at[0, "legacy_name"] == "no equivalent"
    qwen.generate_batch.assert_called_once()


def test_empty_sport_equipment_results_keep_legacy_column() -> None:
    from ftn_detects_sport_equipment.sport_equipment_attributes import process_sport_equipment_df_with_qwen

    qwen = SimpleNamespace(model_id="m", generate_batch=Mock())
    result = process_sport_equipment_df_with_qwen(pd.DataFrame(), qwen)
    assert result.empty and "legacy_name" in result.columns
    qwen.generate_batch.assert_not_called() 
    
@pytest.mark.parametrize("index,field", [(8, "optical_type"), (9, "material_tint"), (10, "background_visible_through"), (13, "texture"), (14, "shape")])
def test_new_attributes_use_their_own_token_confidence(index, field):
    payload = PAYLOAD.copy()
    result = generation_result(payload)
    start = 0
    for value in payload[:index]:
        literal = json.dumps(value)
        start = result["text"].index(literal, start) + len(literal)
    literal = json.dumps(payload[index])
    start = result["text"].index(literal, start)
    for token in result["token_details"]:
        if start <= token["start"] < start + len(literal):
            token["logprob"] = math.log(0.6)

    parsed = parse_qwen_sport_equipment_response(result)
    key = f"qwen_{field}"
    assert parsed["qwen_status"] == QWEN_STATUS_OK
    assert parsed[key] == payload[index]
    assert parsed[f"qwen_{field}_confidence"] == pytest.approx(0.6)


@pytest.mark.parametrize("index,value", [(8, "false"), (9, 0), (10, True), (13, False), (14, [])])
def test_new_attribute_types_are_strict(index, value):
    payload = PAYLOAD.copy()
    payload[index] = value
    assert parse_qwen_sport_equipment_response(generation_result(payload))["qwen_status"] == QWEN_STATUS_ERROR
