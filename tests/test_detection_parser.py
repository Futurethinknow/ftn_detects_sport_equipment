"""Sport equipment detection parsing without model inference or external services."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from typing import Any

import pytest
from PIL import Image


from ftn_detects_sport_equipment import detection
from ftn_detects_sport_equipment.config import ITEM_COLUMNS, SportEquipmentConfig
from ftn_detects_sport_equipment.detection import detect_sport_equipment_items, parse_sport_equipment_items_output


def generation_result(payload: Any, confidence: float = 0.8) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False)
    return {"text": text, "token_details": [{"text": char, "logprob": math.log(confidence), "start": index, "end": index + 1} for index, char in enumerate(text)]}


def test_parse_sport_equipment_items_output() -> None:
    payload = [["sport equipment", " Black  Treadmill ", "treadmill"], ["sport equipment", "BLACK TREADMILL", "treadmill"]]
    parsed = parse_sport_equipment_items_output(generation_result(payload))
    assert len(parsed) == 1
    assert parsed[0]["sport_equipment_group"] == "sport equipment"
    assert parsed[0]["item_name"] == "black treadmill" and parsed[0]["simple_name"] == "treadmill"
    assert parsed[0]["sport_equipment_group_confidence"] == pytest.approx(0.8)
    assert parsed[0]["item_confidence"] == pytest.approx(0.8)


@pytest.mark.parametrize("payload", [
    [["sport equipment", "exercise bike"]],
    [["sport equipment", "exercise bike", None]],
    {"items": []},
    [["invalid", "rock", "rock"]],
    [["sport equipment", "component", "component"]],
    [["caravan and rv interior", "treadmill", "treadmill"]],
    [["sport equipment", "equipment", "equipment"]],
    [["sport equipment", "gym equipment", "gym equipment"]],
    [["sport equipment", "sports equipment", "sports equipment"]],
])
def test_invalid_detections_are_errors(payload: Any) -> None:
    with pytest.raises(ValueError):
        parse_sport_equipment_items_output(generation_result(payload))
        
        
def test_empty_detection_and_fallback_name() -> None:
    assert parse_sport_equipment_items_output(generation_result([])) == []
    parsed = parse_sport_equipment_items_output(generation_result([["sport equipment", "exercise bike", "gym equipment"]]))
    assert parsed[0]["simple_name"] == "exercise bike"


def test_truncated_reply_with_complete_items_is_rejected() -> None:
    text = '[["sport equipment","exercise bike","exercise bike"],["sport equipment","weight plate","weight plate"'
    with pytest.raises(ValueError):
        parse_sport_equipment_items_output({"text": text, "token_details": []})


def test_truncated_reply_without_complete_item_is_error() -> None:
    with pytest.raises(ValueError):
        parse_sport_equipment_items_output({"text": '[["sport equipment","ex', "token_details": []})


def test_generation_error_is_preserved() -> None:
    with pytest.raises(ValueError, match="CUDA out of memory"):
        parse_sport_equipment_items_output({"text": "", "error": "CUDA out of memory"})


def test_corrupt_image_does_not_discard_valid_images(tmp_path: Path) -> None:
    bad, good = tmp_path / "bad.png", tmp_path / "good.png"
    bad.write_bytes(b"not an image")
    with Image.new("RGB", (20, 20), "red") as image:
        image.save(good)
    generation = generation_result([["sport equipment", "exercise bike", "exercise bike"]])
    qwen = SimpleNamespace(generate_batch=Mock(return_value=[generation]))
    outputs = detection.run_qwen_detection(qwen, [bad, good], SportEquipmentConfig(qwen_batch_size=2))
    assert "Image preparation failed" in outputs[str(bad.resolve())]["error"]
    assert outputs[str(good.resolve())] == generation
    qwen.generate_batch.assert_called_once()
    _, prompts = qwen.generate_batch.call_args.args
    schema = qwen.generate_batch.call_args.kwargs["schema"]
    assert "Include both large training machines and portable sports equipment" in prompts[0]
    assert schema["items"]["prefixItems"][0]["enum"] == ["sport equipment"]
    
    
def test_detection_preserves_source_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "sport_equipment.jpg"
    output = generation_result([["sport equipment", "black treadmill", "treadmill"]])
    monkeypatch.setattr(detection, "run_qwen_detection", lambda *args: {str(path.resolve()): output})
    items, images = detect_sport_equipment_items(None, [path], SportEquipmentConfig())
    assert items.loc[0, "object_number"] == 1 and items.loc[0, "simple_name"] == "treadmill"
    assert items.loc[0, "sam_status"] == "pending" and items.loc[0, "sport_equipment_group"] == "sport equipment"
    assert images.loc[0, "objects_detected"] == 1 and images.loc[0, "status"] == "ok"
    assert set(items.columns) == set(ITEM_COLUMNS) and not any("seconds" in name for name in items)
