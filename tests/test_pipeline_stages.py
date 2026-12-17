"""Stage selection and CSV resumption without models or external services."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import pytest
from PIL import Image

from ftn_detects_sport_equipment.cli import build_parser, config_from_args
from ftn_detects_sport_equipment.config import ITEM_COLUMNS, SportEquipmentConfig
from ftn_detects_sport_equipment.pipeline import SportEquipmentPipeline, STAGES


@pytest.mark.parametrize("argv,expected", [
    ([], ["detect", "segment", "attributes", "report"]),
    (["--with-colors"], ["detect", "segment", "attributes", "colors", "report"]),
    (["--with-validation"], STAGES),
    (["--from-stage", "report"], ["report"]),
    (["--from-stage", "colors"], ["colors", "report"]),
    (["--to-stage", "colors"], ["detect", "segment", "attributes", "colors"]),
    (["--to-stage", "attributes"], ["detect", "segment", "attributes"]),
    (["--no-reports"], ["detect", "segment", "attributes"]),
    (["--with-colors", "--skip-validation"], ["detect", "segment", "attributes", "colors", "report"]),
])
def test_cli_stage_selection(monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: list[str]) -> None:
    # Do not let a developer's environment change the stage defaults under test.
    monkeypatch.setenv("SPORT_EQUIPMENT_COLOR_EXTRACTION", "false")
    monkeypatch.setenv("SPORT_EQUIPMENT_COLOR_VALIDATION", "false")
    monkeypatch.setenv("SPORT_EQUIPMENT_WRITE_REPORTS", "true")
    args = build_parser().parse_args(argv)
    pipeline = SportEquipmentPipeline(config_from_args(args))
    called = []
    for stage in STAGES:
        monkeypatch.setattr(pipeline, stage, lambda stage=stage: called.append(stage))
    state = pipeline.run(from_stage=args.from_stage, to_stage=args.to_stage)
    assert called == expected and state.stages_run == expected


def test_reversed_stage_range_is_rejected() -> None:
    args = build_parser().parse_args([])
    with pytest.raises(ValueError, match="--from-stage must come before --to-stage"):
        SportEquipmentPipeline(SportEquipmentConfig()).run(from_stage="report", to_stage="attributes")


def test_resume_writes_report_without_models(tmp_path: Path) -> None:
    image_path = tmp_path / "sport_equipment.jpg"
    Image.new("RGB", (100, 100), "gray").save(image_path)
    cfg = SportEquipmentConfig(output_root=tmp_path, write_reports=True)
    pd.DataFrame([{"image_path": str(image_path), "status": "ok"}]).to_csv(cfg.image_results_csv, index=False)
    items = pd.DataFrame([{"image_path": str(image_path), "object_id": "image_object_001", "object_number": 1, "item_name": "driver seat", "baby_group": "sport equipment", "baby_group_confidence": 0.8, "cutout_path": str(image_path), "sam_status": "ok:text_only"}])
    items.to_csv(cfg.sam3_results_csv, index=False)
    items.assign(qwen_label="seat").to_csv(cfg.sport_equipment_items_csv, index=False)
    pipeline = SportEquipmentPipeline(cfg)
    pipeline.run(from_stage="report")
    markup = (cfg.report_dir / "detections.html").read_text(encoding="utf-8")
    assert "Detected sport equipment items" in markup and "driver seat" in markup and "Group confidence:" in markup
    assert pipeline.state.sport_equipment_df.at[0, "sport_equipment_group"] == "sport equipment"
    assert pipeline.state.sport_equipment_df.at[0, "sport_equipment_group_confidence"] == 0.8
    assert pipeline._qwen is None and pipeline._sam3 is None
    
    assert not (cfg.output_root / "processing_times.csv").exists()


def test_segment_resumes_original_detections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from ftn_detects_sport_equipment import sam3_segmentation

    cfg = SportEquipmentConfig(output_root=tmp_path)
    detected = pd.DataFrame([dict.fromkeys(ITEM_COLUMNS)]).assign(image_path="a", item_name="driver seat", object_number=1)
    detected.to_csv(cfg.object_detections_csv, index=False)
    segmented = pd.concat([detected] * 3, ignore_index=True).assign(sam_status=["ok:text_only", "duplicate_suppressed", "no_masks"])
    segmented.to_csv(cfg.sam3_results_csv, index=False)
    pipeline = SportEquipmentPipeline(cfg, sam3=object())
    pipeline.state.image_df = pd.DataFrame({"image_path": ["a", "b"]})

    def segment(items: pd.DataFrame, *args: Any, **kwargs: Any) -> pd.DataFrame:
        assert len(items) == 1
        return segmented

    monkeypatch.setattr(sam3_segmentation, "run_sam3_cutouts", segment)
    pipeline.segment()
    assert pipeline.state.image_df["sam_objects_segmented"].tolist() == [1, 0]
    assert pipeline.state.image_df["sam_duplicates_removed"].tolist() == [1, 0]


def test_sam3_suppresses_duplicate_masks_across_component_labels() -> None:
    from ftn_detects_sport_equipment.sam3_segmentation import suppress_duplicate_masks

    mask = np.ones((5, 5), dtype=bool)
    candidates = [
        {"mask": mask, "area": 25, "row": {"item_name": name, "object_id": str(index), "sam_score": score, "item_confidence": 0.8}}
        for index, (name, score) in enumerate((("driver seat", 0.9), ("vehicle seat", 0.8), ("driver seat", 0.7)), start=1)
    ]
    kept = suppress_duplicate_masks(candidates)
    assert [candidate["row"]["object_id"] for candidate in kept] == ["1"]
    assert [candidate["row"]["sam_status"] for candidate in candidates[1:]] == ["duplicate_suppressed"] * 2
    assert [candidate["row"]["sam_duplicate_of"] for candidate in candidates[1:]] == ["1", "1"]
