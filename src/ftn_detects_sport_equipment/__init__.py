"""ftn_detects_sport_equipment — sport equipment image pipeline.

Qwen3-VL item detection, SAM3 text-only instance segmentation, Qwen3-VL
item attributes, dual colour extraction (glossy k-means / matte JCh
histograms with neon, metallic, true-black and true-white interceptors) and a
Qwen3-VL spatial colour validation pass.

Ported from ``sport_equipment_qwen_11_12.py``.
"""

__version__ = "0.1.0"
