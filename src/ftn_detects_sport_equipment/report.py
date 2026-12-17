"""Static HTML reports (notebook sections 17 and 21, made non-interactive).

* :func:`write_detection_gallery_html` — per-image preview with
  sport equipment cards and Qwen attributes (the notebook's HTML gallery).
* :func:`write_color_review_html` — per cutout raw vs final palettes and the
  colours removed by Qwen validation (the notebook's ipywidgets navigator,
  rendered as one scrollable page).

Helper functions are copied from the notebook.
"""

from __future__ import annotations

import ast
import base64
import html
import io
import json
import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


SPORT_EQUIPMENT_ATTRIBUTE_FIELDS = [
    ("Final label", "qwen_label"),
    ("Label confidence", "qwen_label_confidence"),
    ("Group", "sport_equipment_group"),
    ("Group confidence", "sport_equipment_group_confidence"),
    ("Legacy name", "legacy_name"),
    ("Color", "qwen_color"),
    ("Color confidence", "qwen_color_confidence"),
    ("Color type", "qwen_color_type"),
    ("Color type confidence", "qwen_color_type_confidence"),
    ("Material", "qwen_material"),
    ("Material confidence", "qwen_material_confidence"),
    ("Material type", "qwen_material_type"),
    ("Material type confidence", "qwen_material_type_confidence"),
    ("Neon", "qwen_is_neon_raw"),
    ("Neon confidence", "qwen_neon_confidence"),
    ("Metallic", "qwen_is_metallic_raw"),
    ("Metallic confidence", "qwen_metallic_confidence"),
    ("Metallic type", "qwen_metallic_type"),
    ("Metallic type confidence", "qwen_metallic_type_confidence"),
    ("Transparent", "qwen_is_transparent_raw"),
    ("Transparency confidence", "qwen_transparent_confidence"),
    ("Translucent", "qwen_is_translucent_raw"),
    ("Transparency confidence", "qwen_translucent_confidence"),
    ("Pattern type", "qwen_pattern_type"),
    ("Pattern type confidence", "qwen_pattern_type_confidence"),
    ("Pattern", "qwen_pattern"),
    ("Pattern confidence", "qwen_pattern_confidence"),
    ("Texture", "qwen_texture"),
    ("Texture confidence", "qwen_texture_confidence"),
    ("Shape", "qwen_shape"),
    ("Shape confidence", "qwen_shape_confidence"),
]


def canonical_path(value):
    return str(Path(str(value)).resolve())


def pil_to_data_url(image, image_format="JPEG"):
    """Convert a PIL image into an embedded base64 data URL."""
    buffer = io.BytesIO()

    save_image = image

    if image_format == "JPEG":
        save_image = image.convert("RGB")

    save_image.save(
        buffer,
        format=image_format,
        quality=90,
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    mime_type = (
        "image/jpeg"
        if image_format == "JPEG"
        else "image/png"
    )

    return f"data:{mime_type};base64,{encoded}"


def display_value(value):
    """Return a safe human-readable HTML value."""
    if value is None:
        return "Unknown"

    try:
        if pd.isna(value):
            return "Unknown"
    except Exception:
        pass

    text = str(value).strip()

    if text.lower() in {
        "",
        "-",
        "_",
        "nan",
        "none",
        "null",
        "unknown",
    }:
        return "Unknown"

    return html.escape(text)


def display_confidence(value):
    """Format a confidence value between zero and one."""
    try:
        numeric_value = float(value)

        if pd.isna(numeric_value):
            return "Unknown"

        return f"{numeric_value:.2f}"
    except Exception:
        return "Unknown"

def display_boolean(value):
    """Format Python, NumPy, pandas, and string booleans."""
    if value is None:
        return "Unknown"

    try:
        if pd.isna(value):
            return "Unknown"
    except Exception:
        pass

    if isinstance(value, str):
        normalized_value = value.strip().lower()

        if normalized_value in {
            "true",
            "1",
            "yes",
        }:
            return "Yes"

        if normalized_value in {
            "false",
            "0",
            "no",
        }:
            return "No"

        return "Unknown"

    return "Yes" if bool(value) else "No"


def item_pixel_box(item: pd.Series) -> Optional[list[int]]:
    """Read thesport equipment object mask box in source-image pixels."""
    try:
        box = [int(round(float(item.get(f"sam_mask_{axis}_px")))) for axis in ("x1", "y1", "x2", "y2")]
    except (TypeError, ValueError, OverflowError):
        return None
    return box if box[0] < box[2] and box[1] < box[3] else None


def make_item_key(item: pd.Series) -> Optional[tuple[str, int]]:
    """Create a stable key shared by items_df and sport_equipment_df."""
    try:
        image_path = canonical_path(
            item.get("image_path", "")
        )

        item_index = int(
            float(item.get("object_number"))
        )
    except Exception:
        return None

    return (
        image_path,
        item_index,
    )

def make_detection_preview(
    image: Image.Image,
    detected_items: pd.DataFrame,
) -> Image.Image:
    """Draw sport equipment boxes on the source image."""
    preview = image.copy().convert("RGB")
    draw = ImageDraw.Draw(preview)

    colors = [
        (231, 76, 60),
        (52, 152, 219),
        (46, 204, 113),
        (155, 89, 182),
        (243, 156, 18),
        (26, 188, 156),
    ]

    for item_index, (_, item) in enumerate(
        detected_items.iterrows()
    ):
        box = item_pixel_box(item)
        if box is None:
            continue
        x1, y1, x2, y2 = box

        if x2 <= x1 or y2 <= y1:
            continue

        color = colors[item_index % len(colors)]
        label = str(
            item.get("item_name", "item")
        ).strip()

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=max(3, preview.width // 300),
        )

        label_width = max(
            100,
            min(
                preview.width - x1,
                len(label) * 8 + 10,
            ),
        )

        draw.rectangle(
            (
                x1,
                max(0, y1 - 24),
                x1 + label_width,
                y1,
            ),
            fill=color,
        )

        draw.text(
            (x1 + 4, max(0, y1 - 21)),
            label,
            fill="white",
        )

    preview.thumbnail((560, 560))

    return preview


def make_bbox_crop(image: Image.Image, item: pd.Series) -> Optional[Image.Image]:
    """Preview ansport equipment object's source-image mask box when available."""
    box = item_pixel_box(item)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    padding = max(8, round(max(x2 - x1, y2 - y1) * 0.08))
    crop = image.crop((max(0, x1 - padding), max(0, y1 - padding), min(image.width, x2 + padding), min(image.height, y2 + padding))).convert("RGB")
    crop.thumbnail((220, 220))
    return crop


def load_item_preview(image, item):
    """Load the SAM3 cutout or preview its source-image mask box."""
    cutout_path = str(
        item.get("cutout_path", "")
    ).strip()

    if (
        cutout_path
        and cutout_path.lower() != "nan"
        and os.path.isfile(cutout_path)
    ):
        try:
            with Image.open(cutout_path) as cutout:
                rgba = cutout.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    (248, 250, 252, 255),
                )

                background.alpha_composite(rgba)
                preview = background.convert("RGB")
                preview.thumbnail((220, 220))

                return preview
        except Exception:
            pass

    return make_bbox_crop(image, item)


def make_attribute_rows(enriched_item: Optional[pd.Series]) -> str:
    """Create HTML rows from the final Qwen sport equipment analysis."""
    if enriched_item is None:
        return """
        <div style="color: #64748b;">
            Final sport equipment attributes are not available.
        </div>
        """

    rows = []

    for label, column in SPORT_EQUIPMENT_ATTRIBUTE_FIELDS:
        value = display_confidence(enriched_item.get(column)) if column.endswith("_confidence") else display_value(enriched_item.get(column))
        rows.append(
            f"""
            <div style="margin-top: 3px;">
                <span style="color: #64748b;">
                    {html.escape(label)}:
                </span>
                {value}
            </div>
            """
        )

    return "".join(rows)


def make_item_card(
    source_image: Image.Image,
    item: pd.Series,
    enriched_item: Optional[pd.Series] = None,
) -> str:
    """Create a sport equipment visualization card."""
    item_preview = load_item_preview(
        source_image,
        item,
    )

    if item_preview is None:
        return ""

    item_preview_url = pil_to_data_url(
        item_preview,
        image_format="JPEG",
    )

    item_name = display_value(
        item.get("item_name", "Item")
    )

    bbox_text = display_value(item_pixel_box(item))

    sam_status = display_value(
        item.get("sam_status")
    )

    sam_score = display_confidence(
        item.get("sam_score")
    )

    attributes_html = make_attribute_rows(
        enriched_item
    )

    return f"""
    <div style="
        width: 220px;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 10px;
        background: #ffffff;
    ">
        <img
            src="{item_preview_url}"
            alt="{item_name}"
            style="
                width: 100%;
                height: 180px;
                object-fit: contain;
                border-radius: 7px;
                background: #f8fafc;
            "
        >

        <div style="
            margin-top: 8px;
            font-size: 13px;
            color: #1f2937;
            font-weight: 700;
        ">
            {item_name}
        </div>

        <div style="
            margin-top: 4px;
            font-size: 11px;
            color: #6b7280;
            line-height: 1.4;
            word-break: break-word;
        ">
            Object: {display_value(item.get("object_id"))}<br>
            BBox (source pixels): {bbox_text}<br>
            SAM3: {sam_status}<br>
            SAM3 score: {sam_score}
        </div>

        <div style="
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid #e5e7eb;
            font-size: 11px;
            color: #334155;
            line-height: 1.35;
        ">
            {attributes_html}
        </div>
    </div>
    """




def parse_review_list(value):
    if isinstance(value, list):
        return value

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    text = str(value).strip()

    if not text:
        return []

    try:
        parsed = json.loads(text)

        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    try:
        parsed = ast.literal_eval(text)

        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    return []


def is_valid_hex_color(value):
    text = str(value or "").strip()

    if len(text) != 7 or not text.startswith("#"):
        return False

    try:
        int(text[1:], 16)
        return True
    except Exception:
        return False


def safe_hex_color(value):
    text = str(value or "").strip()

    if is_valid_hex_color(text):
        return text

    return "#f5f5f5"


def normalize_review_result_type(
    result_type,
    name="",
    gate="",
):
    combined = " ".join(
        [
            str(result_type or ""),
            str(name or ""),
            str(gate or ""),
        ]
    ).lower()

    if "metal" in combined:
        return "metallic"

    if "neon" in combined:
        return "neon"

    if "black" in combined:
        return "true_black"

    if "white" in combined:
        return "true_white"

    return "true_color"


def get_review_palette(
    row,
    source_column="extracted_color_results",
    use_fallback=True,
):
    results = parse_review_list(
        row.get(
            source_column,
            "[]",
        )
    )

    entries = []

    for result in results:
        if not isinstance(result, dict):
            continue

        name = result.get(
            "name",
            "True Color",
        )

        gate = result.get(
            "gate",
            "True Color",
        )

        result_type = normalize_review_result_type(
            result.get(
                "result_type",
                result.get("type", ""),
            ),
            name=name,
            gate=gate,
        )

        entries.append(
            {
                "candidate_id": result.get(
                    "candidate_id",
                    "",
                ),
                "hex_raw": result.get(
                    "hex_raw",
                    result.get("hex_final", ""),
                ),
                "hex_final": result.get(
                    "hex_final",
                    result.get("hex_raw", ""),
                ),
                "name": name,
                "gate": gate,
                "result_type": result_type,
                "proportion": result.get(
                    "proportion",
                    0.0,
                ),
                "decision_reason": result.get(
                    "decision_reason",
                    "",
                ),
                "decision_confidence": result.get(
                    "decision_confidence",
                    "",
                ),
            }
        )

    if entries or not use_fallback:
        return entries

    raw_hexes = parse_review_list(
        row.get("extracted_raw_hexes", "[]")
    )

    final_hexes = parse_review_list(
        row.get("extracted_hex_colors", "[]")
    )

    names = parse_review_list(
        row.get("extracted_color_names", "[]")
    )

    result_types = parse_review_list(
        row.get(
            "extracted_color_result_types",
            "[]",
        )
    )

    proportions = parse_review_list(
        row.get("extracted_proportions", "[]")
    )

    color_count = max(
        len(raw_hexes),
        len(final_hexes),
        len(names),
        len(result_types),
        len(proportions),
    )

    for color_index in range(color_count):
        name = (
            names[color_index]
            if color_index < len(names)
            else "True Color"
        )

        result_type = (
            result_types[color_index]
            if color_index < len(result_types)
            else "true_color"
        )

        entries.append(
            {
                "candidate_id": f"C{color_index + 1}",
                "hex_raw": (
                    raw_hexes[color_index]
                    if color_index < len(raw_hexes)
                    else ""
                ),
                "hex_final": (
                    final_hexes[color_index]
                    if color_index < len(final_hexes)
                    else ""
                ),
                "name": name,
                "gate": "",
                "result_type": normalize_review_result_type(
                    result_type,
                    name=name,
                ),
                "proportion": (
                    proportions[color_index]
                    if color_index < len(proportions)
                    else 0.0
                ),
                "decision_reason": "",
                "decision_confidence": "",
            }
        )

    return entries


def load_review_cutout(cutout_path):
    path = Path(
        str(cutout_path or "").strip()
    )

    if not path.exists() or not path.is_file():
        return b""

    try:
        with Image.open(path) as source_image:
            rgba = source_image.convert("RGBA")

        white_background = Image.new(
            "RGBA",
            rgba.size,
            "WHITE",
        )

        white_background.alpha_composite(
            rgba
        )

        preview = white_background.convert(
            "RGB"
        )

        preview.thumbnail(
            (520, 520),
            Image.Resampling.LANCZOS,
        )

        canvas = Image.new(
            "RGB",
            (560, 560),
            "WHITE",
        )

        paste_position = (
            (canvas.width - preview.width) // 2,
            (canvas.height - preview.height) // 2,
        )

        canvas.paste(
            preview,
            paste_position,
        )

        buffer = io.BytesIO()
        canvas.save(
            buffer,
            format="PNG",
        )

        return buffer.getvalue()

    except Exception:
        return b""


def format_review_percentage(value):
    try:
        numeric_value = float(value)

        if numeric_value <= 1.0:
            numeric_value *= 100.0

        return f"{numeric_value:.1f}%"

    except Exception:
        return "N/A"


def build_palette_html(
    entries,
    palette_type="current",
):
    is_removed = palette_type == "removed"

    if not entries:
        message = (
            "No colors were removed from this item."
            if is_removed
            else "No current colors are available for this item."
        )

        color = (
            "#475467"
            if is_removed
            else "#b42318"
        )

        return f"""
        <div style="
            padding:16px;
            color:{color};
            background:#f9fafb;
            border:1px solid #eaecf0;
            border-radius:8px;
        ">
            {message}
        </div>
        """

    entry_blocks = []

    for color_index, entry in enumerate(
        entries,
        start=1,
    ):
        raw_hex = safe_hex_color(
            entry.get("hex_raw")
        )

        final_hex = safe_hex_color(
            entry.get("hex_final")
        )

        name = html.escape(
            str(entry.get("name", "True Color"))
        )

        gate = html.escape(
            str(entry.get("gate", ""))
        )

        candidate_id = html.escape(
            str(entry.get("candidate_id", ""))
        )

        result_type = html.escape(
            str(
                entry.get(
                    "result_type",
                    "true_color",
                )
            ).replace("_", " ").upper()
        )

        proportion = format_review_percentage(
            entry.get("proportion", 0.0)
        )

        decision_reason = html.escape(
            str(
                entry.get(
                    "decision_reason",
                    "",
                )
            )
        )

        status_label = (
            "Removed by Qwen"
            if is_removed
            else "Current color"
        )

        status_color = (
            "#b42318"
            if is_removed
            else "#067647"
        )

        border_color = (
            "#fda29b"
            if is_removed
            else "#a6f4c5"
        )

        reason_html = ""

        if decision_reason:
            reason_html = (
                f"<div><b>Reason:</b> "
                f"{decision_reason}</div>"
            )

        candidate_html = ""

        if candidate_id:
            candidate_html = (
                f"<div><b>Candidate:</b> "
                f"{candidate_id}</div>"
            )

        entry_blocks.append(
            f"""
            <div style="
                display:grid;
                grid-template-columns:90px 28px 90px 1fr;
                align-items:center;
                gap:12px;
                padding:14px;
                margin-bottom:10px;
                border:1px solid {border_color};
                border-radius:10px;
                background:#ffffff;
                color:#111111;
            ">
                <div>
                    <div style="
                        width:70px;
                        height:70px;
                        background:{raw_hex};
                        border:1px solid #888888;
                        border-radius:6px;
                    "></div>

                    <div style="
                        font-family:monospace;
                        margin-top:5px;
                    ">
                        {raw_hex}
                    </div>
                </div>

                <div style="
                    font-size:24px;
                    color:#777777;
                ">
                    →
                </div>

                <div>
                    <div style="
                        width:70px;
                        height:70px;
                        background:{final_hex};
                        border:3px solid #333333;
                        border-radius:6px;
                    "></div>

                    <div style="
                        font-family:monospace;
                        margin-top:5px;
                    ">
                        {final_hex}
                    </div>
                </div>

                <div>
                    <div style="
                        font-weight:700;
                        font-size:16px;
                    ">
                        {color_index}. {name}
                    </div>

                    <div style="
                        color:{status_color};
                        font-weight:700;
                        margin:4px 0;
                    ">
                        {status_label}
                    </div>

                    {candidate_html}
                    <div><b>Type:</b> {result_type}</div>
                    <div><b>Original proportion:</b> {proportion}</div>
                    <div><b>Classification:</b> {gate or "True Color"}</div>
                    {reason_html}
                </div>
            </div>
            """
        )

    return "".join(entry_blocks)


def review_value(row, column, default="N/A"):
    value = row.get(column, default)

    try:
        if pd.isna(value):
            return default
    except Exception:
        pass

    text = str(value).strip()

    return text if text else default


# =============================================================================
# WRITERS
# =============================================================================

_PAGE_CSS = """
<style>
  body { margin: 0; background: #f8fafc; font-family: Arial, sans-serif; color: #0f172a; }
  .page { padding: 18px; }
  h1 { font-size: 22px; margin: 0 0 18px; }
</style>
"""


def _wrap_page(title: str, body: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>{_PAGE_CSS}</head>"
        f"<body><div class='page'><h1>{html.escape(title)}</h1>{body}</div></body></html>"
    )


def build_detection_gallery_html(
    image_df: pd.DataFrame,
    items_df: pd.DataFrame,
    sport_equipment_df: Optional[pd.DataFrame] = None,
) -> str:
    """Render source-image previews andsport equipment instance cards."""
    source_images_df = image_df.copy()
    source_items_df = items_df.copy()
    enriched_items_df = sport_equipment_df.copy() if sport_equipment_df is not None else pd.DataFrame()

    enriched_by_item_key = {}
    if not enriched_items_df.empty:
        for _, enriched_row in enriched_items_df.iterrows():
            item_key = make_item_key(enriched_row)
            if item_key is not None:
                enriched_by_item_key[item_key] = enriched_row

    image_paths = []
    if "image_path" in source_images_df.columns:
        image_paths.extend(source_images_df["image_path"].dropna().astype(str).tolist())
    if "image_path" in source_items_df.columns:
        image_paths.extend(source_items_df["image_path"].dropna().astype(str).tolist())
    image_paths = list(dict.fromkeys(canonical_path(path) for path in image_paths if str(path).strip()))

    html_content = """
    <div style="display: flex; flex-direction: column; gap: 28px; background: #f8fafc; padding: 18px; border-radius: 14px;">
    """
    rendered_sections = 0

    for image_path in image_paths:
        if not os.path.isfile(image_path):
            continue
        try:
            with Image.open(image_path) as opened_image:
                source_image = opened_image.convert("RGB")
        except Exception:
            continue

        image_items = source_items_df[source_items_df["image_path"].astype(str).apply(canonical_path) == image_path]
        preview = make_detection_preview(source_image, image_items)
        preview_url = pil_to_data_url(preview)
        preview.close()

        item_cards = []
        for _, item in image_items.iterrows():
            item_key = make_item_key(item)
            enriched_item = enriched_by_item_key.get(item_key) if item_key is not None else None
            item_card = make_item_card(source_image, item, enriched_item)
            if item_card:
                item_cards.append(item_card)
        source_image.close()
        items_html = "".join(item_cards) if item_cards else '<div style="color: #64748b; font-size: 14px;">No sport equipment cutouts are available.</div>'


        html_content += f"""
        <div style="border: 1px solid #cbd5e1; border-radius: 16px; padding: 18px; background: #ffffff;">
            <h2 style="margin: 0 0 18px; color: #0f172a; font-size: 20px;">{html.escape(Path(image_path).name)}</h2>

            <div style="display: flex; gap: 24px; align-items: flex-start;">
                <div style="flex: 0 0 560px; max-width: 44%;">
                    <img src="{preview_url}" alt="Sport equipment detections"
                         style="width: 100%; max-height: 560px; object-fit: contain; border-radius: 10px; background: #f8fafc;">
                </div>
                <div style="flex: 1; min-width: 0;">
                    <h3 style="margin: 0 0 12px; color: #1e3a5f;">Detected sport equipment items</h3>
                    <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start;">{items_html}</div>
                </div>
            </div>
        </div>
        """
        rendered_sections += 1

    return html_content if rendered_sections else ""


def write_detection_gallery_html(
    image_df: pd.DataFrame,
    items_df: pd.DataFrame,
    sport_equipment_df: Optional[pd.DataFrame],
    output_path: str | Path,
) -> Optional[Path]:
    body = build_detection_gallery_html(image_df, items_df, sport_equipment_df)
    if not body:
        logger.info("Detection gallery: no validsport equipment source images were found.")
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_wrap_page("Sport equipment detections", body), encoding="utf-8")
    logger.info("Detection gallery written to %s", output_path)
    return output_path


def _cutout_data_url(cutout_path) -> str:
    png_bytes = load_review_cutout(cutout_path)
    if not png_bytes:
        return ""
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("utf-8")


_PALETTE_HEADER = """
<div style="display:grid; grid-template-columns:90px 28px 90px 1fr; gap:12px; padding:0 14px 8px 14px; color:#222222; font-weight:700;">
    <div>Raw</div><div></div><div>Final</div><div>{last}</div>
</div>
"""


def build_color_review_section(row: pd.Series, position: int, total: int) -> str:
    """One item of the section-21 navigator as a static block."""
    cutout_url = _cutout_data_url(review_value(row, "cutout_path", ""))
    image_html = (
        f'<img src="{cutout_url}" style="width:560px; height:560px; object-fit:contain; background:#fff; border:1px solid #d0d5dd; border-radius:8px;">'
        if cutout_url
        else '<div style="width:560px; height:560px; display:flex; align-items:center; justify-content:center; color:#98a2b3; border:1px dashed #d0d5dd; border-radius:8px;">Cutout not found</div>'
    )

    current_palette_entries = get_review_palette(row, source_column="extracted_color_results", use_fallback=True)
    removed_palette_entries = get_review_palette(row, source_column="qwen_color_validation_removed_colors", use_fallback=False)

    object_id = html.escape(review_value(row, "object_id"))
    item_name = html.escape(review_value(row, "item_name"))
    qwen_label = html.escape(review_value(row, "qwen_label"))
    sport_equipment_group = html.escape(review_value(row, "sport_equipment_group"))
    qwen_color = html.escape(review_value(row, "qwen_color"))
    qwen_material = html.escape(review_value(row, "qwen_material"))
    qwen_color_type = html.escape(review_value(row, "qwen_color_type"))
    extraction_status = html.escape(review_value(row, "color_extraction_status"))
    validation_status = html.escape(review_value(row, "qwen_color_validation_status", "Not validated"))
    routing_reason = html.escape(review_value(row, "routing_reason", review_value(row, "routing_logic_used")))
    source_image = html.escape(Path(review_value(row, "image_path", "N/A")).name)

    return f"""
    <section style="margin-bottom:36px; padding:16px; background:#ffffff; border:1px solid #d0d5dd; border-radius:12px;">
        <div style="color:#111111; padding:12px; margin-bottom:10px; background:#f4f6f8; border:1px solid #d0d5dd; border-radius:8px;">
            <b>Item {position} / {total}</b> &nbsp;|&nbsp; <b>Object:</b> {object_id} &nbsp;|&nbsp; <b>Component:</b> {item_name}
            &nbsp;|&nbsp; <b>Extraction:</b> {extraction_status} &nbsp;|&nbsp; <b>Qwen validation:</b> {validation_status}
        </div>
        <div style="display:flex; gap:24px; align-items:flex-start; flex-wrap:wrap;">
            <div>{image_html}</div>
            <div style="flex:1; min-width:320px;">
                <div style="color:#111111; background:#ffffff; padding:12px;">
                    <div><b>Source image:</b> {source_image}</div>
                    <div><b>Object ID:</b> {object_id}</div>
                    <div><b>Detected item:</b> {item_name}</div>
                    <div><b>Qwen label:</b> {qwen_label}</div>
                    <div><b>Group:</b> {sport_equipment_group}</div>
                    <div><b>Qwen color:</b> {qwen_color}</div>
                    <div><b>Qwen color type:</b> {qwen_color_type}</div>
                    <div><b>Qwen material:</b> {qwen_material}</div>
                    <div><b>Color route:</b> {routing_reason}</div>
                </div>
                <div style="display:grid; grid-template-columns:minmax(0, 1fr) minmax(0, 1fr); gap:24px; align-items:start; margin-top:18px;">
                    <div style="min-width:0; padding:14px; border:1px solid #a6f4c5; border-radius:12px; background:#f6fef9;">
                        <h3 style="color:#067647; margin:0 0 14px 0;">Current Colors</h3>
                        {_PALETTE_HEADER.format(last="Classification")}
                        {build_palette_html(current_palette_entries, palette_type="current")}
                    </div>
                    <div style="min-width:0; padding:14px; border:1px solid #fda29b; border-radius:12px; background:#fffbfa;">
                        <h3 style="color:#b42318; margin:0 0 14px 0;">Colors Removed by Qwen</h3>
                        {_PALETTE_HEADER.format(last="Removal details")}
                        {build_palette_html(removed_palette_entries, palette_type="removed")}
                    </div>
                </div>
            </div>
        </div>
    </section>
    """


def write_color_review_html(sport_equipment_df: pd.DataFrame, output_path) -> Optional[Path]:
    required = {"cutout_path", "color_extraction_status"}
    missing = required - set(sport_equipment_df.columns)
    if missing:
        logger.warning("Color review skipped; missing columns: %s", ", ".join(sorted(missing)))
        return None
    if sport_equipment_df.empty:
        logger.info("Color review skipped; nosport equipment rows.")
        return None

    review_df = sport_equipment_df.reset_index(drop=True)
    total = len(review_df)
    sections = [
        build_color_review_section(row, position, total)
        for position, (_, row) in enumerate(review_df.iterrows(), start=1)
    ]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_wrap_page("Sport equipment color review", "".join(sections)), encoding="utf-8")
    logger.info("Color review written to %s (%d items)", output_path, total)
    return output_path
