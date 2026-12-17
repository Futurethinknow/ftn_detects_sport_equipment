"""Rematch stored sport equipment swatches without downloading images."""

import argparse
import logging

from ftn_detects_sport_equipment import db
from ftn_detects_sport_equipment.color.matching import ColorMatcher
from ftn_detects_sport_equipment.persistence import COLOR_MATCH_COLUMNS, enrich_color_row

COLUMNS = (
    "identity_hex", "cam16_jch", "jab_cam16_ucs", "final_extracted_rgb", "final_extracted_jch",
    *COLOR_MATCH_COLUMNS, "color_matching_version", "color_reference_fingerprint",
)


def rematch(batch_size=1000, force=False, dry_run=False):
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    with db.get_cursor() as cursor:
        matcher = ColorMatcher.load(cursor)

    total = 0
    last = None
    while True:
        with db.get_cursor() as cursor:
            cursor.execute(
                """
                SELECT detection_id, swatch_index, hex_raw, identity_hex, result_type
                FROM detections.sport_equipment_colors
                WHERE (%s::bigint IS NULL OR (detection_id, swatch_index) > (%s, %s))
                  AND (%s OR lizzy_color_id IS NULL)
                ORDER BY detection_id, swatch_index
                LIMIT %s
                FOR UPDATE
                """,
                (last[0] if last else None, last[0] if last else None, last[1] if last else None, force, batch_size),
            )
            rows = cursor.fetchall()
            if not rows:
                return total

            updates = []
            for detection_id, swatch_index, hex_raw, identity_hex, result_type in rows:
                try:
                    swatch = enrich_color_row(
                        {"hex_raw": hex_raw, "identity_hex": identity_hex, "result_type": result_type}, matcher,
                    )
                except ValueError as error:
                    raise ValueError(f"Cannot rematch item {detection_id}, swatch {swatch_index}: {error}") from error
                updates.append((*[swatch[name] for name in COLUMNS], detection_id, swatch_index))

            if not dry_run:
                assignments = ", ".join(f"{name} = %s" for name in COLUMNS)
                cursor.executemany(
                    f"UPDATE detections.sport_equipment_colors SET {assignments} WHERE detection_id = %s AND swatch_index = %s",
                    updates,
                )
            last = rows[-1][:2]
            total += len(rows)
            logging.info("%s %d swatches through item %s, swatch %s", "Checked" if dry_run else "Rematched", total, *last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    rematch(args.batch_size, args.force, args.dry_run)


if __name__ == "__main__":
    main()
