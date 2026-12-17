"""Train the CPU color check from Qwen's stored keep/remove verdicts.

Run where the data is (needs DATABASE_URL and AWS credentials from the worker env):
    python scripts/train_color_check.py --pipeline-version qwen-sport-equipment -v1 --out models/sport_equipment_color_check.joblib

Labels: every swatch of an item whose validation finished ("ok") with at least two swatches; 1 = Qwen removed it.
Features come from the stored swatch hex and the cutout PNG in S3 (ftn_detects_sport_equipment.color_check.features).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import joblib
import numpy as np
import psycopg2
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ftn_detects_sport_equipment.color_check.features import item_features, swatch
from ftn_detects_sport_equipment.color_check.model import decide

ITEM_SQL = """
SELECT i.id, i.image_id, i.crop_s3_key, i.qwen_is_metallic
FROM detections.sport_equipment_items i
WHERE i.engine = 'qwen' AND i.pipeline_version = %s AND i.color_validation_status = 'ok' AND i.crop_s3_key IS NOT NULL
ORDER BY i.id
"""
COLOR_SQL = """
SELECT c.detection_id, c.swatch_index, c.hex_code, c.gate_used, c.proportion_raw, c.removed
FROM detections.sport_equipment_colors c JOIN detections.sport_equipment_items i ON i.id = c.detection_id
WHERE i.engine = 'qwen' AND i.pipeline_version = %s AND i.color_validation_status = 'ok'
ORDER BY c.detection_id, c.swatch_index
"""


def build_dataset(pipeline_version: str, bucket: str, workers: int):
    conn = psycopg2.connect(os.environ["DATABASE_URL"].strip('"'), connect_timeout=15)
    cur = conn.cursor()
    cur.execute("SET statement_timeout = 120000")
    cur.execute(ITEM_SQL, (pipeline_version,))
    items = cur.fetchall()
    cur.execute(COLOR_SQL, (pipeline_version,))
    swatches: dict[int, list] = {}
    for detection_id, index, hex_code, gate, proportion, removed in cur.fetchall():
        swatches.setdefault(detection_id, []).append((index, hex_code, gate, float(proportion), bool(removed)))
    conn.close()
    items = [it for it in items if len(swatches.get(it[0], [])) >= 2]
    print(f"items with >=2 swatches: {len(items)}", flush=True)

    s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-2"))

    def one(item):
        item_id, image_id, key, metallic = item
        rows = swatches[item_id]
        try:
            body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            image = Image.open(io.BytesIO(body))
            cands = [swatch(h, p, g) for _, h, g, p, _ in rows]
            feats = item_features(image, bool(metallic), cands)
        except Exception as error:  # noqa: BLE001
            return item_id, None, str(error)
        return item_id, (image_id, feats, [int(r[4]) for r in rows], [c["p"] for c in cands]), None

    X, y, groups, item_index, shares = [], [], [], [], []
    with ThreadPoolExecutor(workers) as pool:
        for n, (item_id, result, error) in enumerate(pool.map(one, items), 1):
            if result is None:
                print(f"skip item {item_id}: {error}", file=sys.stderr)
                continue
            image_id, feats, labels, p = result
            for f, label in zip(feats, labels):
                X.append(f)
                y.append(label)
                groups.append(image_id)
                item_index.append(item_id)
            shares.append((item_id, p, labels))
            if n % 200 == 0:
                print(f"features {n}/{len(items)}", flush=True)
    return np.array(X, dtype=float), np.array(y), np.array(groups), np.array(item_index), shares


def evaluate(scores, y, item_index, shares, threshold):
    """Item-level view: apply decide() per item and compare with Qwen's removals."""
    by_item = {}
    for pos, item_id in enumerate(item_index):
        by_item.setdefault(item_id, []).append(pos)
    agree = false_remove = missed = swatches_n = removed_n = 0
    for item_id, p, labels in shares:
        pos = by_item[item_id]
        got = decide([scores[i] for i in pos], p, threshold)
        want = {k for k, v in enumerate(labels) if v}
        agree += got == want
        false_remove += len(got - want)
        missed += len(want - got)
        swatches_n += len(labels)
        removed_n += len(want)
    n_items = len(shares)
    return {"threshold": threshold, "items_exact_agreement": agree / n_items, "false_removals_per_swatch": false_remove / swatches_n,
            "missed_removals_share": missed / max(1, removed_n)}


def uncertain_share(scores, item_index, shares, threshold, band):
    by_item = {}
    for pos, item_id in enumerate(item_index):
        by_item.setdefault(item_id, []).append(pos)
    count = 0
    for item_id, p, _ in shares:
        pos = by_item[item_id]
        largest = max(range(len(p)), key=lambda i: p[i])
        count += any(abs(scores[j] - threshold) < band and k != largest for k, j in enumerate(pos))
    return count / len(shares)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-version", default="qwen-sport-equipment -v1")
    parser.add_argument("--bucket", default=os.environ.get("SPORT_EQUIPMENT_S3_SOURCE_BUCKET", "x.bucket"))
    parser.add_argument("--out", default="models/sport_equipment_color_check.joblib")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache", default="color_check_dataset.npz")
    parser.add_argument("--band", type=float, default=0.15)
    args = parser.parse_args()

    X, y, groups, item_index, shares = build_dataset(args.pipeline_version, args.bucket, args.workers)
    print(f"swatches: {len(y)} | removed: {int(y.sum())} ({y.mean():.1%}) | images: {len(set(groups))}", flush=True)

    scores = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                               early_stopping=True, random_state=0)
        model.fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
    print(f"out-of-fold AUC: {roc_auc_score(y, scores):.3f}", flush=True)

    grid = [evaluate(scores, y, item_index, shares, t) for t in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)]
    for row in grid:
        print({k: round(v, 4) for k, v in row.items()}, flush=True)
    ok = [r for r in grid if r["false_removals_per_swatch"] <= 0.03] or grid
    best = max(ok, key=lambda r: r["items_exact_agreement"])
    threshold = best["threshold"]
    for band in (0.05, 0.1, 0.15, 0.2, 0.3):
        print(f"band {band}: {uncertain_share(scores, item_index, shares, threshold, band):.1%} of items would go to Qwen", flush=True)

    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                           early_stopping=True, random_state=0).fit(X, y)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out)
    meta = {"version": f"sport-equipment-color-v1-{len(set(groups))}img", "threshold": threshold, "band": args.band,
            "trained_swatches": int(len(y)), "trained_items": len(shares), "oof_auc": float(roc_auc_score(y, scores)),
            "pipeline_version": args.pipeline_version, "evaluation": best}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(args.cache, X=X, y=y, groups=groups, item_index=item_index, scores=scores)
    print("saved", out, json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
