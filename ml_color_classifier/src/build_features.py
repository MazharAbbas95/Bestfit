"""Offline Feature Matrix Builder for Cleaned Dataset (Phases 4 + 5)."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import CLEANED_DIR, PROCESSED_DIR, REPORTS_DIR
from .features import FEATURE_NAMES, extract_features_from_rgb


def _process_row(row_dict: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    img_path = Path(row_dict["image_path"])
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in {"RGBA", "LA"} or ("transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
                rgb_im = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb_im = im.convert("RGB")
            rgb = np.asarray(rgb_im, dtype=np.uint8)

        extracted = extract_features_from_rgb(rgb, allow_grabcut=True)
        feat_row = {
            "id": str(row_dict["id"]),
            **{name: float(val) for name, val in zip(FEATURE_NAMES, extracted.vector)},
        }
        label_row = {
            "id": str(row_dict["id"]),
            "canonical_color": str(row_dict["canonical_color"]),
            "raw_shade": str(row_dict["raw_shade"]),
            "articleType": str(row_dict["articleType"]),
            "dup_group_id": str(row_dict["dup_group_id"]),
            "image_path": str(row_dict["image_path"]),
            "bg_method": extracted.segmentation.bg_method,
            "fg_ratio": extracted.segmentation.fg_ratio,
            "segmentation_ok": extracted.segmentation.segmentation_ok,
        }
        return feat_row, label_row
    except Exception as exc:
        return None, {"id": str(row_dict.get("id", "")), "error": str(exc)}


def build_feature_dataset(max_workers: int = 4, limit: Optional[int] = None) -> Dict[str, Any]:
    for d in (PROCESSED_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    manifest_path = CLEANED_DIR / "clean_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Clean manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype={"id": str})
    if limit is not None and limit > 0:
        df = df.head(limit)

    records = df.to_dict(orient="records")
    t0 = time.perf_counter()

    feature_rows: List[Dict[str, Any]] = []
    label_rows: List[Dict[str, Any]] = []
    failed_rows: List[Dict[str, Any]] = []
    bg_methods: Counter[str] = Counter()
    seg_ok_count = 0

    with ProcessPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_process_row, rec) for rec in records]
        for fut in as_completed(futures):
            feat_row, lbl_row = fut.result()
            if feat_row is None:
                if lbl_row:
                    failed_rows.append(lbl_row)
                continue
            feature_rows.append(feat_row)
            label_rows.append(lbl_row)  # type: ignore[arg-type]
            bg_methods[str(lbl_row["bg_method"])] += 1  # type: ignore[index]
            if bool(lbl_row["segmentation_ok"]):  # type: ignore[index]
                seg_ok_count += 1

    feat_df = pd.DataFrame(feature_rows).sort_values("id").reset_index(drop=True)
    lbl_df = pd.DataFrame(label_rows).sort_values("id").reset_index(drop=True)

    features_csv = PROCESSED_DIR / "features.csv"
    labels_csv = PROCESSED_DIR / "labels.csv"
    feat_df.to_csv(features_csv, index=False)
    lbl_df.to_csv(labels_csv, index=False)

    elapsed = time.perf_counter() - t0
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_input_samples": len(records),
        "processed_samples": len(feat_df),
        "failed_samples": len(failed_rows),
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "segmentation_methods_used": dict(bg_methods),
        "segmentation_ok_count": seg_ok_count,
        "segmentation_ok_pct": round(100.0 * seg_ok_count / max(len(feat_df), 1), 2),
        "mean_fg_ratio": round(float(lbl_df["fg_ratio"].mean()), 4) if not lbl_df.empty else 0.0,
        "elapsed_seconds": round(elapsed, 2),
        "samples_per_second": round(len(feat_df) / max(elapsed, 0.01), 1),
        "features_csv": str(features_csv),
        "labels_csv": str(labels_csv),
    }

    (REPORTS_DIR / "feature_extraction_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build extracted numerical feature dataset.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rep = build_feature_dataset(max_workers=args.workers, limit=args.limit)
    print(
        f"[Phase 4+5] Extracted {rep['num_features']} features for {rep['processed_samples']:,} images "
        f"in {rep['elapsed_seconds']}s ({rep['samples_per_second']} img/s). "
        f"Seg OK: {rep['segmentation_ok_pct']}%"
    )


if __name__ == "__main__":
    main()
