"""Phase 3 — Dataset Cleaning, Validation, Deduplication & Quality Reporting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import (
    CANONICAL_COLORS,
    CLEANED_DIR,
    EXTRACTED_DIR,
    MAX_ASPECT_RATIO,
    MIN_IMAGE_DIM,
    MINIMUM_SAMPLES_PER_CLASS,
    RAW_TO_CANONICAL_COLOR,
    REPORTS_DIR,
    UPPER_BODY_ARTICLE_TYPES,
)
from .dataset_acquisition import resolve_dataset_root


def _normalize_label(raw_color: str) -> Tuple[Optional[str], str]:
    clean_raw = " ".join(raw_color.strip().split())
    key = clean_raw.lower()
    if not key or key in {"na", "n/a", "none", "unknown", "null"}:
        return None, "missing_color_label"
    if key in {"multi", "multicolor", "multicolour", "multi-color", "assorted"}:
        return None, "ambiguous_multicolor_label"
    canonical = RAW_TO_CANONICAL_COLOR.get(key)
    if canonical is None:
        return None, f"unmapped_color_label:{clean_raw}"
    return canonical, "ok"


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_image_and_hash(img_path: Path) -> Tuple[bool, str, Dict[str, Any]]:
    if not img_path.exists() or not img_path.is_file():
        return False, "missing_image_file", {}
    size_bytes = img_path.stat().st_size
    if size_bytes == 0:
        return False, "zero_byte_file", {}

    try:
        with Image.open(img_path) as im:
            im.verify()
    except Exception:
        return False, "corrupt_image_verify_failed", {}

    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            im.load()
            orig_mode = str(im.mode)
            w, h = im.size

            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                return False, f"invalid_dimensions_too_small:{w}x{h}", {}
            aspect = max(w / max(h, 1), h / max(w, 1))
            if aspect > MAX_ASPECT_RATIO:
                return False, f"invalid_aspect_ratio:{aspect:.2f}", {}

            if orig_mode in {"1"}:
                return False, f"unexpected_channel_mode:{orig_mode}", {}

            alpha_composited = False
            if orig_mode in {"RGBA", "LA"} or ("transparency" in im.info):
                rgba = im.convert("RGBA")
                alpha_arr = np.asarray(rgba.getchannel("A"))
                if int(alpha_arr.max()) < 16:
                    return False, "fully_transparent_alpha_image", {}
                bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                alpha_composited = True
            elif orig_mode in {"RGB", "L", "P", "CMYK", "YCbCr"}:
                rgb = im.convert("RGB")
            else:
                return False, f"unsupported_channel_mode:{orig_mode}", {}

            arr = np.asarray(rgb, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[2] != 3:
                return False, "invalid_channel_count", {}
            if float(arr.std()) < 1.2:
                return False, "degenerate_flat_image", {}

            phash_val = str(imagehash.phash(rgb))
            dhash_val = str(imagehash.dhash(rgb))
            md5_val = _file_md5(img_path)

            return True, "ok", {
                "width": w,
                "height": h,
                "orig_mode": orig_mode,
                "alpha_composited": alpha_composited,
                "file_size_bytes": size_bytes,
                "md5": md5_val,
                "phash": phash_val,
                "dhash": dhash_val,
            }
    except Exception:
        return False, "unreadable_image_decode_failed", {}


def _assign_near_duplicate_groups(records: List[Dict[str, Any]], max_hamming: int = 4) -> int:
    n = len(records)
    if n == 0:
        return 0

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = [int(r["phash"], 16) for r in records]
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, hv in enumerate(hashes):
        buckets[(0, hv & 0xFFFF)].append(idx)
        buckets[(1, (hv >> 16) & 0xFFFF)].append(idx)
        buckets[(2, (hv >> 32) & 0xFFFF)].append(idx)
        buckets[(3, (hv >> 48) & 0xFFFF)].append(idx)

    for idx, hv in enumerate(hashes):
        candidates = set()
        candidates.update(buckets[(0, hv & 0xFFFF)])
        candidates.update(buckets[(1, (hv >> 16) & 0xFFFF)])
        candidates.update(buckets[(2, (hv >> 32) & 0xFFFF)])
        candidates.update(buckets[(3, (hv >> 48) & 0xFFFF)])
        for cand in candidates:
            if cand <= idx:
                continue
            if (hv ^ hashes[cand]).bit_count() <= max_hamming:
                union(idx, cand)

    group_map: Dict[int, str] = {}
    multi_groups = 0
    group_sizes: Counter[int] = Counter(find(i) for i in range(n))
    for i in range(n):
        root = find(i)
        if root not in group_map:
            group_map[root] = f"grp_{root:06d}"
            if group_sizes[root] > 1:
                multi_groups += 1
        records[i]["dup_group_id"] = group_map[root]
        records[i]["dup_group_size"] = group_sizes[root]

    return multi_groups


def run_cleaning_pipeline(
    dataset_root: Optional[Path] = None,
    min_samples_per_class: int = MINIMUM_SAMPLES_PER_CLASS,
) -> Dict[str, Any]:
    for d in (CLEANED_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if dataset_root is None:
        dataset_root = resolve_dataset_root(EXTRACTED_DIR)
    if dataset_root is None:
        raise FileNotFoundError("Dataset not extracted. Run dataset_acquisition.py first.")

    styles_path = dataset_root / "styles.csv"
    images_dir = dataset_root / "images"

    raw_rows_total = 0
    upper_body_candidates = 0
    quarantine_rows: List[Dict[str, Any]] = []
    quarantine_reasons: Counter[str] = Counter()
    raw_label_counts: Counter[str] = Counter()
    valid_records: List[Dict[str, Any]] = []
    seen_md5: Dict[str, str] = {}
    seen_exact_phash_class: Dict[Tuple[str, str, str], str] = {}

    with styles_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        expected_cols = len(header)
        col_idx = {name.strip(): idx for idx, name in enumerate(header)}

        for row in reader:
            raw_rows_total += 1
            if len(row) < expected_cols:
                quarantine_reasons["malformed_csv_row"] += 1
                continue
            if len(row) > expected_cols:
                row = row[: expected_cols - 1] + [",".join(row[expected_cols - 1 :])]

            rec = {col: row[idx].strip() for col, idx in col_idx.items()}
            article_type = rec.get("articleType", "")
            if article_type not in UPPER_BODY_ARTICLE_TYPES:
                continue

            upper_body_candidates += 1
            item_id = rec.get("id", "")
            raw_color = rec.get("baseColour", "")
            raw_label_counts[raw_color or "MISSING"] += 1

            canonical_color, label_status = _normalize_label(raw_color)
            if canonical_color is None:
                quarantine_reasons[label_status] += 1
                quarantine_rows.append(
                    {
                        "id": item_id,
                        "articleType": article_type,
                        "raw_shade": raw_color,
                        "reason": label_status,
                    }
                )
                continue

            img_path = images_dir / f"{item_id}.jpg"
            img_ok, img_status, meta = _validate_image_and_hash(img_path)
            if not img_ok:
                quarantine_reasons[img_status] += 1
                quarantine_rows.append(
                    {
                        "id": item_id,
                        "articleType": article_type,
                        "raw_shade": raw_color,
                        "reason": img_status,
                    }
                )
                continue

            md5_val = meta["md5"]
            if md5_val in seen_md5:
                quarantine_reasons["exact_md5_duplicate"] += 1
                quarantine_rows.append(
                    {
                        "id": item_id,
                        "articleType": article_type,
                        "raw_shade": raw_color,
                        "reason": f"exact_md5_duplicate_of:{seen_md5[md5_val]}",
                    }
                )
                continue
            seen_md5[md5_val] = item_id

            exact_sig = (meta["phash"], meta["dhash"], canonical_color)
            if exact_sig in seen_exact_phash_class:
                quarantine_reasons["exact_perceptual_duplicate"] += 1
                quarantine_rows.append(
                    {
                        "id": item_id,
                        "articleType": article_type,
                        "raw_shade": raw_color,
                        "reason": f"exact_perceptual_duplicate_of:{seen_exact_phash_class[exact_sig]}",
                    }
                )
                continue
            seen_exact_phash_class[exact_sig] = item_id

            valid_records.append(
                {
                    "id": item_id,
                    "image_path": str(img_path),
                    "articleType": article_type,
                    "subCategory": rec.get("subCategory", ""),
                    "gender": rec.get("gender", ""),
                    "season": rec.get("season", ""),
                    "usage": rec.get("usage", ""),
                    "productDisplayName": rec.get("productDisplayName", ""),
                    "raw_shade": raw_color,
                    "canonical_color": canonical_color,
                    **meta,
                }
            )

    pre_threshold_counts = Counter(r["canonical_color"] for r in valid_records)
    excluded_classes = {
        cls for cls, cnt in pre_threshold_counts.items() if cnt < min_samples_per_class
    }
    if excluded_classes:
        filtered_records: List[Dict[str, Any]] = []
        for r in valid_records:
            if r["canonical_color"] in excluded_classes:
                quarantine_reasons["insufficient_class_samples"] += 1
                quarantine_rows.append(
                    {
                        "id": r["id"],
                        "articleType": r["articleType"],
                        "raw_shade": r["raw_shade"],
                        "reason": f"insufficient_class_samples:{r['canonical_color']}",
                    }
                )
            else:
                filtered_records.append(r)
        valid_records = filtered_records

    near_dup_clusters = _assign_near_duplicate_groups(valid_records, max_hamming=4)

    clean_df = pd.DataFrame(valid_records)
    quarantine_df = pd.DataFrame(quarantine_rows)

    clean_manifest_path = CLEANED_DIR / "clean_manifest.csv"
    quarantine_manifest_path = CLEANED_DIR / "quarantine_manifest.csv"
    clean_df.to_csv(clean_manifest_path, index=False)
    quarantine_df.to_csv(quarantine_manifest_path, index=False)

    class_counts = Counter(clean_df["canonical_color"]) if not clean_df.empty else Counter()
    total_clean = len(clean_df)
    num_classes = len(class_counts)
    ordered_classes = [c for c in CANONICAL_COLORS if c in class_counts]
    for c in sorted(class_counts):
        if c not in ordered_classes:
            ordered_classes.append(c)

    class_stats_rows: List[Dict[str, Any]] = []
    for cls in ordered_classes:
        cnt = class_counts[cls]
        pct = round(100.0 * cnt / max(total_clean, 1), 2)
        weight = round(total_clean / max(num_classes * cnt, 1), 4)
        class_stats_rows.append(
            {
                "canonical_color": cls,
                "count": cnt,
                "percentage": pct,
                "balanced_class_weight": weight,
            }
        )

    quality_csv_path = REPORTS_DIR / "dataset_quality_report.csv"
    pd.DataFrame(class_stats_rows).to_csv(quality_csv_path, index=False)

    max_cls_cnt = max(class_counts.values()) if class_counts else 0
    min_cls_cnt = min(class_counts.values()) if class_counts else 0
    imbalance_ratio = round(max_cls_cnt / max(min_cls_cnt, 1), 2)

    quality_report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_catalog_rows": raw_rows_total,
        "upper_body_candidates": upper_body_candidates,
        "cleaned_samples": total_clean,
        "quarantined_samples": len(quarantine_rows),
        "retention_rate_pct": round(100.0 * total_clean / max(upper_body_candidates, 1), 2),
        "quarantine_breakdown": dict(quarantine_reasons.most_common()),
        "near_duplicate_clusters_detected": near_dup_clusters,
        "num_canonical_classes": num_classes,
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "imbalance_strategy": [
            "Leakage-free StratifiedGroup split over near-duplicate clusters (`dup_group_id`) preserves class distribution without duplicate spillover.",
            "Inverse-frequency balanced class weights (`n_samples / (n_classes * count)`) passed to classifiers & hyperparameter tuning.",
            "Evaluation optimizes Macro F1 and Balanced Accuracy rather than raw accuracy alone.",
        ],
        "class_distribution": class_stats_rows,
        "raw_label_top_30": dict(raw_label_counts.most_common(30)),
        "clean_manifest_path": str(clean_manifest_path),
        "quarantine_manifest_path": str(quarantine_manifest_path),
    }

    (REPORTS_DIR / "dataset_quality_report.json").write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )

    if ordered_classes:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        counts = [class_counts[c] for c in ordered_classes]
        axes[0].barh(ordered_classes[::-1], counts[::-1], color="#395C8A", edgecolor="#1E293B")
        axes[0].set_title("Cleaned Upper-Body Canonical Color Counts")
        axes[0].set_xlabel("Samples")
        for idx, val in enumerate(counts[::-1]):
            axes[0].text(val + max(counts) * 0.01, idx, f"{val:,}", va="center", fontsize=8.5)

        if quarantine_reasons:
            q_items = quarantine_reasons.most_common(10)
            q_labels = [x[0] for x in q_items][::-1]
            q_vals = [x[1] for x in q_items][::-1]
            axes[1].barh(q_labels, q_vals, color="#B85A3F", edgecolor="#1E293B")
            axes[1].set_title("Quarantined Records Breakdown")
            axes[1].set_xlabel("Excluded Records")
        else:
            axes[1].text(0.5, 0.5, "No quarantined records", ha="center", va="center")
            axes[1].set_axis_off()

        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "class_distribution.png", dpi=150)
        plt.close(fig)

    return quality_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and validate Kaggle clothing dataset.")
    parser.add_argument("--min-samples", type=int, default=MINIMUM_SAMPLES_PER_CLASS)
    args = parser.parse_args()
    report = run_cleaning_pipeline(min_samples_per_class=args.min_samples)
    print(
        f"[Phase 3] Clean samples: {report['cleaned_samples']:,} / {report['upper_body_candidates']:,} "
        f"({report['retention_rate_pct']}% retained), classes={report['num_canonical_classes']}, "
        f"imbalance={report['imbalance_ratio_max_to_min']}x"
    )


if __name__ == "__main__":
    main()
