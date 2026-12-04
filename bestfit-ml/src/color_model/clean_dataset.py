"""Phase 3 — Color Dataset Cleaning, Deduplication, Quarantine & Quality Reporting."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..common.dataset_utils import assign_near_duplicate_groups
from ..common.validation import validate_image_file
from .config import (
    CANONICAL_COLORS,
    CLEANED_DIR,
    MANIFESTS_DIR,
    MAX_ASPECT_RATIO,
    MIN_IMAGE_DIM,
    MINIMUM_SAMPLES_PER_CLASS,
    QUARANTINE_DIR,
    RAW_COLOR_DIR,
    RAW_TO_CANONICAL_COLOR,
    REPORTS_DIR,
    UPPER_BODY_ARTICLE_TYPES,
)
from .kaggle_download import resolve_color_dataset_root


def normalize_color_label(raw_color: str) -> Tuple[Optional[str], str]:
    """Normalize raw dataset color label into BestFit controlled color taxonomy."""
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


def _copy_to_quarantine(img_path: Path, item_id: str, reason: str, copy_files: bool = False) -> None:
    if not copy_files or not img_path.exists():
        return
    safe_reason = reason.split(":")[0].replace("/", "_")
    dest_dir = QUARANTINE_DIR / safe_reason
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{item_id}{img_path.suffix}"
    if not dest.exists():
        shutil.copy2(img_path, dest)


def run_color_cleaning_pipeline(
    dataset_root: Optional[Path] = None,
    min_samples_per_class: int = MINIMUM_SAMPLES_PER_CLASS,
    copy_quarantine_files: bool = False,
) -> Dict[str, Any]:
    """Clean, validate, deduplicate via SHA-256 + perceptual hash, and write cleaned manifests."""
    for d in (CLEANED_DIR, QUARANTINE_DIR, MANIFESTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if dataset_root is None:
        dataset_root = resolve_color_dataset_root(RAW_COLOR_DIR / "extracted")
    if dataset_root is None:
        raise FileNotFoundError("Color dataset not extracted. Run `python -m src.color_model.kaggle_download` first.")

    styles_path = dataset_root / "styles.csv"
    images_dir = dataset_root / "images"

    raw_rows_total = 0
    upper_body_candidates = 0
    quarantine_rows: List[Dict[str, Any]] = []
    quarantine_reasons: Counter[str] = Counter()
    raw_label_counts: Counter[str] = Counter()
    missing_label_rows: List[Dict[str, Any]] = []
    duplicate_rows: List[Dict[str, Any]] = []
    valid_records: List[Dict[str, Any]] = []

    seen_sha256: Dict[str, str] = {}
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

            canonical_color, label_status = normalize_color_label(raw_color)
            if canonical_color is None:
                quarantine_reasons[label_status] += 1
                q_row = {
                    "id": item_id,
                    "articleType": article_type,
                    "raw_shade": raw_color,
                    "reason": label_status,
                }
                quarantine_rows.append(q_row)
                if label_status == "missing_color_label":
                    missing_label_rows.append(q_row)
                continue

            img_path = images_dir / f"{item_id}.jpg"
            img_ok, img_status, meta = validate_image_file(
                img_path, min_dim=MIN_IMAGE_DIM, max_aspect_ratio=MAX_ASPECT_RATIO, min_std=1.2
            )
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
                _copy_to_quarantine(img_path, item_id, img_status, copy_quarantine_files)
                continue

            sha_val = meta["sha256"]
            if sha_val in seen_sha256:
                quarantine_reasons["exact_sha256_duplicate"] += 1
                dup_row = {
                    "id": item_id,
                    "articleType": article_type,
                    "raw_shade": raw_color,
                    "duplicate_of": seen_sha256[sha_val],
                    "dup_type": "exact_sha256",
                    "reason": f"exact_sha256_duplicate_of:{seen_sha256[sha_val]}",
                }
                quarantine_rows.append(dup_row)
                duplicate_rows.append(dup_row)
                _copy_to_quarantine(img_path, item_id, "exact_sha256_duplicate", copy_quarantine_files)
                continue
            seen_sha256[sha_val] = item_id

            exact_sig = (meta["phash"], meta["dhash"], canonical_color)
            if exact_sig in seen_exact_phash_class:
                quarantine_reasons["exact_perceptual_duplicate"] += 1
                dup_row = {
                    "id": item_id,
                    "articleType": article_type,
                    "raw_shade": raw_color,
                    "duplicate_of": seen_exact_phash_class[exact_sig],
                    "dup_type": "exact_perceptual",
                    "reason": f"exact_perceptual_duplicate_of:{seen_exact_phash_class[exact_sig]}",
                }
                quarantine_rows.append(dup_row)
                duplicate_rows.append(dup_row)
                _copy_to_quarantine(img_path, item_id, "exact_perceptual_duplicate", copy_quarantine_files)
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

    pre_counts = Counter(r["canonical_color"] for r in valid_records)
    excluded_classes = {cls for cls, cnt in pre_counts.items() if cnt < min_samples_per_class}
    if excluded_classes:
        kept: List[Dict[str, Any]] = []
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
                kept.append(r)
        valid_records = kept

    near_dup_clusters = assign_near_duplicate_groups(valid_records, max_hamming=4)

    clean_df = pd.DataFrame(valid_records)
    quarantine_df = pd.DataFrame(quarantine_rows)
    duplicate_df = pd.DataFrame(duplicate_rows)
    missing_df = pd.DataFrame(missing_label_rows)

    clean_manifest_path = CLEANED_DIR / "clean_manifest.csv"
    quarantine_manifest_path = CLEANED_DIR / "quarantine_manifest.csv"
    clean_df.to_csv(clean_manifest_path, index=False)
    quarantine_df.to_csv(quarantine_manifest_path, index=False)
    clean_df.to_csv(MANIFESTS_DIR / "color_cleaned_manifest.csv", index=False)

    class_counts = Counter(clean_df["canonical_color"]) if not clean_df.empty else Counter()
    total_clean = len(clean_df)
    num_classes = len(class_counts)
    ordered_classes = [c for c in CANONICAL_COLORS if c in class_counts] + [
        c for c in sorted(class_counts) if c not in CANONICAL_COLORS
    ]

    dist_rows: List[Dict[str, Any]] = []
    for cls in ordered_classes:
        cnt = class_counts[cls]
        pct = round(100.0 * cnt / max(total_clean, 1), 2)
        weight = round(total_clean / max(num_classes * cnt, 1), 4)
        dist_rows.append(
            {
                "canonical_color": cls,
                "count": cnt,
                "percentage": pct,
                "balanced_class_weight": weight,
            }
        )

    pd.DataFrame(dist_rows).to_csv(REPORTS_DIR / "color_distribution_report.csv", index=False)
    duplicate_df.to_csv(REPORTS_DIR / "duplicate_report.csv", index=False)
    missing_df.to_csv(REPORTS_DIR / "missing_label_report.csv", index=False)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if ordered_classes:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            counts = [class_counts[c] for c in ordered_classes]
            axes[0].barh(ordered_classes[::-1], counts[::-1], color="#395C8A", edgecolor="#1E293B")
            axes[0].set_title("System 1 — Cleaned Garment Color Distribution")
            axes[0].set_xlabel("Samples")
            for idx, val in enumerate(counts[::-1]):
                axes[0].text(val + max(counts) * 0.01, idx, f"{val:,}", va="center", fontsize=8.5)

            if quarantine_reasons:
                q_items = quarantine_reasons.most_common(10)
                axes[1].barh([x[0] for x in q_items][::-1], [x[1] for x in q_items][::-1], color="#B85A3F")
                axes[1].set_title("System 1 — Quarantined Records")
                axes[1].set_xlabel("Count")
            else:
                axes[1].text(0.5, 0.5, "No quarantined records", ha="center", va="center")
                axes[1].set_axis_off()
            plt.tight_layout()
            plt.savefig(REPORTS_DIR / "color_distribution.png", dpi=150)
            plt.close(fig)
    except Exception as exc:
        print(f"[Color Cleaning] Skipping chart generation: {exc}")

    max_cnt = max(class_counts.values()) if class_counts else 0
    min_cnt = min(class_counts.values()) if class_counts else 0
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_catalog_rows": raw_rows_total,
        "upper_body_candidates": upper_body_candidates,
        "cleaned_samples": total_clean,
        "quarantined_samples": len(quarantine_rows),
        "retention_rate_pct": round(100.0 * total_clean / max(upper_body_candidates, 1), 2),
        "quarantine_breakdown": dict(quarantine_reasons.most_common()),
        "exact_duplicates_removed": len(duplicate_rows),
        "missing_labels_found": len(missing_label_rows),
        "near_duplicate_clusters_detected": near_dup_clusters,
        "num_canonical_classes": num_classes,
        "imbalance_ratio_max_to_min": round(max_cnt / max(min_cnt, 1), 2),
        "class_distribution": dist_rows,
        "clean_manifest_path": str(clean_manifest_path),
        "quarantine_manifest_path": str(quarantine_manifest_path),
    }

    (REPORTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# System 1 — Color Dataset Cleaning Report",
        "",
        f"- **Total Catalog Rows**: {raw_rows_total:,}",
        f"- **Upper-Body Candidates**: {upper_body_candidates:,}",
        f"- **Cleaned Samples**: {total_clean:,} ({report['retention_rate_pct']}% retained)",
        f"- **Quarantined Samples**: {len(quarantine_rows):,}",
        f"- **Exact Duplicates Removed (SHA-256 + Perceptual)**: {len(duplicate_rows):,}",
        f"- **Near-Duplicate Clusters (`dup_group_id`)**: {near_dup_clusters:,}",
        f"- **Canonical Classes**: {num_classes} (imbalance max/min: {report['imbalance_ratio_max_to_min']}x)",
        "",
        "## Quarantine Breakdown",
        "| Reason | Count |",
        "|---|---|",
    ]
    for k, v in quarantine_reasons.most_common():
        md.append(f"| {k} | {v:,} |")
    md.extend(["", "## Class Distribution", "| Class | Count | Share (%) | Balanced Weight |", "|---|---|---|---|"])
    for row in dist_rows:
        md.append(
            f"| {row['canonical_color']} | {row['count']:,} | {row['percentage']}% | {row['balanced_class_weight']} |"
        )
    (REPORTS_DIR / "cleaning_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Kaggle color dataset for System 1.")
    parser.add_argument("--min-samples", type=int, default=MINIMUM_SAMPLES_PER_CLASS)
    parser.add_argument("--copy-quarantine", action="store_true")
    args = parser.parse_args()
    report = run_color_cleaning_pipeline(
        min_samples_per_class=args.min_samples,
        copy_quarantine_files=args.copy_quarantine,
    )
    print(
        f"[Color Cleaning] Clean={report['cleaned_samples']:,} / {report['upper_body_candidates']:,} "
        f"({report['retention_rate_pct']}%), classes={report['num_canonical_classes']}"
    )


if __name__ == "__main__":
    main()
