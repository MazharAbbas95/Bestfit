"""Phase 8 — Facial Expression Dataset Cleaning, Deduplication & Quality Reporting."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..common.dataset_utils import assign_near_duplicate_groups
from ..common.validation import validate_image_file
from .config import (
    CLEANED_DIR,
    EXPRESSION_CLASSES,
    MANIFESTS_DIR,
    MIN_IMAGE_DIM,
    QUARANTINE_DIR,
    RAW_EXPRESSION_DIR,
    RAW_TO_EXPRESSION_LABEL,
    REPORTS_DIR,
)
from .kaggle_download import resolve_expression_root


def run_expression_cleaning_pipeline(
    dataset_root: Optional[Path] = None,
    copy_quarantine_files: bool = False,
) -> Dict[str, Any]:
    """Validate images, remove exact SHA-256 & perceptual duplicates, group near-dups, and report."""
    for d in (CLEANED_DIR, QUARANTINE_DIR, MANIFESTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if dataset_root is None:
        dataset_root = resolve_expression_root(RAW_EXPRESSION_DIR / "extracted")
    if dataset_root is None:
        raise FileNotFoundError(
            "Expression dataset not extracted. Run `python -m src.expression_model.kaggle_download` first."
        )

    total_scanned = 0
    quarantine_rows: List[Dict[str, Any]] = []
    quarantine_reasons: Counter[str] = Counter()
    duplicate_rows: List[Dict[str, Any]] = []
    valid_records: List[Dict[str, Any]] = []

    seen_sha256: Dict[str, str] = {}
    seen_phash_label: Dict[tuple[str, str, str], str] = {}

    for split_name in ("train", "test"):
        split_dir = dataset_root / split_name
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            raw_label = cls_dir.name.strip()
            norm_label = RAW_TO_EXPRESSION_LABEL.get(raw_label.lower())
            for img_path in sorted(cls_dir.iterdir()):
                if not img_path.is_file():
                    continue
                total_scanned += 1
                sample_id = f"{split_name}_{raw_label}_{img_path.stem}"

                if norm_label is None:
                    quarantine_reasons[f"unsupported_label:{raw_label}"] += 1
                    quarantine_rows.append(
                        {"id": sample_id, "raw_label": raw_label, "reason": f"unsupported_label:{raw_label}"}
                    )
                    continue

                ok, status, meta = validate_image_file(
                    img_path, min_dim=MIN_IMAGE_DIM, max_aspect_ratio=2.5, min_std=2.0
                )
                if not ok:
                    quarantine_reasons[status] += 1
                    quarantine_rows.append({"id": sample_id, "raw_label": raw_label, "reason": status})
                    if copy_quarantine_files:
                        q_dir = QUARANTINE_DIR / status.split(":")[0]
                        q_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(img_path, q_dir / f"{sample_id}{img_path.suffix}")
                    continue

                sha = meta["sha256"]
                if sha in seen_sha256:
                    quarantine_reasons["exact_sha256_duplicate"] += 1
                    d_row = {
                        "id": sample_id,
                        "raw_label": raw_label,
                        "duplicate_of": seen_sha256[sha],
                        "dup_type": "exact_sha256",
                        "reason": f"exact_sha256_duplicate_of:{seen_sha256[sha]}",
                    }
                    quarantine_rows.append(d_row)
                    duplicate_rows.append(d_row)
                    continue
                seen_sha256[sha] = sample_id

                p_sig = (meta["phash"], meta["dhash"], norm_label)
                if p_sig in seen_phash_label:
                    quarantine_reasons["exact_perceptual_duplicate"] += 1
                    d_row = {
                        "id": sample_id,
                        "raw_label": raw_label,
                        "duplicate_of": seen_phash_label[p_sig],
                        "dup_type": "exact_perceptual",
                        "reason": f"exact_perceptual_duplicate_of:{seen_phash_label[p_sig]}",
                    }
                    quarantine_rows.append(d_row)
                    duplicate_rows.append(d_row)
                    continue
                seen_phash_label[p_sig] = sample_id

                valid_records.append(
                    {
                        "id": sample_id,
                        "image_path": str(img_path),
                        "original_split": split_name,
                        "raw_label": raw_label,
                        "expression": norm_label,
                        **meta,
                    }
                )

    near_dup_clusters = assign_near_duplicate_groups(valid_records, max_hamming=4)

    clean_df = pd.DataFrame(valid_records)
    quarantine_df = pd.DataFrame(quarantine_rows)
    duplicate_df = pd.DataFrame(duplicate_rows)

    clean_manifest_path = CLEANED_DIR / "clean_manifest.csv"
    quarantine_manifest_path = CLEANED_DIR / "quarantine_manifest.csv"
    clean_df.to_csv(clean_manifest_path, index=False)
    quarantine_df.to_csv(quarantine_manifest_path, index=False)
    clean_df.to_csv(MANIFESTS_DIR / "expression_cleaned_manifest.csv", index=False)

    class_counts = Counter(clean_df["expression"]) if not clean_df.empty else Counter()
    total_clean = len(clean_df)
    num_classes = len(class_counts)
    ordered = [c for c in EXPRESSION_CLASSES if c in class_counts] + [
        c for c in sorted(class_counts) if c not in EXPRESSION_CLASSES
    ]

    dist_rows = []
    for cls in ordered:
        cnt = class_counts[cls]
        dist_rows.append(
            {
                "expression": cls,
                "count": cnt,
                "percentage": round(100.0 * cnt / max(total_clean, 1), 2),
                "balanced_class_weight": round(total_clean / max(num_classes * cnt, 1), 4),
            }
        )

    pd.DataFrame(dist_rows).to_csv(REPORTS_DIR / "expression_distribution_report.csv", index=False)
    duplicate_df.to_csv(REPORTS_DIR / "duplicate_report.csv", index=False)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if ordered:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            counts = [class_counts[c] for c in ordered]
            axes[0].barh(ordered[::-1], counts[::-1], color="#C89BE8", edgecolor="#101329")
            axes[0].set_title("System 2 — Cleaned Expression Distribution")
            axes[0].set_xlabel("Samples")
            if quarantine_reasons:
                q_items = quarantine_reasons.most_common(8)
                axes[1].barh([x[0] for x in q_items][::-1], [x[1] for x in q_items][::-1], color="#B85A3F")
                axes[1].set_title("System 2 — Quarantined Samples")
            else:
                axes[1].set_axis_off()
            plt.tight_layout()
            plt.savefig(REPORTS_DIR / "expression_distribution.png", dpi=150)
            plt.close(fig)
    except Exception as exc:
        print(f"[Expression Cleaning] Skipping chart: {exc}")

    max_cnt = max(class_counts.values()) if class_counts else 0
    min_cnt = min(class_counts.values()) if class_counts else 0
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_scanned_files": total_scanned,
        "cleaned_samples": total_clean,
        "quarantined_samples": len(quarantine_rows),
        "retention_rate_pct": round(100.0 * total_clean / max(total_scanned, 1), 2),
        "quarantine_breakdown": dict(quarantine_reasons.most_common()),
        "exact_duplicates_removed": len(duplicate_rows),
        "near_duplicate_clusters_detected": near_dup_clusters,
        "num_classes": num_classes,
        "imbalance_ratio_max_to_min": round(max_cnt / max(min_cnt, 1), 2),
        "class_distribution": dist_rows,
        "clean_manifest_path": str(clean_manifest_path),
        "quarantine_manifest_path": str(quarantine_manifest_path),
    }
    (REPORTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# System 2 — Facial Expression Dataset Cleaning Report",
        "",
        f"- **Total Raw Images Scanned**: {total_scanned:,}",
        f"- **Cleaned Samples**: {total_clean:,} ({report['retention_rate_pct']}% retained)",
        f"- **Quarantined Samples**: {len(quarantine_rows):,}",
        f"- **Exact Duplicates Removed**: {len(duplicate_rows):,}",
        f"- **Near-Duplicate Clusters (`dup_group_id`)**: {near_dup_clusters:,}",
        f"- **Expression Classes**: {num_classes} (imbalance max/min: {report['imbalance_ratio_max_to_min']}x)",
        "",
        "## Quarantine Breakdown",
        "| Reason | Count |",
        "|---|---|",
    ]
    for k, v in quarantine_reasons.most_common():
        md.append(f"| {k} | {v:,} |")
    md.extend(["", "## Class Distribution", "| Expression | Count | Share (%) | Balanced Weight |", "|---|---|---|---|"])
    for row in dist_rows:
        md.append(
            f"| {row['expression']} | {row['count']:,} | {row['percentage']}% | {row['balanced_class_weight']} |"
        )
    (REPORTS_DIR / "cleaning_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Kaggle FER-2013 dataset.")
    parser.add_argument("--copy-quarantine", action="store_true")
    args = parser.parse_args()
    report = run_expression_cleaning_pipeline(copy_quarantine_files=args.copy_quarantine)
    print(
        f"[Expression Cleaning] Clean={report['cleaned_samples']:,} / {report['total_scanned_files']:,} "
        f"({report['retention_rate_pct']}%), classes={report['num_classes']}"
    )


if __name__ == "__main__":
    main()
