"""Phase 2 — Kaggle Color Dataset Research, Acquisition & Inspection."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from ..common.dataset_utils import download_kaggle_dataset_zip, write_dataset_manifest
from .config import (
    KAGGLE_COLOR_ARCHIVE,
    KAGGLE_COLOR_SLUG,
    MANIFESTS_DIR,
    RAW_COLOR_DIR,
    REPORTS_DIR,
    UPPER_BODY_ARTICLE_TYPES,
)


def resolve_color_dataset_root(extracted_dir: Path) -> Optional[Path]:
    """Locate styles.csv and images/ inside the extracted dataset directory."""
    if (extracted_dir / "styles.csv").exists() and (extracted_dir / "images").is_dir():
        return extracted_dir
    nested = extracted_dir / "myntradataset"
    if (nested / "styles.csv").exists() and (nested / "images").is_dir():
        return nested
    for candidate in extracted_dir.glob("**/styles.csv"):
        if (candidate.parent / "images").is_dir():
            return candidate.parent
    return None


def extract_upper_body_archive(archive_path: Path, extracted_dir: Path, force: bool = False) -> Path:
    """Safely extract styles.csv and upper-body garment images into RAW_COLOR_DIR/extracted."""
    marker = extracted_dir / ".extracted_ok"
    if marker.exists() and not force:
        root = resolve_color_dataset_root(extracted_dir)
        if root is not None:
            return root

    if force and extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = extracted_dir.resolve()

    with zipfile.ZipFile(archive_path, "r") as zf:
        names = zf.namelist()
        styles_candidates = [n for n in names if n.endswith("styles.csv")]
        if not styles_candidates:
            raise FileNotFoundError("Archive does not contain styles.csv")
        styles_member = sorted(styles_candidates, key=lambda n: (n.count("/"), len(n)))[0]
        prefix = styles_member[: -len("styles.csv")]
        images_prefix = f"{prefix}images/"

        for member in zf.infolist():
            dest = (extracted_dir / member.filename).resolve()
            if not str(dest).startswith(str(resolved_root)):
                raise RuntimeError(f"Unsafe zip path detected: {member.filename}")

        zf.extract(styles_member, extracted_dir)
        styles_disk = extracted_dir / styles_member

        upper_ids = set()
        with styles_disk.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            col_idx = {name.strip(): idx for idx, name in enumerate(header)}
            at_idx = col_idx.get("articleType", -1)
            id_idx = col_idx.get("id", -1)
            if at_idx >= 0 and id_idx >= 0:
                for row in reader:
                    if len(row) > max(at_idx, id_idx) and row[at_idx].strip() in UPPER_BODY_ARTICLE_TYPES:
                        upper_ids.add(row[id_idx].strip())

        target_filenames = {f"{images_prefix}{item_id}.jpg" for item_id in upper_ids}
        all_image_count = 0
        for member in zf.infolist():
            fn = member.filename
            if fn.startswith(images_prefix) and not fn.endswith("/"):
                all_image_count += 1
                if fn in target_filenames:
                    zf.extract(member, extracted_dir)

    (extracted_dir / ".zip_image_count").write_text(str(all_image_count), encoding="utf-8")
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    root = resolve_color_dataset_root(extracted_dir)
    if root is None:
        raise FileNotFoundError(f"Could not find styles.csv & images/ under {extracted_dir}")
    return root


def inspect_color_dataset(dataset_root: Path, archive_path: Path, method: str) -> Dict[str, Any]:
    """Inspect styles.csv and sampled images, saving manifest and acquisition report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    styles_path = dataset_root / "styles.csv"
    images_dir = dataset_root / "images"

    total_rows = 0
    malformed_rows = 0
    upper_body_rows: List[Dict[str, str]] = []
    upper_article_types: Counter[str] = Counter()
    upper_raw_colors: Counter[str] = Counter()
    missing_color_upper = 0
    missing_image_upper = 0
    present_image_upper = 0

    with styles_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        expected_cols = len(header)
        col_idx = {name.strip(): idx for idx, name in enumerate(header)}

        for row in reader:
            total_rows += 1
            if len(row) < expected_cols:
                malformed_rows += 1
                continue
            if len(row) > expected_cols:
                row = row[: expected_cols - 1] + [",".join(row[expected_cols - 1 :])]

            record = {col: row[idx].strip() for col, idx in col_idx.items()}
            article_type = record.get("articleType", "")
            if article_type in UPPER_BODY_ARTICLE_TYPES:
                upper_article_types[article_type] += 1
                raw_color = record.get("baseColour", "")
                if not raw_color or raw_color.upper() == "NA":
                    missing_color_upper += 1
                else:
                    upper_raw_colors[raw_color] += 1

                item_id = record.get("id", "")
                if (images_dir / f"{item_id}.jpg").exists():
                    present_image_upper += 1
                else:
                    missing_image_upper += 1
                upper_body_rows.append(record)

    sampled_formats: Counter[str] = Counter()
    sampled_modes: Counter[str] = Counter()
    widths: List[int] = []
    heights: List[int] = []
    sample_corrupt = 0

    step = max(1, len(upper_body_rows) // 500)
    for idx, rec in enumerate(upper_body_rows):
        if len(widths) + sample_corrupt >= 500:
            break
        if idx % step != 0:
            continue
        p = images_dir / f"{rec.get('id', '')}.jpg"
        if not p.exists():
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im2:
                sampled_formats[str(im2.format)] += 1
                sampled_modes[str(im2.mode)] += 1
                w, h = im2.size
                widths.append(w)
                heights.append(h)
        except Exception:
            sample_corrupt += 1

    zip_cnt_file = dataset_root.parent / ".zip_image_count"
    zip_cnt_same = dataset_root / ".zip_image_count"
    if zip_cnt_same.exists():
        total_zip_images = int(zip_cnt_same.read_text(encoding="utf-8").strip() or "0")
    elif zip_cnt_file.exists():
        total_zip_images = int(zip_cnt_file.read_text(encoding="utf-8").strip() or "0")
    else:
        total_zip_images = sum(1 for _ in images_dir.iterdir() if _.is_file())

    manifest = write_dataset_manifest(
        MANIFESTS_DIR / "color_dataset_manifest.json",
        slug=KAGGLE_COLOR_SLUG,
        acquisition_method=method,
        archive_path=archive_path,
        extra={
            "dataset_root": str(dataset_root),
            "total_catalog_rows": total_rows,
            "malformed_csv_rows": malformed_rows,
            "total_archive_images": total_zip_images,
            "upper_body_row_count": len(upper_body_rows),
            "upper_body_present_images": present_image_upper,
            "upper_body_missing_images": missing_image_upper,
            "upper_body_missing_color_labels": missing_color_upper,
            "upper_body_article_type_counts": dict(upper_article_types.most_common()),
            "upper_body_raw_color_counts": dict(upper_raw_colors.most_common()),
            "sample_inspection": {
                "sample_size": len(widths) + sample_corrupt,
                "corrupt_in_sample": sample_corrupt,
                "formats": dict(sampled_formats),
                "modes": dict(sampled_modes),
                "width_range": [min(widths), max(widths)] if widths else [],
                "height_range": [min(heights), max(heights)] if heights else [],
            },
        },
    )

    md_lines = [
        "# System 1 — Kaggle Color Dataset Acquisition Report",
        "",
        f"- **Dataset**: `{KAGGLE_COLOR_SLUG}`",
        f"- **License**: {manifest['license']}",
        f"- **Acquisition Method**: `{method}`",
        f"- **Download Date (UTC)**: {manifest['download_date_utc']}",
        f"- **Archive Size**: {round(manifest['archive_size_bytes'] / (1024 * 1024), 2)} MB",
        f"- **Archive SHA-256**: `{manifest['archive_sha256']}`",
        f"- **Total Catalog Rows (`styles.csv`)**: {total_rows:,} (malformed: {malformed_rows})",
        f"- **Upper-Body Garments Extracted**: {present_image_upper:,} / {len(upper_body_rows):,} (missing images: {missing_image_upper})",
        "",
        "## Article Types Included",
        "| Article Type | Count |",
        "|---|---|",
    ]
    for k, v in upper_article_types.most_common():
        md_lines.append(f"| {k} | {v:,} |")

    md_lines.extend(["", "## Raw `baseColour` Counts", "| Raw Color | Count |", "|---|---|"])
    for k, v in upper_raw_colors.most_common():
        md_lines.append(f"| {k} | {v:,} |")

    (REPORTS_DIR / "acquisition_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect Kaggle clothing color dataset.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    RAW_COLOR_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RAW_COLOR_DIR / KAGGLE_COLOR_ARCHIVE
    method, downloaded = download_kaggle_dataset_zip(KAGGLE_COLOR_SLUG, archive_path, force=args.force_download)
    extracted_dir = RAW_COLOR_DIR / "extracted"
    root = extract_upper_body_archive(downloaded, extracted_dir, force=args.force_extract)
    manifest = inspect_color_dataset(root, downloaded, method)
    print(
        f"[Color Acquisition] Ready via {method}. Upper-body images: "
        f"{manifest['upper_body_present_images']:,} / {manifest['upper_body_row_count']:,}"
    )


if __name__ == "__main__":
    main()
