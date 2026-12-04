"""Phase 2 — Real Kaggle Dataset Acquisition & Initial Inspection.

Acquires `paramaggarwal/fashion-product-images-small` without hardcoding any credentials,
keeps the raw archive untouched under `RAW_DIR`, extracts into `EXTRACTED_DIR`,
and generates `reports/phase2_dataset_report.md` and `reports/phase2_dataset_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .config import (
    EXTRACTED_DIR,
    KAGGLE_ARCHIVE_NAME,
    KAGGLE_DATASET_SLUG,
    RAW_DIR,
    REPORTS_DIR,
    UPPER_BODY_ARTICLE_TYPES,
)

KAGGLE_DATASET_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET_SLUG}"
KAGGLE_PUBLIC_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET_SLUG}"


def ensure_directories() -> None:
    for d in (RAW_DIR, EXTRACTED_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def download_dataset_archive(archive_path: Path, force: bool = False) -> Tuple[str, Path]:
    """Download the Kaggle dataset zip cleanly into RAW_DIR without touching existing files."""
    if archive_path.exists() and not force:
        if zipfile.is_zipfile(archive_path) and archive_path.stat().st_size > 1_000_000:
            return ("existing_raw_archive", archive_path)
        archive_path.unlink(missing_ok=True)

    # Method 1: Official Kaggle Python SDK when user credentials exist in env or ~/.kaggle/kaggle.json
    if _has_kaggle_credentials():
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore

            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files(
                KAGGLE_DATASET_SLUG,
                path=str(archive_path.parent),
                unzip=False,
                quiet=False,
            )
            expected = archive_path.parent / f"{KAGGLE_DATASET_SLUG.split('/')[-1]}.zip"
            if expected.exists() and expected != archive_path:
                expected.rename(archive_path)
            if archive_path.exists() and zipfile.is_zipfile(archive_path):
                return ("kaggle_sdk_authenticated", archive_path)
        except Exception as exc:
            print(f"[dataset_acquisition] Kaggle SDK download fell back to HTTP stream: {exc}")

    # Method 2: Direct Kaggle API v1 public dataset stream (HTTP 302 -> GCS signed archive)
    tmp_path = archive_path.with_suffix(".zip.part")
    tmp_path.unlink(missing_ok=True)
    req = urllib.request.Request(
        KAGGLE_PUBLIC_DOWNLOAD_URL,
        headers={"User-Agent": "BestFit-ML-DatasetPipeline/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 512)

    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Downloaded file is not a valid ZIP archive. Configure KAGGLE_USERNAME & KAGGLE_KEY "
            "or place fashion-product-images-small.zip in the dataset raw directory."
        )

    tmp_path.replace(archive_path)
    return ("kaggle_api_v1_public_stream", archive_path)


def extract_archive(archive_path: Path, target_dir: Path, force: bool = False) -> Path:
    """Extract styles.csv and deduplicated upper-body garment images into EXTRACTED_DIR."""
    marker = target_dir / ".extracted_ok"
    if marker.exists() and not force:
        root = resolve_dataset_root(target_dir)
        if root is not None:
            return root

    if force and target_dir.exists():
        shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as zf:
        names = zf.namelist()
        styles_candidates = [n for n in names if n.endswith("styles.csv")]
        if not styles_candidates:
            raise FileNotFoundError("Archive does not contain styles.csv")
        # Prefer top-level styles.csv if present, otherwise shortest path
        styles_member = sorted(styles_candidates, key=lambda n: (n.count("/"), len(n)))[0]
        prefix = styles_member[: -len("styles.csv")]
        images_prefix = f"{prefix}images/"

        # Validate zip entry path safety
        for member in zf.infolist():
            dest = (target_dir / member.filename).resolve()
            if not str(dest).startswith(str(target_dir.resolve())):
                raise RuntimeError(f"Unsafe zip path detected: {member.filename}")

        # Extract styles.csv first
        zf.extract(styles_member, target_dir)
        styles_disk = target_dir / styles_member

        # Identify upper-body IDs from styles.csv so we only extract needed images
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
                    zf.extract(member, target_dir)

    (target_dir / ".zip_image_count").write_text(str(all_image_count), encoding="utf-8")
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    root = resolve_dataset_root(target_dir)
    if root is None:
        raise FileNotFoundError(f"Could not find styles.csv & images/ under {target_dir}")
    return root


def resolve_dataset_root(extracted_dir: Path) -> Optional[Path]:
    """Locate the folder containing styles.csv and images/ inside EXTRACTED_DIR."""
    if (extracted_dir / "styles.csv").exists() and (extracted_dir / "images").is_dir():
        return extracted_dir
    nested = extracted_dir / "myntradataset"
    if (nested / "styles.csv").exists() and (nested / "images").is_dir():
        return nested
    for candidate in extracted_dir.glob("**/styles.csv"):
        if (candidate.parent / "images").is_dir():
            return candidate.parent
    return None


def inspect_dataset(dataset_root: Path, archive_path: Path, acquisition_method: str) -> Dict[str, Any]:
    styles_path = dataset_root / "styles.csv"
    images_dir = dataset_root / "images"

    total_rows = 0
    malformed_rows = 0
    upper_body_rows: List[Dict[str, str]] = []
    all_article_types: Counter[str] = Counter()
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
            all_article_types[article_type] += 1

            if article_type in UPPER_BODY_ARTICLE_TYPES:
                upper_article_types[article_type] += 1
                raw_color = record.get("baseColour", "")
                if not raw_color or raw_color.upper() == "NA":
                    missing_color_upper += 1
                else:
                    upper_raw_colors[raw_color] += 1

                item_id = record.get("id", "")
                img_path = images_dir / f"{item_id}.jpg"
                if img_path.exists():
                    present_image_upper += 1
                else:
                    missing_image_upper += 1
                upper_body_rows.append(record)

    sampled_formats: Counter[str] = Counter()
    sampled_modes: Counter[str] = Counter()
    widths: List[int] = []
    heights: List[int] = []
    sample_corrupt = 0

    step = max(1, len(upper_body_rows) // 600)
    for idx, rec in enumerate(upper_body_rows):
        if len(widths) + sample_corrupt >= 600:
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
        total_image_files = int(zip_cnt_same.read_text(encoding="utf-8").strip() or "0")
    elif zip_cnt_file.exists():
        total_image_files = int(zip_cnt_file.read_text(encoding="utf-8").strip() or "0")
    else:
        total_image_files = sum(1 for _ in images_dir.iterdir() if _.is_file())
    archive_size_mb = round(archive_path.stat().st_size / (1024 * 1024), 2) if archive_path.exists() else 0.0
    archive_sha256 = sha256_file(archive_path) if archive_path.exists() else ""

    summary: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_slug": KAGGLE_DATASET_SLUG,
        "dataset_url": KAGGLE_DATASET_URL,
        "license": "MIT (Fashion Product Images Small)",
        "acquisition_method": acquisition_method,
        "archive_path": str(archive_path),
        "archive_size_mb": archive_size_mb,
        "archive_sha256": archive_sha256,
        "dataset_root": str(dataset_root),
        "total_styles_rows": total_rows,
        "malformed_csv_rows": malformed_rows,
        "total_extracted_image_files": total_image_files,
        "upper_body_filter_types": sorted(UPPER_BODY_ARTICLE_TYPES),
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
            "width_min_max": [min(widths), max(widths)] if widths else [],
            "height_min_max": [min(heights), max(heights)] if heights else [],
        },
        "known_limitations": [
            "Product catalog thumbnails are primarily studio photographs on uniform white/light backgrounds (~60x80 default small resolution).",
            "Lighting is relatively controlled compared to casual user smartphone wardrobe photos.",
            "Raw `baseColour` annotations contain overlapping/inconsistent labels (e.g., Navy Blue vs Blue, Charcoal vs Grey, Off White vs White, Multi, NA).",
            "Severe class imbalance: Black, Blue, and White dominate upper-body shirts/tops while Orange, Yellow, and Purple have far fewer samples.",
        ],
    }

    (REPORTS_DIR / "phase2_dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Phase 2 — Kaggle Dataset Acquisition & Inspection Report",
        "",
        f"- **Dataset**: `{KAGGLE_DATASET_SLUG}`",
        f"- **Source URL**: {KAGGLE_DATASET_URL}",
        f"- **License**: {summary['license']}",
        f"- **Acquisition Method**: `{acquisition_method}`",
        f"- **Raw Archive (immutable)**: `{archive_path.name}` ({archive_size_mb} MB, SHA256 `{archive_sha256[:16]}...`)",
        f"- **Total Catalog Rows (`styles.csv`)**: {total_rows:,} (malformed/short rows: {malformed_rows})",
        f"- **Total Extracted Image Files**: {total_image_files:,}",
        "",
        "## Upper-Body Subset Summary",
        f"- **Included `articleType` Categories**: {', '.join(sorted(UPPER_BODY_ARTICLE_TYPES))}",
        f"- **Total Upper-Body Rows**: {len(upper_body_rows):,}",
        f"- **Present Images / Missing Images**: {present_image_upper:,} / {missing_image_upper:,}",
        f"- **Missing `baseColour` Labels**: {missing_color_upper:,}",
        "",
        "### Upper-Body Breakdown by `articleType`",
        "| Article Type | Count |",
        "|---|---|",
    ]
    for k, v in upper_article_types.most_common():
        md_lines.append(f"| {k} | {v:,} |")

    md_lines.extend(
        [
            "",
            "### Raw `baseColour` Distribution (Upper-Body)",
            "| Raw `baseColour` | Count |",
            "|---|---|",
        ]
    )
    for k, v in upper_raw_colors.most_common():
        md_lines.append(f"| {k} | {v:,} |")

    md_lines.extend(
        [
            "",
            "### Image Format & Resolution Sample Inspection",
            f"- Sampled images: {summary['sample_inspection']['sample_size']} (corrupt in sample: {sample_corrupt})",
            f"- Formats: {dict(sampled_formats)}",
            f"- Color modes: {dict(sampled_modes)}",
            f"- Width range (px): {summary['sample_inspection']['width_min_max']}",
            f"- Height range (px): {summary['sample_inspection']['height_min_max']}",
            "",
            "### Documented Dataset Limitations",
        ]
    )
    for lim in summary["known_limitations"]:
        md_lines.append(f"- {lim}")

    (REPORTS_DIR / "phase2_dataset_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and inspect Kaggle fashion dataset.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw zip archive.")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract zip archive.")
    args = parser.parse_args()

    ensure_directories()
    archive_path = RAW_DIR / KAGGLE_ARCHIVE_NAME
    method, downloaded = download_dataset_archive(archive_path, force=args.force_download)
    root = extract_archive(downloaded, EXTRACTED_DIR, force=args.force_extract)
    summary = inspect_dataset(root, downloaded, method)
    print(
        f"[Phase 2] Dataset ready via {method}. Upper-body rows: {summary['upper_body_row_count']:,} "
        f"(present images: {summary['upper_body_present_images']:,})."
    )


if __name__ == "__main__":
    main()
