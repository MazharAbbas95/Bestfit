"""Phase 7 — Kaggle Facial Expression Dataset Acquisition & Inspection."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

from ..common.dataset_utils import (
    download_kaggle_dataset_zip,
    safe_extract_zip,
    write_dataset_manifest,
)
from .config import (
    KAGGLE_EXPRESSION_ARCHIVE,
    KAGGLE_EXPRESSION_SLUG,
    MANIFESTS_DIR,
    RAW_EXPRESSION_DIR,
    RAW_TO_EXPRESSION_LABEL,
    REPORTS_DIR,
)


def resolve_expression_root(extracted_dir: Path) -> Optional[Path]:
    """Locate folder containing train/ and/or test/ expression subdirectories."""
    if (extracted_dir / "train").is_dir():
        return extracted_dir
    for candidate in extracted_dir.glob("**/train"):
        if candidate.is_dir():
            return candidate.parent
    return None


def extract_expression_archive(archive_path: Path, extracted_dir: Path, force: bool = False) -> Path:
    marker = extracted_dir / ".extracted_ok"
    if marker.exists() and not force:
        root = resolve_expression_root(extracted_dir)
        if root is not None:
            return root
    safe_extract_zip(archive_path, extracted_dir)
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    root = resolve_expression_root(extracted_dir)
    if root is None:
        raise FileNotFoundError(f"Could not locate train/ folder under {extracted_dir}")
    return root


def inspect_expression_dataset(dataset_root: Path, archive_path: Path, method: str) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    split_counts: Dict[str, Dict[str, int]] = {}
    total_files = 0
    sampled_modes: Counter[str] = Counter()
    sampled_sizes: Counter[str] = Counter()

    for split_name in ("train", "test"):
        split_dir = dataset_root / split_name
        if not split_dir.is_dir():
            continue
        cls_counts: Counter[str] = Counter()
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = RAW_TO_EXPRESSION_LABEL.get(cls_dir.name.lower(), cls_dir.name)
            files = [p for p in cls_dir.iterdir() if p.is_file()]
            cls_counts[label] += len(files)
            total_files += len(files)
            for p in files[:25]:
                try:
                    with Image.open(p) as im:
                        sampled_modes[str(im.mode)] += 1
                        sampled_sizes[f"{im.size[0]}x{im.size[1]}"] += 1
                except Exception:
                    pass
        split_counts[split_name] = dict(cls_counts)

    manifest = write_dataset_manifest(
        MANIFESTS_DIR / "expression_dataset_manifest.json",
        slug=KAGGLE_EXPRESSION_SLUG,
        acquisition_method=method,
        archive_path=archive_path,
        extra={
            "dataset_root": str(dataset_root),
            "total_image_files": total_files,
            "split_class_counts": split_counts,
            "sampled_modes": dict(sampled_modes),
            "sampled_dimensions": dict(sampled_sizes),
        },
    )

    md = [
        "# System 2 — Kaggle Facial Expression Dataset Acquisition Report",
        "",
        f"- **Dataset**: `{KAGGLE_EXPRESSION_SLUG}`",
        f"- **License**: {manifest['license']}",
        f"- **Acquisition Method**: `{method}`",
        f"- **Download Date (UTC)**: {manifest['download_date_utc']}",
        f"- **Archive Size**: {round(manifest['archive_size_bytes'] / (1024 * 1024), 2)} MB",
        f"- **Archive SHA-256**: `{manifest['archive_sha256']}`",
        f"- **Total Raw Images**: {total_files:,}",
        "",
    ]
    for split_name, counts in split_counts.items():
        md.extend([f"## Raw `{split_name}` Split", "| Expression | Count |", "|---|---|"])
        for k, v in sorted(counts.items()):
            md.append(f"| {k} | {v:,} |")
        md.append("")
    (REPORTS_DIR / "acquisition_report.md").write_text("\n".join(md), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect Kaggle FER-2013 dataset.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    RAW_EXPRESSION_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RAW_EXPRESSION_DIR / KAGGLE_EXPRESSION_ARCHIVE
    method, downloaded = download_kaggle_dataset_zip(
        KAGGLE_EXPRESSION_SLUG, archive_path, force=args.force_download
    )
    root = extract_expression_archive(downloaded, RAW_EXPRESSION_DIR / "extracted", force=args.force_extract)
    manifest = inspect_expression_dataset(root, downloaded, method)
    print(f"[Expression Acquisition] Ready via {method}. Total files: {manifest['total_image_files']:,}")


if __name__ == "__main__":
    main()
