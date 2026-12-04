"""Shared Kaggle acquisition, duplicate grouping, and leakage-free splitting utilities."""

from __future__ import annotations

import json
import os
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from .image_utils import sha256_file


def has_kaggle_credentials() -> bool:
    """Check if Kaggle API credentials exist in env or standard ~/.kaggle/kaggle.json."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists() or (
        Path.home() / ".config" / "kaggle" / "kaggle.json"
    ).exists()


def fetch_kaggle_dataset_metadata(slug: str) -> Dict[str, Any]:
    """Fetch public dataset metadata from Kaggle API v1."""
    url = f"https://www.kaggle.com/api/v1/datasets/view/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "BestFit-ML-Pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_kaggle_dataset_zip(
    slug: str,
    archive_path: Path,
    force: bool = False,
) -> Tuple[str, Path]:
    """Download a Kaggle dataset archive without modifying any existing raw archive."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists() and not force:
        if zipfile.is_zipfile(archive_path) and archive_path.stat().st_size > 100_000:
            return ("existing_raw_archive", archive_path)
        archive_path.unlink(missing_ok=True)

    if has_kaggle_credentials():
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore

            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files(
                slug,
                path=str(archive_path.parent),
                unzip=False,
                quiet=False,
            )
            expected = archive_path.parent / f"{slug.split('/')[-1]}.zip"
            if expected.exists() and expected != archive_path:
                expected.replace(archive_path)
            if archive_path.exists() and zipfile.is_zipfile(archive_path):
                return ("kaggle_sdk_authenticated", archive_path)
        except Exception as exc:
            print(f"[dataset_utils] Kaggle SDK download fell back to public HTTP stream: {exc}")

    public_url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    tmp_path = archive_path.with_suffix(".zip.part")
    tmp_path.unlink(missing_ok=True)
    t0 = time.time()
    with requests.get(
        public_url,
        headers={"User-Agent": "BestFit-ML-Pipeline/1.0"},
        stream=True,
        timeout=60,
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        got = 0
        next_log = 25_000_000
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    out.write(chunk)
                    got += len(chunk)
                    if total > 0 and got >= next_log:
                        print(f"[dataset_utils] {slug}: {got/1e6:.1f}/{total/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)
                        next_log += 25_000_000

    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download valid ZIP for '{slug}'. Configure KAGGLE_USERNAME & KAGGLE_KEY "
            f"or ~/.kaggle/kaggle.json and run `kaggle datasets download -d {slug}`."
        )

    tmp_path.replace(archive_path)
    return ("kaggle_api_v1_public_stream", archive_path)


def safe_extract_zip(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a ZIP archive preventing zip-slip path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            dest = (target_dir / member.filename).resolve()
            if not str(dest).startswith(str(resolved_root)):
                raise RuntimeError(f"Unsafe zip path detected: {member.filename}")
        zf.extractall(target_dir)


def write_dataset_manifest(
    manifest_path: Path,
    slug: str,
    acquisition_method: str,
    archive_path: Path,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save dataset source, version, license, download date, and SHA-256 manifest."""
    meta: Dict[str, Any] = {}
    try:
        meta = fetch_kaggle_dataset_metadata(slug)
    except Exception:
        meta = {}

    manifest = {
        "dataset_slug": slug,
        "source_url": f"https://www.kaggle.com/datasets/{slug}",
        "title": meta.get("title") or slug,
        "dataset_version": meta.get("currentVersionNumber"),
        "last_updated": meta.get("lastUpdated"),
        "license": meta.get("licenseName") or "See Kaggle dataset page",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "acquisition_method": acquisition_method,
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size if archive_path.exists() else 0,
        "archive_sha256": sha256_file(archive_path) if archive_path.exists() else "",
    }
    if extra:
        manifest.update(extra)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def assign_near_duplicate_groups(records: List[Dict[str, Any]], max_hamming: int = 4) -> int:
    """Group near-duplicate images via 64-bit perceptual hash Hamming distance (bucketed union-find)."""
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


def stratified_group_train_val_test_split(
    y: np.ndarray,
    groups: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leakage-free 70/15/15 split keeping duplicate/subject groups strictly disjoint."""
    rng = np.random.default_rng(seed)
    n_classes = int(y.max()) + 1
    total_counts = np.bincount(y, minlength=n_classes).astype(np.float64)

    group_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        group_to_indices[str(grp)].append(idx)

    group_items = list(group_to_indices.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    target_per_split = np.outer(ratios, total_counts)
    current_per_split = np.zeros_like(target_per_split)
    split_indices: List[List[int]] = [[], [], []]

    for _grp, idxs in group_items:
        grp_counts = np.bincount(y[idxs], minlength=n_classes).astype(np.float64)
        best_split = 0
        best_cost = float("inf")
        for s in range(3):
            after = current_per_split[s] + grp_counts
            deficit = np.sum(((after - target_per_split[s]) / np.maximum(target_per_split[s], 1.0)) ** 2)
            if deficit < best_cost:
                best_cost = deficit
                best_split = s
        split_indices[best_split].extend(idxs)
        current_per_split[best_split] += grp_counts

    train_idx = np.array(sorted(split_indices[0]), dtype=int)
    val_idx = np.array(sorted(split_indices[1]), dtype=int)
    test_idx = np.array(sorted(split_indices[2]), dtype=int)

    g_tr, g_va, g_te = set(groups[train_idx]), set(groups[val_idx]), set(groups[test_idx])
    assert g_tr.isdisjoint(g_va) and g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te), "Group leakage detected!"

    return train_idx, val_idx, test_idx
