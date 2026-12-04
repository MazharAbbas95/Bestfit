"""Phase 9 (Part A) — Facial Expression Feature Extraction (HOG + Spatial LBP + Intensity Geometry)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern

from ..common.image_utils import load_image_rgb
from .config import CLEANED_DIR, FACE_NORM_SIZE, PROCESSED_DIR
from .face_detection import detect_and_normalize_face


def extract_expression_features_from_face(norm_face_gray: np.ndarray) -> np.ndarray:
    """Extract HOG + Spatial Uniform LBP + Regional Contrast/Symmetry features from 48x48 CLAHE face."""
    if norm_face_gray.shape != (FACE_NORM_SIZE, FACE_NORM_SIZE):
        face = cv2.resize(norm_face_gray, (FACE_NORM_SIZE, FACE_NORM_SIZE), interpolation=cv2.INTER_AREA)
    else:
        face = norm_face_gray

    face_f = face.astype(np.float32) / 255.0

    # 1. HOG features (48x48, 8 orientations, 8x8 cells, 2x2 blocks -> 5x5x4x8 = 800 dims)
    hog_vec = hog(
        face_f,
        orientations=8,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    # 2. Spatial Uniform LBP over 4x4 grid (16 cells * 10 uniform bins = 160 dims)
    lbp = local_binary_pattern(face, P=8, R=1, method="uniform")
    n_bins = 10
    lbp_feats: List[np.ndarray] = []
    cell_h, cell_w = FACE_NORM_SIZE // 4, FACE_NORM_SIZE // 4
    for r in range(4):
        for c in range(4):
            patch = lbp[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            hist, _ = np.histogram(patch.ravel(), bins=n_bins, range=(0, n_bins))
            s = float(hist.sum())
            lbp_feats.append((hist / max(s, 1.0)).astype(np.float32))
    lbp_vec = np.concatenate(lbp_feats)

    # 3. Regional facial intensity, gradient & horizontal symmetry stats (forehead, eyes, nose, mouth)
    regions = [
        face_f[0:12, 8:40],     # forehead/brows
        face_f[12:24, 6:22],    # left eye
        face_f[12:24, 26:42],   # right eye
        face_f[22:34, 16:32],   # nose bridge
        face_f[32:46, 10:38],   # mouth/jaw
    ]
    reg_stats: List[float] = []
    gx = cv2.Sobel(face_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(face_f, cv2.CV_32F, 0, 1, ksize=3)
    for reg in regions:
        reg_stats.extend([float(reg.mean()), float(reg.std())])

    # Mouth vs eye horizontal/vertical edge ratios + bilateral symmetry
    mouth_gx = float(np.abs(gx[32:46, 10:38]).mean())
    mouth_gy = float(np.abs(gy[32:46, 10:38]).mean())
    eye_gx = float(np.abs(gx[12:24, 6:42]).mean())
    eye_gy = float(np.abs(gy[12:24, 6:42]).mean())
    asym_l1 = float(np.mean(np.abs(face_f[:, :24] - np.fliplr(face_f[:, 24:]))))
    reg_stats.extend([mouth_gx, mouth_gy, eye_gx, eye_gy, asym_l1])

    vec = np.concatenate([hog_vec, lbp_vec, np.asarray(reg_stats, dtype=np.float32)])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _extract_row(row_tuple: Tuple[str, str]) -> Tuple[str, Optional[np.ndarray]]:
    sample_id, img_path_str = row_tuple
    try:
        rgb = load_image_rgb(Path(img_path_str))
        det = detect_and_normalize_face(rgb, assume_cropped_dataset_face=True)
        if det.normalized_face_gray is None:
            return sample_id, None
        return sample_id, extract_expression_features_from_face(det.normalized_face_gray)
    except Exception:
        return sample_id, None


def build_expression_feature_dataset(
    manifest_csv: Optional[Path] = None,
    max_workers: int = 4,
    limit: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Extract HOG+LBP+regional feature matrix into compressed .npz + labels.csv."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    m_path = manifest_csv or (CLEANED_DIR / "clean_manifest.csv")
    df = pd.read_csv(m_path, dtype={"id": str, "dup_group_id": str})
    if limit is not None and limit > 0:
        df = df.head(limit).copy()

    tasks = list(zip(df["id"].tolist(), df["image_path"].tolist()))
    vecs_by_id: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (sid, vec) in enumerate(pool.map(_extract_row, tasks), start=1):
            if vec is not None:
                vecs_by_id[sid] = vec
            if idx % 5000 == 0:
                print(f"[Expression Features] Extracted {idx:,}/{len(tasks):,} faces...", flush=True)

    kept_df = df[df["id"].isin(vecs_by_id)].copy().reset_index(drop=True)
    X = np.vstack([vecs_by_id[sid] for sid in kept_df["id"]]).astype(np.float32)

    features_path = PROCESSED_DIR / "features.npz"
    labels_path = PROCESSED_DIR / "labels.csv"
    np.savez_compressed(features_path, X=X, ids=kept_df["id"].to_numpy(dtype=str))
    kept_df[["id", "expression", "raw_label", "original_split", "dup_group_id", "image_path"]].to_csv(
        labels_path, index=False
    )
    print(f"[Expression Features] Saved {X.shape[0]:,} x {X.shape[1]} features -> {features_path}")
    return features_path, labels_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract facial expression features from cleaned FER-2013.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    build_expression_feature_dataset(max_workers=args.workers, limit=args.limit or None)


if __name__ == "__main__":
    main()
