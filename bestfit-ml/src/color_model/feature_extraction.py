"""Phase 4 (Part B) — Numerical Garment Color Feature Extraction & Dataset Preparation."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ..common.image_utils import load_image_rgb, rgb_to_hex
from .config import CLEANED_DIR, PROCESSED_DIR, RANDOM_SEED
from .segmentation import GarmentSegmentationResult, segment_garment_foreground

RGB_BINS = 8
HSV_H_BINS = 12
HSV_S_BINS = 8
HSV_V_BINS = 8
LAB_BINS = 8


def build_color_feature_names() -> List[str]:
    names: List[str] = []
    for ch in ("r", "g", "b"):
        names.extend([f"rgb_{ch}_mean", f"rgb_{ch}_median", f"rgb_{ch}_std"])
    names.extend(
        [
            "hsv_h_sin_mean",
            "hsv_h_cos_mean",
            "hsv_h_circular_mean",
            "hsv_h_circular_spread",
            "hsv_s_mean",
            "hsv_s_median",
            "hsv_s_std",
            "hsv_v_mean",
            "hsv_v_median",
            "hsv_v_std",
        ]
    )
    for ch in ("l", "a", "b"):
        names.extend([f"lab_{ch}_mean", f"lab_{ch}_median", f"lab_{ch}_std"])
    names.extend(["lab_chroma_mean", "lab_chroma_median", "lab_chroma_std"])

    for ch in ("r", "g", "b"):
        names.extend([f"hist_rgb_{ch}_{i}" for i in range(RGB_BINS)])
    names.extend([f"hist_hsv_h_{i}" for i in range(HSV_H_BINS)])
    names.extend([f"hist_hsv_s_{i}" for i in range(HSV_S_BINS)])
    names.extend([f"hist_hsv_v_{i}" for i in range(HSV_V_BINS)])
    for ch in ("l", "a", "b"):
        names.extend([f"hist_lab_{ch}_{i}" for i in range(LAB_BINS)])

    for k in (1, 2, 3):
        names.extend(
            [
                f"cluster{k}_ratio",
                f"cluster{k}_r",
                f"cluster{k}_g",
                f"cluster{k}_b",
                f"cluster{k}_l",
                f"cluster{k}_a",
                f"cluster{k}_b_lab",
            ]
        )
    names.extend(
        [
            "cluster_de_1_2",
            "cluster_de_1_3",
            "is_multicolor_spread",
            "tex_gray_contrast",
            "tex_edge_density",
            "tex_colorfulness",
            "seg_fg_ratio",
            "seg_core_ratio",
        ]
    )
    return names


FEATURE_NAMES: List[str] = build_color_feature_names()


@dataclass
class ExtractedColorFeatures:
    vector: np.ndarray
    feature_dict: Dict[str, float]
    dominant_clusters: List[Dict[str, Any]]
    secondary_clusters: List[Dict[str, Any]]
    segmentation: GarmentSegmentationResult


def _norm_hist(values: np.ndarray, bins: int, value_range: Tuple[float, float]) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(bins, dtype=np.float32)
    return (hist / total).astype(np.float32)


def _compute_kmeans_clusters(
    rgb_px: np.ndarray, lab_px: np.ndarray
) -> Tuple[List[Dict[str, Any]], float, float]:
    n = len(lab_px)
    if n < 12:
        med_rgb = np.median(rgb_px, axis=0)
        med_lab = np.median(lab_px, axis=0)
        c = {
            "ratio": 1.0,
            "r": float(med_rgb[0]),
            "g": float(med_rgb[1]),
            "b": float(med_rgb[2]),
            "l": float(med_lab[0]),
            "a": float(med_lab[1]),
            "b_lab": float(med_lab[2]),
            "hex": rgb_to_hex(float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2])),
            "delta_e_to_primary": 0.0,
        }
        return [c, {**c, "ratio": 0.0}, {**c, "ratio": 0.0}], 0.0, 0.0

    if n > 2000:
        idx = np.linspace(0, n - 1, 2000, dtype=int)
        sub_rgb = rgb_px[idx]
        sub_lab = lab_px[idx]
    else:
        sub_rgb = rgb_px
        sub_lab = lab_px

    n_clusters = min(3, max(1, len(np.unique(sub_lab.round(1), axis=0))))
    if n_clusters == 1:
        med_rgb = np.mean(sub_rgb, axis=0)
        med_lab = np.mean(sub_lab, axis=0)
        c = {
            "ratio": 1.0,
            "r": float(med_rgb[0]),
            "g": float(med_rgb[1]),
            "b": float(med_rgb[2]),
            "l": float(med_lab[0]),
            "a": float(med_lab[1]),
            "b_lab": float(med_lab[2]),
            "hex": rgb_to_hex(float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2])),
            "delta_e_to_primary": 0.0,
        }
        return [c, {**c, "ratio": 0.0}, {**c, "ratio": 0.0}], 0.0, 0.0

    km = KMeans(n_clusters=n_clusters, n_init=3, max_iter=80, random_state=RANDOM_SEED)
    labels = km.fit_predict(sub_lab)
    counts = np.bincount(labels, minlength=n_clusters)
    order = np.argsort(-counts)

    clusters: List[Dict[str, Any]] = []
    total = float(len(labels))
    for k_idx in order:
        mask_k = labels == k_idx
        ratio = float(counts[k_idx]) / total
        m_rgb = sub_rgb[mask_k].mean(axis=0)
        m_lab = sub_lab[mask_k].mean(axis=0)
        clusters.append(
            {
                "ratio": ratio,
                "r": float(m_rgb[0]),
                "g": float(m_rgb[1]),
                "b": float(m_rgb[2]),
                "l": float(m_lab[0]),
                "a": float(m_lab[1]),
                "b_lab": float(m_lab[2]),
                "hex": rgb_to_hex(float(m_rgb[0]), float(m_rgb[1]), float(m_rgb[2])),
                "delta_e_to_primary": 0.0,
            }
        )

    while len(clusters) < 3:
        clusters.append({**clusters[-1], "ratio": 0.0})

    p_lab = np.array([clusters[0]["l"], clusters[0]["a"], clusters[0]["b_lab"]], dtype=np.float32)
    for c in clusters[1:]:
        c_lab = np.array([c["l"], c["a"], c["b_lab"]], dtype=np.float32)
        c["delta_e_to_primary"] = float(np.linalg.norm(c_lab - p_lab))

    return clusters, clusters[1]["delta_e_to_primary"], clusters[2]["delta_e_to_primary"]


def extract_color_features_from_rgb(
    rgb: np.ndarray,
    allow_grabcut: bool = True,
    external_mask: np.ndarray | None = None,
) -> ExtractedColorFeatures:
    """Extract fixed-order RGB/HSV/CIELAB/clustering/texture features from garment pixels."""
    seg = segment_garment_foreground(rgb, allow_grabcut=allow_grabcut, external_mask=external_mask)
    std_rgb = seg.rgb
    mask = seg.core_color_mask

    rgb_float = std_rgb.astype(np.float32) / 255.0
    hsv_u8 = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2HSV)
    lab_u8 = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    lab_true = np.empty_like(lab_u8)
    lab_true[:, :, 0] = lab_u8[:, :, 0] * (100.0 / 255.0)
    lab_true[:, :, 1] = lab_u8[:, :, 1] - 128.0
    lab_true[:, :, 2] = lab_u8[:, :, 2] - 128.0

    rgb_px = rgb_float[mask]
    lab_px = lab_true[mask]

    hsv_px = hsv_u8[mask].astype(np.float32)
    h_rad = hsv_px[:, 0] * (2.0 * math.pi / 180.0)
    s_norm = hsv_px[:, 1] / 255.0
    v_norm = hsv_px[:, 2] / 255.0

    vals: List[float] = []

    for ch in range(3):
        col = rgb_px[:, ch]
        vals.extend([float(col.mean()), float(np.median(col)), float(col.std())])

    weights = np.clip(s_norm, 0.05, 1.0)
    sin_mean = float(np.average(np.sin(h_rad), weights=weights))
    cos_mean = float(np.average(np.cos(h_rad), weights=weights))
    r_vec = math.hypot(sin_mean, cos_mean)
    circ_angle = math.atan2(sin_mean, cos_mean)
    if circ_angle < 0:
        circ_angle += 2.0 * math.pi
    circ_mean_norm = circ_angle / (2.0 * math.pi)
    circ_spread = max(0.0, 1.0 - r_vec)

    vals.extend(
        [
            sin_mean,
            cos_mean,
            circ_mean_norm,
            circ_spread,
            float(s_norm.mean()),
            float(np.median(s_norm)),
            float(s_norm.std()),
            float(v_norm.mean()),
            float(np.median(v_norm)),
            float(v_norm.std()),
        ]
    )

    lab_norm = np.column_stack(
        [
            lab_px[:, 0] / 100.0,
            (lab_px[:, 1] + 128.0) / 255.0,
            (lab_px[:, 2] + 128.0) / 255.0,
        ]
    )
    for ch in range(3):
        col = lab_norm[:, ch]
        vals.extend([float(col.mean()), float(np.median(col)), float(col.std())])

    chroma = np.sqrt(lab_px[:, 1] ** 2 + lab_px[:, 2] ** 2) / 181.0
    vals.extend([float(chroma.mean()), float(np.median(chroma)), float(chroma.std())])

    for ch in range(3):
        vals.extend(_norm_hist(rgb_px[:, ch], RGB_BINS, (0.0, 1.0)).tolist())
    vals.extend(_norm_hist(hsv_px[:, 0] / 180.0, HSV_H_BINS, (0.0, 1.0)).tolist())
    vals.extend(_norm_hist(s_norm, HSV_S_BINS, (0.0, 1.0)).tolist())
    vals.extend(_norm_hist(v_norm, HSV_V_BINS, (0.0, 1.0)).tolist())
    for ch in range(3):
        vals.extend(_norm_hist(lab_norm[:, ch], LAB_BINS, (0.0, 1.0)).tolist())

    clusters, de_1_2, de_1_3 = _compute_kmeans_clusters(rgb_px, lab_px)
    for c in clusters[:3]:
        vals.extend(
            [
                c["ratio"],
                c["r"],
                c["g"],
                c["b"],
                c["l"] / 100.0,
                (c["a"] + 128.0) / 255.0,
                (c["b_lab"] + 128.0) / 255.0,
            ]
        )

    is_multicolor_spread = (
        1.0 if (clusters[0]["ratio"] < 0.86 and clusters[1]["ratio"] >= 0.14 and de_1_2 >= 14.0) else 0.0
    )
    vals.extend([de_1_2 / 100.0, de_1_3 / 100.0, is_multicolor_spread])

    gray = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_fg = gray[mask]
    gray_contrast = float(gray_fg.std()) if len(gray_fg) else 0.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx ** 2 + gy ** 2)
    edge_density = float(np.mean(gmag[mask] > 0.12)) if np.count_nonzero(mask) else 0.0

    rg = rgb_px[:, 0] - rgb_px[:, 1]
    yb = 0.5 * (rgb_px[:, 0] + rgb_px[:, 1]) - rgb_px[:, 2]
    colorfulness = float(
        math.hypot(float(rg.std()), float(yb.std())) + 0.3 * math.hypot(float(rg.mean()), float(yb.mean()))
    )

    vals.extend([gray_contrast, edge_density, colorfulness, seg.fg_ratio, seg.core_ratio])

    vec = np.asarray(vals, dtype=np.float32)
    if len(vec) != len(FEATURE_NAMES):
        raise RuntimeError(f"Feature vector mismatch: got {len(vec)}, expected {len(FEATURE_NAMES)}")

    feature_dict = {name: float(v) for name, v in zip(FEATURE_NAMES, vec)}

    secondary_clusters: List[Dict[str, Any]] = []
    if clusters[0]["ratio"] < 0.86:
        for c in clusters[1:]:
            if c["ratio"] >= 0.14 and c["delta_e_to_primary"] >= 14.0:
                secondary_clusters.append(
                    {
                        "hex": c["hex"],
                        "percentage": round(c["ratio"] * 100.0, 1),
                        "deltaE": round(c["delta_e_to_primary"], 1),
                    }
                )

    return ExtractedColorFeatures(
        vector=vec,
        feature_dict=feature_dict,
        dominant_clusters=clusters,
        secondary_clusters=secondary_clusters,
        segmentation=seg,
    )


def _process_row(row_tuple: Tuple[str, str]) -> Tuple[str, Optional[np.ndarray], Optional[str]]:
    item_id, img_path_str = row_tuple
    try:
        rgb = load_image_rgb(Path(img_path_str))
        extracted = extract_color_features_from_rgb(rgb, allow_grabcut=False)
        return item_id, extracted.vector, extracted.segmentation.bg_method
    except Exception:
        return item_id, None, None


def build_color_feature_dataset(
    manifest_csv: Optional[Path] = None,
    max_workers: int = 4,
    limit: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Extract numerical garment-region feature matrix from cleaned manifest."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    m_path = manifest_csv or (CLEANED_DIR / "clean_manifest.csv")
    df = pd.read_csv(m_path, dtype={"id": str, "dup_group_id": str})
    if limit is not None and limit > 0:
        df = df.head(limit).copy()

    tasks = list(zip(df["id"].tolist(), df["image_path"].tolist()))
    vectors_by_id: Dict[str, np.ndarray] = {}
    seg_methods: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (item_id, vec, seg_method) in enumerate(pool.map(_process_row, tasks), start=1):
            if vec is not None:
                vectors_by_id[item_id] = vec
                seg_methods[item_id] = seg_method or "unknown"
            if idx % 2000 == 0:
                print(f"[Color Features] Extracted {idx:,}/{len(tasks):,} images...")

    valid_mask = df["id"].isin(vectors_by_id)
    kept_df = df[valid_mask].copy().reset_index(drop=True)

    feat_matrix = np.vstack([vectors_by_id[item_id] for item_id in kept_df["id"]])
    feat_df = pd.DataFrame(feat_matrix, columns=FEATURE_NAMES)
    feat_df.insert(0, "id", kept_df["id"].values)

    labels_df = kept_df[
        ["id", "canonical_color", "raw_shade", "articleType", "dup_group_id", "image_path"]
    ].copy()
    labels_df["seg_method"] = labels_df["id"].map(seg_methods)

    features_path = PROCESSED_DIR / "features.csv"
    labels_path = PROCESSED_DIR / "labels.csv"
    feat_df.to_csv(features_path, index=False)
    labels_df.to_csv(labels_path, index=False)
    print(f"[Color Features] Saved {len(feat_df):,} rows x {len(FEATURE_NAMES)} features -> {features_path}")
    return features_path, labels_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract garment color features from cleaned dataset.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    build_color_feature_dataset(max_workers=args.workers, limit=args.limit or None)


if __name__ == "__main__":
    main()
