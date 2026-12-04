"""OpenCV Image Quality Analysis (Sharpness, Exposure, Dynamic Range, Border Clutter)."""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np


def analyze_image_quality(rgb: np.ndarray) -> Dict[str, Any]:
    """Assess image sharpness, brightness, contrast, clipping, and background clutter."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0

    mean_lum = float(gray.mean())
    lum_std = float(gray.std())
    sharpness_laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    clipped_white_ratio = float(np.mean((rgb[:, :, 0] >= 250) & (rgb[:, :, 1] >= 250) & (rgb[:, :, 2] >= 250)))
    clipped_black_ratio = float(np.mean((rgb[:, :, 0] <= 10) & (rgb[:, :, 1] <= 10) & (rgb[:, :, 2] <= 10)))

    # Border ring clutter in CIELAB
    band = max(4, min(14, min(h, w) // 14))
    top = lab[:band, :, :].reshape(-1, 3)
    left = lab[:, :band, :].reshape(-1, 3)
    right = lab[:, w - band :, :].reshape(-1, 3)
    border_px = np.vstack([top, left, right])
    border_med = np.median(border_px, axis=0)
    border_mad = float(np.median(np.linalg.norm(border_px - border_med, axis=1)))

    gx = cv2.Sobel(gray.astype(np.float32) / 255.0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32) / 255.0, cv2.CV_32F, 0, 1, ksize=3)
    edge_contrast = float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))

    warnings: List[str] = []
    if min(h, w) < 160:
        warnings.append("Low resolution image; capture closer for cleaner garment edges.")
    if sharpness_laplacian < 45.0:
        warnings.append("Image appears slightly blurry or out of focus.")
    if mean_lum < 48.0:
        warnings.append("Image is dark/underexposed; move to brighter neutral lighting.")
    elif mean_lum > 228.0:
        warnings.append("Image is overexposed; reduce direct glare.")
    if lum_std < 18.0:
        warnings.append("Low tonal contrast across image.")
    if clipped_white_ratio > 0.55 and border_mad < 4.0:
        warnings.append("Strong white background or highlight clipping detected.")
    if clipped_black_ratio > 0.45:
        warnings.append("Heavy shadow clipping detected.")
    if border_mad > 16.0:
        warnings.append("Complex or cluttered room/fabric background detected around frame edges.")

    quality_score = 1.0
    if sharpness_laplacian < 45.0:
        quality_score -= 0.25
    if mean_lum < 48.0 or mean_lum > 228.0:
        quality_score -= 0.20
    if lum_std < 18.0:
        quality_score -= 0.20
    if min(h, w) < 160:
        quality_score -= 0.15
    if border_mad > 18.0:
        quality_score -= 0.10
    quality_score = round(float(np.clip(quality_score, 0.05, 1.0)), 3)

    return {
        "width": int(w),
        "height": int(h),
        "mean_luminance": round(mean_lum, 2),
        "luminance_std": round(lum_std, 2),
        "sharpness_laplacian": round(sharpness_laplacian, 2),
        "edge_contrast": round(edge_contrast, 4),
        "clipped_white_ratio": round(clipped_white_ratio, 4),
        "clipped_black_ratio": round(clipped_black_ratio, 4),
        "border_clutter_mad": round(border_mad, 3),
        "quality_score": quality_score,
        "quality_ok": quality_score >= 0.65 and min(h, w) >= 120,
        "warnings": warnings,
    }
