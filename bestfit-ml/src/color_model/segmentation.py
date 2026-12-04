"""Phase 4 (Part A) — Garment-Region Segmentation for Color Classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np

from ..common.image_utils import resize_preserving_aspect
from .config import TARGET_IMAGE_SIZE


@dataclass
class GarmentSegmentationResult:
    rgb: np.ndarray
    foreground_mask: np.ndarray
    core_color_mask: np.ndarray
    bg_method: str
    fg_ratio: float
    core_ratio: float
    border_bleed_risk: float
    border_mad: float
    segmentation_ok: bool
    warnings: List[str] = field(default_factory=list)


def _compute_border_quadrant_distance(lab: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = lab.shape[:2]
    band = max(2, min(6, min(h, w) // 12))

    top = lab[:band, :, :].reshape(-1, 3)
    bottom = lab[h - band :, :, :].reshape(-1, 3)
    left = lab[:, :band, :].reshape(-1, 3)
    right = lab[:, w - band :, :].reshape(-1, 3)

    edge_medians = [np.median(edge, axis=0) for edge in (top, left, right, bottom)]
    top_left_right = np.vstack([top, left, right])
    global_med = np.median(top_left_right, axis=0)
    border_mad = float(np.median(np.linalg.norm(top_left_right - global_med, axis=1)))

    dists = [np.linalg.norm(lab - med, axis=2) for med in edge_medians]
    min_dist = np.minimum(np.minimum(dists[0], dists[1]), np.minimum(dists[2], dists[3]))
    return min_dist.astype(np.float32), border_mad


def _keep_central_components(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask

    total_area = h * w
    cx_min, cx_max = w * 0.22, w * 0.78
    cy_min, cy_max = h * 0.18, h * 0.82

    kept = np.zeros_like(mask, dtype=bool)
    largest_idx = -1
    largest_area = 0

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < max(16, int(0.005 * total_area)):
            continue
        cx, cy = centroids[lbl]
        if area > largest_area:
            largest_area = area
            largest_idx = lbl
        if cx_min <= cx <= cx_max and cy_min <= cy <= cy_max:
            kept[labels == lbl] = True

    if not kept.any() and largest_idx > 0:
        kept[labels == largest_idx] = True
    return kept


def _run_grabcut_refinement(
    rgb: np.ndarray, init_fg: np.ndarray, border_dist: np.ndarray, thresh: float
) -> np.ndarray:
    h, w = rgb.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    gc_mask[:2, :] = cv2.GC_BGD
    gc_mask[:, :2] = cv2.GC_BGD
    gc_mask[:, w - 2 :] = cv2.GC_BGD

    yy, xx = np.ogrid[:h, :w]
    central_ellipse = (((xx - w / 2.0) / (w * 0.32)) ** 2 + ((yy - h / 2.0) / (h * 0.36)) ** 2) <= 1.0

    gc_mask[init_fg] = cv2.GC_PR_FGD
    definite_fg = init_fg & central_ellipse & (border_dist > max(thresh * 1.35, 18.0))
    if np.count_nonzero(definite_fg) >= max(24, int(0.03 * h * w)):
        gc_mask[definite_fg] = cv2.GC_FGD
    else:
        inner_core = (((xx - w / 2.0) / (w * 0.16)) ** 2 + ((yy - h / 2.0) / (h * 0.20)) ** 2) <= 1.0
        gc_mask[inner_core] = cv2.GC_PR_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return init_fg

    try:
        cv2.grabCut(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            2,
            cv2.GC_INIT_WITH_MASK,
        )
        return (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    except Exception:
        return init_fg


def _trim_shadows_and_highlights(rgb: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    if np.count_nonzero(fg_mask) < 40:
        return fg_mask

    eroded = cv2.erode(fg_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
    working = eroded if np.count_nonzero(eroded) >= max(80, int(0.45 * np.count_nonzero(fg_mask))) else fg_mask

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    L = lab[:, :, 0] * (100.0 / 255.0)
    S = hsv[:, :, 1] / 255.0

    fg_L = L[working]
    med_L = float(np.median(fg_L))

    keep = working.copy()
    if med_L > 42.0:
        deep_shadow = L < max(10.0, med_L - 32.0)
        if np.mean(deep_shadow[working]) < 0.20:
            keep &= ~deep_shadow
    if med_L < 74.0:
        glare = (L > min(96.0, med_L + 32.0)) & (S < 0.14)
        if np.mean(glare[working]) < 0.08:
            keep &= ~glare

    if np.count_nonzero(keep) < max(40, int(0.25 * np.count_nonzero(fg_mask))):
        return working
    return keep


def segment_garment_foreground(
    rgb: np.ndarray,
    allow_grabcut: bool = True,
    external_mask: np.ndarray | None = None,
) -> GarmentSegmentationResult:
    """Segment garment pixels from background; supports precomputed mask from System 3."""
    std_rgb = resize_preserving_aspect(rgb, TARGET_IMAGE_SIZE)
    h, w = std_rgb.shape[:2]
    total_px = float(h * w)
    warnings: List[str] = []

    gray = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    if external_mask is not None:
        resized_mask = cv2.resize(
            external_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        ) > 0
        fg_mask = resized_mask
        fg_ratio = float(np.count_nonzero(fg_mask)) / total_px
        bg_method = "external_opencv_mask"
        border_mad = 0.0
    else:
        lab = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        border_dist, border_mad = _compute_border_quadrant_distance(lab)
        thresh = max(11.0, min(28.0, 9.5 + 1.4 * border_mad))
        raw_mask = border_dist > thresh

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        fg_mask = _keep_central_components(cleaned.astype(bool))

        fg_ratio = float(np.count_nonzero(fg_mask)) / total_px
        bg_method = "lab_border_distance"

        if allow_grabcut and (border_mad > 10.0 or fg_ratio < 0.12 or fg_ratio > 0.84):
            gc_mask = _run_grabcut_refinement(std_rgb, fg_mask, border_dist, thresh)
            gc_mask = _keep_central_components(gc_mask)
            gc_ratio = float(np.count_nonzero(gc_mask)) / total_px
            if 0.08 <= gc_ratio <= 0.90:
                fg_mask = gc_mask
                fg_ratio = gc_ratio
                bg_method = "grabcut_border_init"

        if fg_ratio < 0.07 or fg_ratio > 0.94:
            warnings.append("low_border_contrast_center_fallback")
            yy, xx = np.ogrid[:h, :w]
            ellipse = (((xx - w / 2.0) / (w * 0.28)) ** 2 + ((yy - h / 2.0) / (h * 0.34)) ** 2) <= 1.0
            fg_mask = ellipse
            fg_ratio = float(np.count_nonzero(fg_mask)) / total_px
            bg_method = "center_elliptical_fallback"

    border_ring = np.zeros((h, w), dtype=bool)
    border_ring[:2, :] = True
    border_ring[-2:, :] = True
    border_ring[:, :2] = True
    border_ring[:, -2:] = True
    border_bleed_risk = float(np.count_nonzero(fg_mask & border_ring)) / float(np.count_nonzero(border_ring))

    if border_bleed_risk > 0.45:
        warnings.append("garment_touches_frame_border")
    if float(grad_mag[fg_mask].mean()) < 4.0 and bg_method == "center_elliptical_fallback":
        warnings.append("very_low_foreground_background_separation")

    core_mask = _trim_shadows_and_highlights(std_rgb, fg_mask)
    core_ratio = float(np.count_nonzero(core_mask)) / total_px
    segmentation_ok = (
        (0.08 <= fg_ratio <= 0.92)
        and (bg_method != "center_elliptical_fallback")
        and (border_bleed_risk < 0.55)
    )

    return GarmentSegmentationResult(
        rgb=std_rgb,
        foreground_mask=fg_mask,
        core_color_mask=core_mask,
        bg_method=bg_method,
        fg_ratio=round(fg_ratio, 4),
        core_ratio=round(core_ratio, 4),
        border_bleed_risk=round(border_bleed_risk, 4),
        border_mad=round(border_mad, 3),
        segmentation_ok=segmentation_ok,
        warnings=warnings,
    )
