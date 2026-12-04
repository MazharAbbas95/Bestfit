"""Hybrid OpenCV Background Separation & Garment Segmentation Pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .preprocessing import PreprocessedImage


@dataclass
class OpenCVSegmentationOutput:
    foreground_mask: np.ndarray
    core_mask: np.ndarray
    bbox: Tuple[int, int, int, int]
    fg_ratio: float
    border_bleed_risk: float
    fg_bg_contrast_lab: float
    segmentation_method: str
    segmentation_confidence: float
    segmentation_status: str  # 'success' | 'low_confidence' | 'failed'
    manual_crop_recommended: bool
    multiple_objects_detected: bool
    warnings: List[str] = field(default_factory=list)


def _border_distance_map(lab: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = lab.shape[:2]
    band = max(4, min(14, min(h, w) // 14))
    top = lab[:band, :, :].reshape(-1, 3)
    bottom = lab[h - band :, :, :].reshape(-1, 3)
    left = lab[:, :band, :].reshape(-1, 3)
    right = lab[:, w - band :, :].reshape(-1, 3)

    medians = [np.median(e, axis=0) for e in (top, left, right, bottom)]
    tlr = np.vstack([top, left, right])
    global_med = np.median(tlr, axis=0)
    border_mad = float(np.median(np.linalg.norm(tlr - global_med, axis=1)))

    dists = [np.linalg.norm(lab - m, axis=2) for m in medians]
    min_dist = np.minimum(np.minimum(dists[0], dists[1]), np.minimum(dists[2], dists[3]))
    return min_dist.astype(np.float32), border_mad


def _edge_saliency_mask(rgb_enhanced: np.ndarray) -> np.ndarray:
    """Detect garment silhouette via multi-channel adaptive Canny + border flood-fill."""
    h, w = rgb_enhanced.shape[:2]
    gray = cv2.cvtColor(rgb_enhanced, cv2.COLOR_RGB2GRAY)
    med = float(np.median(gray))
    low = max(12, int(0.45 * med))
    high = min(220, max(45, int(1.25 * med)))

    edges = cv2.Canny(gray, low, high)
    for ch in range(3):
        edges = cv2.bitwise_or(edges, cv2.Canny(rgb_enhanced[:, :, ch], 25, 85))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Flood fill background from image borders on inverse edge barrier
    inv = cv2.bitwise_not(closed)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    inv_work = inv.copy()
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if inv_work[sy, sx] > 0:
            cv2.floodFill(inv_work, ff_mask, (sx, sy), 128)
    bg_filled = ff_mask[1:-1, 1:-1] > 0
    fg = (~bg_filled) | (closed > 0)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    return fg > 0


def _select_primary_garment_component(mask: np.ndarray, lab: np.ndarray | None = None) -> Tuple[np.ndarray, bool]:
    h, w = mask.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask, False

    total_area = float(h * w)
    significant_components: List[Tuple[int, int, float]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < max(64, int(0.015 * total_area)):
            continue
        cx, cy = centroids[lbl]
        dist_center = np.hypot((cx - w / 2.0) / (w / 2.0), (cy - h / 2.0) / (h / 2.0))
        centrality = max(0.25, 1.25 - dist_center)
        score = area * centrality
        significant_components.append((lbl, area, score))

    if not significant_components:
        return mask, False

    significant_components.sort(key=lambda x: x[2], reverse=True)
    best_lbl, best_area, _ = significant_components[0]
    selected = labels == best_lbl
    primary_lab_med = np.median(lab[selected], axis=0) if lab is not None and np.any(selected) else None

    unrelated_large_objs = 0
    # Keep symmetrical / same-color paired items (e.g., pair of shoes) without misflagging as scene clutter
    for lbl, area, _ in significant_components[1:]:
        cx, cy = centroids[lbl]
        in_inner_zone = (0.12 * w <= cx <= 0.88 * w) and (0.12 * h <= cy <= 0.88 * h)
        in_core_zone = (0.28 * w <= cx <= 0.72 * w) and (0.22 * h <= cy <= 0.78 * h)

        is_matching_pair = False
        if in_inner_zone and area >= 0.32 * best_area and primary_lab_med is not None and lab is not None:
            comp_mask = labels == lbl
            comp_lab_med = np.median(lab[comp_mask], axis=0)
            if float(np.linalg.norm(comp_lab_med - primary_lab_med)) <= 26.0:
                is_matching_pair = True

        if is_matching_pair or (area >= 0.08 * total_area and in_core_zone):
            selected |= labels == lbl
        elif area >= 0.06 * total_area:
            unrelated_large_objs += 1

    multiple_detected = unrelated_large_objs >= 1
    return selected, multiple_detected


def _refine_with_grabcut(
    bgr: np.ndarray,
    init_fg: np.ndarray,
    border_dist: np.ndarray,
    thresh: float,
    has_manual_crop: bool,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    if not has_manual_crop:
        gc_mask[:3, :] = cv2.GC_BGD
        gc_mask[:, :3] = cv2.GC_BGD
        gc_mask[:, w - 3 :] = cv2.GC_BGD

    yy, xx = np.ogrid[:h, :w]
    center_ell = (((xx - w / 2.0) / (w * 0.42)) ** 2 + ((yy - h / 2.0) / (h * 0.44)) ** 2) <= 1.0
    gc_mask[init_fg] = cv2.GC_PR_FGD

    definite_fg = init_fg & center_ell & (border_dist > max(thresh * 1.25, 16.0))
    if np.count_nonzero(definite_fg) >= max(48, int(0.03 * h * w)):
        gc_mask[definite_fg] = cv2.GC_FGD
    else:
        inner = (((xx - w / 2.0) / (w * 0.16)) ** 2 + ((yy - h / 2.0) / (h * 0.20)) ** 2) <= 1.0
        gc_mask[inner] = cv2.GC_PR_FGD

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return init_fg

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        out = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        return out
    except Exception:
        return init_fg


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled > 0


def segment_garment_hybrid(
    prep: PreprocessedImage,
    has_manual_crop: bool = False,
) -> OpenCVSegmentationOutput:
    """Segment garment from arbitrary backgrounds using CIELAB border distance + edges + GrabCut."""
    h, w = prep.rgb.shape[:2]
    total_px = float(h * w)
    warnings: List[str] = []

    border_dist, border_mad = _border_distance_map(prep.lab)
    thresh = max(10.5, min(28.0, 9.0 + 1.35 * border_mad))
    lab_mask = border_dist > thresh
    edge_mask = _edge_saliency_mask(prep.rgb_enhanced_edges)

    # Combine color-distance mask with edge-enclosed foreground when border contrast is low
    lab_ratio = float(np.count_nonzero(lab_mask)) / total_px
    edge_ratio = float(np.count_nonzero(edge_mask)) / total_px

    if 0.10 <= lab_ratio <= 0.85:
        combined = lab_mask | (edge_mask & (border_dist > thresh * 0.65))
        method = "hybrid_lab_edge"
    elif 0.10 <= edge_ratio <= 0.86:
        combined = edge_mask
        method = "edge_saliency"
    else:
        combined = lab_mask
        method = "lab_border_distance"

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(combined.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    primary_mask, multiple_detected = _select_primary_garment_component(cleaned > 0, prep.lab)

    fg_ratio = float(np.count_nonzero(primary_mask)) / total_px
    if (border_mad > 9.0 or fg_ratio < 0.12 or fg_ratio > 0.84 or multiple_detected) and not (
        has_manual_crop and 0.25 <= fg_ratio <= 0.94
    ):
        gc_mask = _refine_with_grabcut(prep.bgr, primary_mask, border_dist, thresh, has_manual_crop)
        gc_mask, gc_multi = _select_primary_garment_component(gc_mask, prep.lab)
        gc_ratio = float(np.count_nonzero(gc_mask)) / total_px
        if 0.08 <= gc_ratio <= 0.90:
            primary_mask = gc_mask
            fg_ratio = gc_ratio
            multiple_detected = multiple_detected or gc_multi
            method = "hybrid_grabcut_refined"

    primary_mask = _fill_mask_holes(primary_mask)
    fg_ratio = float(np.count_nonzero(primary_mask)) / total_px

    if has_manual_crop and (fg_ratio < 0.12 or fg_ratio > 0.95):
        # User explicitly cropped around the garment; trust inner 88% of manual crop
        yy, xx = np.ogrid[:h, :w]
        primary_mask = (xx >= w * 0.05) & (xx <= w * 0.95) & (yy >= h * 0.05) & (yy <= h * 0.95)
        fg_ratio = float(np.count_nonzero(primary_mask)) / total_px
        method = "manual_crop_foreground"

    border_ring = np.zeros((h, w), dtype=bool)
    border_ring[:3, :] = True
    border_ring[-3:, :] = True
    border_ring[:, :3] = True
    border_ring[:, -3:] = True
    border_bleed_risk = float(np.count_nonzero(primary_mask & border_ring)) / float(
        max(1, np.count_nonzero(border_ring))
    )

    bg_mask = ~primary_mask
    if np.count_nonzero(primary_mask) > 10 and np.count_nonzero(bg_mask) > 10:
        fg_med_lab = np.median(prep.lab[primary_mask], axis=0)
        bg_med_lab = np.median(prep.lab[bg_mask], axis=0)
        fg_bg_contrast_lab = float(np.linalg.norm(fg_med_lab - bg_med_lab))
    else:
        fg_bg_contrast_lab = 0.0

    # Bounding box
    ys, xs = np.where(primary_mask)
    if len(xs) > 0:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bbox = (x1, y1, x2 - x1 + 1, y2 - y1 + 1)
    else:
        bbox = (0, 0, w, h)

    # Core mask (eroded to avoid background bleed at garment edges)
    eroded = cv2.erode(primary_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    core_mask = eroded if np.count_nonzero(eroded) >= max(80, int(0.45 * np.count_nonzero(primary_mask))) else primary_mask

    # Confidence calculation
    conf = 0.88
    if fg_ratio < 0.07 or fg_ratio > 0.93:
        conf -= 0.45
        warnings.append("Unusual foreground coverage; garment may be clipped or poorly separated.")
    if border_bleed_risk > 0.45 and not has_manual_crop:
        conf -= 0.25
        warnings.append("Garment touches frame border; background separation confidence reduced.")
    if fg_bg_contrast_lab < 12.0:
        conf -= 0.25
        warnings.append("Low color contrast between garment and background.")
    if border_mad > 18.0:
        conf -= 0.12
        warnings.append("Cluttered background around frame perimeter.")
    if multiple_detected:
        conf -= 0.10
        warnings.append("Multiple distinct objects detected; isolated most central garment region.")

    conf = round(float(np.clip(conf, 0.05, 0.98)), 3)
    if conf >= 0.62 and (0.07 <= fg_ratio <= 0.93):
        status = "success"
    elif conf >= 0.40 and (0.05 <= fg_ratio <= 0.95):
        status = "low_confidence"
    else:
        status = "failed"

    manual_crop_recommended = status != "success"

    return OpenCVSegmentationOutput(
        foreground_mask=primary_mask,
        core_mask=core_mask,
        bbox=bbox,
        fg_ratio=round(fg_ratio, 4),
        border_bleed_risk=round(border_bleed_risk, 4),
        fg_bg_contrast_lab=round(fg_bg_contrast_lab, 2),
        segmentation_method=method,
        segmentation_confidence=conf,
        segmentation_status=status,
        manual_crop_recommended=manual_crop_recommended,
        multiple_objects_detected=multiple_detected,
        warnings=warnings,
    )
