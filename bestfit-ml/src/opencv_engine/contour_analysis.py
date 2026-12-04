"""OpenCV Contour, Shape & Pattern Visual Statistics (No Fabric/Semantic Guessing)."""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np


def analyze_garment_contours_and_texture(
    rgb: np.ndarray,
    gray: np.ndarray,
    fg_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    scale_to_original: float = 1.0,
) -> Dict[str, Any]:
    """Compute geometric contour metrics and observable visual pattern statistics."""
    h, w = fg_mask.shape
    mask_u8 = fg_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(main_cnt))
        perimeter = float(cv2.arcLength(main_cnt, True))
        hull = cv2.convexHull(main_cnt)
        hull_area = max(1.0, float(cv2.contourArea(hull)))
        solidity = area / hull_area
        bx, by, bw, bh = cv2.boundingRect(main_cnt)
        rect_area = max(1.0, float(bw * bh))
        extent = area / rect_area
        aspect_ratio = bw / max(1.0, float(bh))
        compactness = (4.0 * np.pi * area) / max(1.0, perimeter ** 2)
    else:
        bx, by, bw, bh = bbox
        area = float(np.count_nonzero(fg_mask))
        perimeter = 0.0
        solidity = 0.0
        extent = 0.0
        aspect_ratio = bw / max(1.0, float(bh))
        compactness = 0.0

    # Observable pixel/pattern statistics strictly inside foreground mask
    fg_bool = fg_mask > 0
    if np.count_nonzero(fg_bool) > 16:
        gx = cv2.Sobel(gray.astype(np.float32) / 255.0, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray.astype(np.float32) / 255.0, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        edge_density = float(np.mean(grad_mag[fg_bool] > 0.12))
        horizontal_edge_ratio = float(np.mean(np.abs(gy[fg_bool])) / max(1e-5, np.mean(np.abs(gx[fg_bool]) + np.abs(gy[fg_bool]))))
        texture_variance = float(cv2.Laplacian(gray, cv2.CV_64F)[fg_bool].var())
        luminance_std = float(gray[fg_bool].std())
    else:
        edge_density = 0.0
        horizontal_edge_ratio = 0.5
        texture_variance = 0.0
        luminance_std = 0.0

    # Vertical bilateral symmetry inside bounding box
    symmetry_score = 0.0
    if bw >= 8 and bh >= 8:
        crop_mask = fg_mask[by : by + bh, bx : bx + bw].astype(np.float32)
        flipped = np.fliplr(crop_mask)
        union = np.sum((crop_mask + flipped) > 0)
        inter = np.sum((crop_mask * flipped) > 0)
        symmetry_score = float(inter / max(1.0, union))

    return {
        "contour_count": len(contours),
        "bounding_box_processed": {"x": int(bx), "y": int(by), "width": int(bw), "height": int(bh)},
        "bounding_box_original": {
            "x": int(round(bx * scale_to_original)),
            "y": int(round(by * scale_to_original)),
            "width": int(round(bw * scale_to_original)),
            "height": int(round(bh * scale_to_original)),
        },
        "garment_dimensions_px": {
            "width": int(round(bw * scale_to_original)),
            "height": int(round(bh * scale_to_original)),
        },
        "frame_dimensions_processed": {"width": int(w), "height": int(h)},
        "area_px": round(area * (scale_to_original ** 2), 1),
        "perimeter_px": round(perimeter * scale_to_original, 1),
        "aspect_ratio": round(aspect_ratio, 3),
        "solidity": round(solidity, 3),
        "extent": round(extent, 3),
        "compactness": round(compactness, 3),
        "symmetry_score": round(symmetry_score, 3),
        "pattern_statistics": {
            "edge_density": round(edge_density, 4),
            "horizontal_edge_share": round(horizontal_edge_ratio, 3),
            "texture_energy_laplacian": round(texture_variance, 2),
            "luminance_std": round(luminance_std, 2),
        },
    }
