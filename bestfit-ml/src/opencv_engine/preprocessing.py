"""OpenCV Preprocessing & Multi-Color-Space Preparation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..common.image_utils import resize_preserving_aspect


@dataclass
class PreprocessedImage:
    rgb: np.ndarray
    rgb_enhanced_edges: np.ndarray
    bgr: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray
    gray: np.ndarray
    scale_to_original: float


def preprocess_garment_image(rgb: np.ndarray, max_dim: int = 512) -> PreprocessedImage:
    """Resize preserving aspect ratio and build normalized RGB/HSV/LAB/edge-enhanced views."""
    orig_max = max(rgb.shape[:2])
    std_rgb = resize_preserving_aspect(rgb, max_dim=max_dim)
    scale = orig_max / float(max(std_rgb.shape[:2]))

    bgr = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2HSV)
    lab_u8 = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2GRAY)

    # Edge-enhanced copy via mild bilateral smoothing + CLAHE on L-channel (used ONLY for edges/contours, not color)
    denoised = cv2.bilateralFilter(std_rgb, d=5, sigmaColor=35, sigmaSpace=35)
    lab_clahe = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab_clahe[:, :, 0] = clahe.apply(lab_clahe[:, :, 0])
    rgb_enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    lab_true = lab_u8.astype(np.float32)
    lab_true[:, :, 0] *= 100.0 / 255.0
    lab_true[:, :, 1] -= 128.0
    lab_true[:, :, 2] -= 128.0

    return PreprocessedImage(
        rgb=std_rgb,
        rgb_enhanced_edges=rgb_enhanced,
        bgr=bgr,
        hsv=hsv,
        lab=lab_true,
        gray=gray,
        scale_to_original=scale,
    )
