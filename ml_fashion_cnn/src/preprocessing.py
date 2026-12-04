"""Domain-aligned preprocessing mapping RGB garment photos to 28x28x1 Fashion-MNIST tensors."""

from __future__ import annotations

import cv2
import numpy as np

from ml_color_classifier.src.segmentation import segment_garment_foreground
from .config import IMG_COLS, IMG_ROWS


def rgb_to_fashion_mnist_tensor(rgb: np.ndarray) -> np.ndarray:
    """Convert any RGB garment photo to a (1, 28, 28, 1) float32 Fashion-MNIST-aligned tensor.

    Fashion-MNIST encodes silhouettes on a zero background (0.0 = background, >0 = garment pixels).
    BestFit uploads are often garments photographed on white/light backgrounds, so we:
      1. Segment foreground via deterministic CIELAB/border segmentation.
      2. Crop tightly to the foreground bounding box inside a square canvas.
      3. Align intensity polarity so the background is 0.0 and garment texture spans [0.15, 1.0].
      4. Resize to 28x28 with INTER_AREA downsampling.
    """
    seg = segment_garment_foreground(rgb, allow_grabcut=False)
    std_rgb = seg.rgb
    mask = seg.foreground_mask

    gray = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    bg_pixels = gray[~mask]
    bg_median = float(np.median(bg_pixels)) if bg_pixels.size > 0 else 0.95

    # If photographed on a light studio background, invert luminance so garment stays positive on 0 bg
    if bg_median > 0.55:
        silhouette = np.clip(bg_median - gray, 0.0, 1.0)
        # Preserve faint details on bright white shirts using local gradient energy
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.sqrt(gx ** 2 + gy ** 2)
        silhouette = np.maximum(silhouette, np.clip(edge * 1.4, 0.0, 0.65))
    else:
        silhouette = gray.copy()

    # Zero out background strictly to match Fashion-MNIST convention
    silhouette = np.where(mask, silhouette, 0.0)

    fg_vals = silhouette[mask]
    if fg_vals.size > 0:
        p98 = float(np.percentile(fg_vals, 98))
        if p98 > 1e-4:
            silhouette = np.clip(silhouette / p98, 0.0, 1.0)
        # Ensure foreground silhouette never collapses near 0 for pale white-on-light shirts
        silhouette = np.where(mask, np.maximum(silhouette, 0.18), 0.0)

    ys, xs = np.where(mask)
    if ys.size > 0 and xs.size > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = silhouette[y0:y1, x0:x1]
    else:
        crop = silhouette

    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    pad = max(2, int(round(side * 0.14)))
    square = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.float32)
    y_off = pad + (side - ch) // 2
    x_off = pad + (side - cw) // 2
    square[y_off : y_off + ch, x_off : x_off + cw] = crop

    resized = cv2.resize(square, (IMG_COLS, IMG_ROWS), interpolation=cv2.INTER_AREA)
    resized = np.clip(resized, 0.0, 1.0).astype(np.float32)
    return resized.reshape(1, IMG_ROWS, IMG_COLS, 1)
