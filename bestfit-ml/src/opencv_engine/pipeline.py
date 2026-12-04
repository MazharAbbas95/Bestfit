"""Shared System 3 Production OpenCV Pipeline (Camera, Upload, Reprocessing)."""

from __future__ import annotations

import base64
import io
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from ..common.image_utils import encode_rgb_to_data_url
from .camera_image import apply_manual_crop_box, decode_camera_or_upload
from .color_regions import extract_color_regions
from .contour_analysis import analyze_garment_contours_and_texture
from .image_quality import analyze_image_quality
from .preprocessing import preprocess_garment_image
from .segmentation import segment_garment_hybrid


def _build_cutout_and_crop(
    rgb: np.ndarray,
    fg_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, str, str]:
    """Generate clean garment crop RGB + studio-white processed data URL + transparent PNG cutout."""
    bx, by, bw, bh = bbox
    h, w = rgb.shape[:2]
    pad_x = max(4, int(round(bw * 0.04)))
    pad_y = max(4, int(round(bh * 0.04)))
    x1 = max(0, bx - pad_x)
    y1 = max(0, by - pad_y)
    x2 = min(w, bx + bw + pad_x)
    y2 = min(h, by + bh + pad_y)

    cropped_rgb = rgb[y1:y2, x1:x2].copy()
    cropped_mask = fg_mask[y1:y2, x1:x2]

    # Studio-clean preview (garment over neutral #F5F4F7 studio background)
    studio_rgb = np.full_like(cropped_rgb, 245)
    studio_rgb[cropped_mask] = cropped_rgb[cropped_mask]
    studio_data_url = encode_rgb_to_data_url(studio_rgb, mime_type="image/jpeg", quality=88)

    # Transparent RGBA PNG cutout
    rgba = np.zeros((cropped_rgb.shape[0], cropped_rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = cropped_rgb
    rgba[:, :, 3] = (cropped_mask.astype(np.uint8)) * 255
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    cutout_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cutout_data_url = f"data:image/png;base64,{cutout_b64}"

    return cropped_rgb, studio_data_url, cutout_data_url


def process_garment_image(
    raw_bytes: Optional[bytes] = None,
    image_data_url: Optional[str] = None,
    crop_box: Optional[Dict[str, float]] = None,
    source_type: str = "upload",
) -> Dict[str, Any]:
    """Run unified OpenCV garment intelligence pipeline for camera, upload, or reprocessing."""
    t0 = time.perf_counter()
    rgb_orig, orient_meta = decode_camera_or_upload(raw_bytes=raw_bytes, image_data_url=image_data_url)

    cropped_input, applied_crop = apply_manual_crop_box(rgb_orig, crop_box)
    quality = analyze_image_quality(cropped_input)
    prep = preprocess_garment_image(cropped_input, max_dim=512)
    seg = segment_garment_hybrid(prep, has_manual_crop=(applied_crop is not None))

    contours = analyze_garment_contours_and_texture(
        rgb=prep.rgb,
        gray=prep.gray,
        fg_mask=seg.foreground_mask,
        bbox=seg.bbox,
        scale_to_original=prep.scale_to_original,
    )
    color_regions = extract_color_regions(prep.rgb, prep.lab, seg.core_mask)

    cropped_rgb, studio_data_url, cutout_data_url = _build_cutout_and_crop(
        prep.rgb, seg.foreground_mask, seg.bbox
    )

    # When segmentation failed, preserve original framing in studio_data_url
    if seg.segmentation_status == "failed":
        processed_data_url = encode_rgb_to_data_url(prep.rgb, mime_type="image/jpeg", quality=88)
    else:
        processed_data_url = studio_data_url

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "source_type": source_type,
        "orientation": orient_meta,
        "manual_crop_applied": applied_crop is not None,
        "manual_crop_box_px": (
            {"x": applied_crop[0], "y": applied_crop[1], "width": applied_crop[2], "height": applied_crop[3]}
            if applied_crop
            else None
        ),
        "image_quality": quality,
        "segmentation": {
            "status": seg.segmentation_status,
            "method": seg.segmentation_method,
            "confidence": seg.segmentation_confidence,
            "foreground_ratio": seg.fg_ratio,
            "border_bleed_risk": seg.border_bleed_risk,
            "fg_bg_contrast_lab": seg.fg_bg_contrast_lab,
            "manual_crop_recommended": seg.manual_crop_recommended,
            "multiple_objects_detected": seg.multiple_objects_detected,
            "warnings": seg.warnings,
        },
        "geometry": contours,
        "color_regions": color_regions,
        "source_rgb": cropped_input,
        "garment_crop_data_url": processed_data_url,
        "garment_cutout_png_data_url": cutout_data_url,
        "cropped_rgb": cropped_rgb,
        "cropped_mask": seg.foreground_mask[
            max(0, seg.bbox[1] - max(4, int(round(seg.bbox[3] * 0.04)))) : min(
                prep.rgb.shape[0], seg.bbox[1] + seg.bbox[3] + max(4, int(round(seg.bbox[3] * 0.04)))
            ),
            max(0, seg.bbox[0] - max(4, int(round(seg.bbox[2] * 0.04)))) : min(
                prep.rgb.shape[1], seg.bbox[0] + seg.bbox[2] + max(4, int(round(seg.bbox[2] * 0.04)))
            ),
        ],
        "latency_ms": latency_ms,
    }
