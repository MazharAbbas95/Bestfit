"""Camera capture & upload image decoding with EXIF orientation correction."""

from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageOps

from ..common.image_utils import decode_data_url_bytes, decode_image_bytes_to_rgb
from ..common.validation import validate_runtime_rgb


def extract_orientation_metadata(raw_bytes: bytes) -> Dict[str, Any]:
    """Inspect image format, original dimensions, and EXIF orientation tag before transposing."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        fmt = str(im.format or "UNKNOWN").upper()
        orig_w, orig_h = im.size
        orientation_tag = 1
        try:
            exif = im.getexif()
            if exif:
                for k, v in ExifTags.TAGS.items():
                    if v == "Orientation":
                        orientation_tag = int(exif.get(k, 1) or 1)
                        break
        except Exception:
            orientation_tag = 1

    return {
        "format": fmt,
        "original_width": int(orig_w),
        "original_height": int(orig_h),
        "exif_orientation": orientation_tag,
        "orientation_corrected": orientation_tag != 1,
    }


def decode_camera_or_upload(
    raw_bytes: Optional[bytes] = None,
    image_data_url: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode bytes or base64 data URL into EXIF-oriented uint8 RGB array + metadata."""
    mime_type = "image/unknown"
    if raw_bytes is None:
        if not image_data_url:
            raise ValueError("Either raw_bytes or image_data_url is required.")
        mime_type, raw_bytes = decode_data_url_bytes(image_data_url, max_bytes=max_bytes)
    else:
        if len(raw_bytes) == 0 or len(raw_bytes) > max_bytes:
            raise ValueError("Uploaded image is empty or exceeds size limit.")

    orient_meta = extract_orientation_metadata(raw_bytes)
    rgb = decode_image_bytes_to_rgb(raw_bytes)
    validate_runtime_rgb(rgb, min_dim=24, max_dim=6000)

    orient_meta["mime_type"] = mime_type
    orient_meta["oriented_width"] = int(rgb.shape[1])
    orient_meta["oriented_height"] = int(rgb.shape[0])
    return rgb, orient_meta


def apply_manual_crop_box(
    rgb: np.ndarray,
    crop_box: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Apply normalized [0..1] or pixel manual crop box (x, y, w, h) when provided by user."""
    if not crop_box:
        return rgb, None

    h, w = rgb.shape[:2]
    x = float(crop_box.get("x", 0.0))
    y = float(crop_box.get("y", 0.0))
    cw = float(crop_box.get("width", crop_box.get("w", 1.0)))
    ch = float(crop_box.get("height", crop_box.get("h", 1.0)))

    # Support normalized (0..1) coordinates or pixel coordinates
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and cw <= 1.05 and ch <= 1.05:
        px = int(round(x * w))
        py = int(round(y * h))
        pw = int(round(cw * w))
        ph = int(round(ch * h))
    else:
        px, py, pw, ph = int(round(x)), int(round(y)), int(round(cw)), int(round(ch))

    px = max(0, min(w - 24, px))
    py = max(0, min(h - 24, py))
    pw = max(24, min(w - px, pw))
    ph = max(24, min(h - py, ph))

    return rgb[py : py + ph, px : px + pw].copy(), (px, py, pw, ph)
