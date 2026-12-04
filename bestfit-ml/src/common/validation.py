"""Image validation helpers for datasets and API inference inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps

from .image_utils import perceptual_hashes, sha256_file

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


def validate_image_file(
    img_path: Path,
    min_dim: int = 32,
    max_aspect_ratio: float = 4.5,
    min_std: float = 1.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify image integrity, dimensions, channels, and compute cryptographic + perceptual hashes."""
    if not img_path.exists() or not img_path.is_file():
        return False, "missing_image_file", {}
    size_bytes = img_path.stat().st_size
    if size_bytes == 0:
        return False, "zero_byte_file", {}

    try:
        with Image.open(img_path) as im:
            im.verify()
    except Exception:
        return False, "corrupt_image_verify_failed", {}

    try:
        with Image.open(img_path) as im:
            fmt = str(im.format or "").upper()
            if fmt and fmt not in ALLOWED_IMAGE_FORMATS:
                return False, f"unsupported_format:{fmt}", {}
            im = ImageOps.exif_transpose(im)
            im.load()
            orig_mode = str(im.mode)
            w, h = im.size

            if w < min_dim or h < min_dim:
                return False, f"invalid_dimensions_too_small:{w}x{h}", {}
            aspect = max(w / max(h, 1), h / max(w, 1))
            if aspect > max_aspect_ratio:
                return False, f"invalid_aspect_ratio:{aspect:.2f}", {}

            if orig_mode == "1":
                return False, f"unexpected_channel_mode:{orig_mode}", {}

            alpha_composited = False
            if orig_mode in {"RGBA", "LA"} or ("transparency" in im.info):
                rgba = im.convert("RGBA")
                alpha_arr = np.asarray(rgba.getchannel("A"))
                if int(alpha_arr.max()) < 16:
                    return False, "fully_transparent_alpha_image", {}
                bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                alpha_composited = True
            elif orig_mode in {"RGB", "L", "P", "CMYK", "YCbCr"}:
                rgb = im.convert("RGB")
            else:
                return False, f"unsupported_channel_mode:{orig_mode}", {}

            arr = np.asarray(rgb, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[2] != 3:
                return False, "invalid_channel_count", {}
            if float(arr.std()) < min_std:
                return False, "degenerate_flat_image", {}

            phash_val, dhash_val = perceptual_hashes(rgb)
            sha_val = sha256_file(img_path)

            return True, "ok", {
                "format": fmt,
                "width": w,
                "height": h,
                "orig_mode": orig_mode,
                "alpha_composited": alpha_composited,
                "file_size_bytes": size_bytes,
                "sha256": sha_val,
                "phash": phash_val,
                "dhash": dhash_val,
            }
    except Exception:
        return False, "unreadable_image_decode_failed", {}


def validate_runtime_rgb(rgb: np.ndarray, min_dim: int = 16, max_dim: int = 6000) -> None:
    """Validate decoded runtime RGB array before ML/OpenCV processing."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Decoded image must be a 3-channel RGB array.")
    h, w = rgb.shape[:2]
    if h < min_dim or w < min_dim:
        raise ValueError(f"Image dimensions ({w}x{h}) must be at least {min_dim}x{min_dim} pixels.")
    if h > max_dim or w > max_dim:
        raise ValueError(f"Image dimensions ({w}x{h}) exceed {max_dim}px maximum.")
