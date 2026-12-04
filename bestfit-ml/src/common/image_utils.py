"""Shared image decoding, EXIF orientation, hashing, and color-space utilities."""

from __future__ import annotations

import base64
import hashlib
import io
import re
from pathlib import Path
from typing import Optional, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)$")


def decode_data_url_bytes(data_url: str, max_bytes: int = 10 * 1024 * 1024) -> Tuple[str, bytes]:
    """Decode and validate a base64 image data URL."""
    match = DATA_URL_RE.match(data_url.strip())
    if not match:
        raise ValueError("Invalid base64 image data URL format.")
    mime_type = match.group(1).lower()
    raw = base64.b64decode(match.group(2), validate=True)
    if not raw:
        raise ValueError("Empty image payload.")
    if len(raw) > max_bytes:
        raise ValueError(f"Image payload exceeds {max_bytes // (1024 * 1024)} MB limit.")
    return mime_type, raw


def decode_image_bytes_to_rgb(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an EXIF-oriented uint8 RGB numpy array."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in {"RGBA", "LA"} or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
            rgb_im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb_im = im.convert("RGB")
        return np.asarray(rgb_im, dtype=np.uint8)


def load_image_rgb(path: Path) -> np.ndarray:
    """Load an image file from disk into an EXIF-oriented uint8 RGB numpy array."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in {"RGBA", "LA"} or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
            rgb_im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb_im = im.convert("RGB")
        return np.asarray(rgb_im, dtype=np.uint8)


def encode_rgb_to_data_url(rgb: np.ndarray, mime_type: str = "image/png", quality: int = 88) -> str:
    """Encode a uint8 RGB array to a base64 data URL."""
    im = Image.fromarray(rgb.astype(np.uint8))
    buf = io.BytesIO()
    fmt = "JPEG" if mime_type in {"image/jpeg", "image/jpg"} else "PNG"
    if fmt == "JPEG":
        im.save(buf, format="JPEG", quality=quality)
        out_mime = "image/jpeg"
    else:
        im.save(buf, format="PNG")
        out_mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{out_mime};base64,{b64}"


def resize_preserving_aspect(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize an RGB image so its longest side equals max_dim while preserving aspect ratio."""
    h, w = rgb.shape[:2]
    if max(h, w) == max_dim:
        return rgb
    scale = max_dim / float(max(h, w))
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(rgb, (new_w, new_h), interpolation=interp)


def rgb_to_hex(r: float, g: float, b: float) -> str:
    """Convert normalized [0..1] or [0..255] RGB values to #RRGGBB."""
    scale = 255.0 if max(r, g, b) <= 1.0 else 1.0
    ri = int(np.clip(round(r * scale), 0, 255))
    gi = int(np.clip(round(g * scale), 0, 255))
    bi = int(np.clip(round(b * scale), 0, 255))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def hex_to_lab(hex_code: str) -> np.ndarray:
    """Convert #RRGGBB hex string to true CIELAB [L (0..100), a (-128..127), b (-128..127)]."""
    clean = hex_code.lstrip("#").strip()
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    bgr = np.uint8([[[b, g, r]]])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return np.array([lab[0] * (100.0 / 255.0), lab[1] - 128.0, lab[2] - 128.0], dtype=np.float32)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hashes(im: Image.Image) -> Tuple[str, str]:
    """Compute perceptual hash (phash) and difference hash (dhash) hex strings."""
    return str(imagehash.phash(im)), str(imagehash.dhash(im))
