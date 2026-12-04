"""Unit & Integration Tests for System 3 (OpenCV Garment Image Intelligence Engine)."""

from __future__ import annotations

import io
import numpy as np
from PIL import Image

from src.opencv_engine.pipeline import process_garment_image


def _encode_jpeg_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_shirt_scene(
    bg_mode: str,
    fg_rgb: tuple[int, int, int] = (40, 82, 150),
    h: int = 320,
    w: int = 280,
) -> np.ndarray:
    rng = np.random.default_rng(21)
    yy, xx = np.ogrid[:h, :w]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    if bg_mode == "white":
        canvas[:, :] = (242, 242, 244)
    elif bg_mode == "dark":
        canvas[:, :] = (24, 26, 32)
    elif bg_mode == "wood_floor":
        grain = (18 * np.sin(np.linspace(0, 14 * np.pi, h)))[:, None, None]
        canvas[:, :] = np.clip(np.array([150, 110, 74])[None, None, :] + grain, 0, 255).astype(np.uint8)
    elif bg_mode == "cluttered_bed":
        stripes = (26 * np.cos(np.linspace(0, 12 * np.pi, w)))[None, :, None]
        canvas[:, :] = np.clip(np.array([175, 165, 185])[None, None, :] + stripes, 0, 255).astype(np.uint8)
    elif bg_mode == "hanger":
        canvas[:, :] = (218, 214, 206)
        # Hanger hook above shirt
        hook = (np.abs(xx - w // 2) < 4) & (yy > 18) & (yy < 65)
        canvas[hook] = (120, 120, 125)
    else:
        canvas[:, :] = (210, 210, 210)

    body = (np.abs(xx - w // 2) < 62) & (yy > 64) & (yy < 252)
    sleeves = (np.abs(xx - w // 2) < 95) & (yy > 68) & (yy < 138)
    garment = body | sleeves
    noise = rng.integers(-5, 6, (h, w, 3))
    fg_arr = np.clip(np.array(fg_rgb)[None, None, :] + noise, 0, 255).astype(np.uint8)
    canvas[garment] = fg_arr[garment]
    return canvas


def test_opencv_pipeline_handles_diverse_backgrounds():
    for bg_mode, fg_rgb in [
        ("white", (38, 78, 152)),
        ("dark", (215, 212, 204)),
        ("wood_floor", (180, 42, 48)),
        ("cluttered_bed", (42, 108, 65)),
        ("hanger", (50, 52, 60)),
    ]:
        scene = _make_shirt_scene(bg_mode, fg_rgb=fg_rgb)
        raw = _encode_jpeg_bytes(scene)
        res = process_garment_image(raw_bytes=raw, source_type="camera")

        assert res["segmentation"]["status"] in {"success", "low_confidence"}
        assert 0.08 <= res["segmentation"]["foreground_ratio"] <= 0.85
        assert res["geometry"]["garment_dimensions_px"]["width"] > 40
        assert res["color_regions"]["dominant_hex"].startswith("#")
        assert res["garment_crop_data_url"].startswith("data:image/jpeg;base64,")
        assert res["garment_cutout_png_data_url"].startswith("data:image/png;base64,")


def test_opencv_manual_crop_and_low_contrast_fallback():
    # White shirt on almost-identical white wall -> should flag manual crop recommended or low confidence
    flat_scene = _make_shirt_scene("white", fg_rgb=(241, 241, 243))
    raw = _encode_jpeg_bytes(flat_scene)
    res = process_garment_image(raw_bytes=raw, source_type="upload")
    assert res["segmentation"]["confidence"] <= 0.85

    # Manual crop override around shirt
    cropped_res = process_garment_image(
        raw_bytes=raw,
        crop_box={"x": 0.15, "y": 0.18, "width": 0.7, "height": 0.65},
        source_type="camera",
    )
    assert cropped_res["manual_crop_applied"] is True
    assert cropped_res["manual_crop_box_px"] is not None
    assert cropped_res["color_regions"]["dominant_hex"].startswith("#")


def test_opencv_multiple_garments_detected():
    h, w = 280, 340
    canvas = np.full((h, w, 3), 235, dtype=np.uint8)
    canvas[40:210, 30:145] = (35, 70, 150)   # left garment
    canvas[40:210, 195:310] = (190, 40, 45)  # right garment
    raw = _encode_jpeg_bytes(canvas)
    res = process_garment_image(raw_bytes=raw, source_type="upload")
    assert res["segmentation"]["multiple_objects_detected"] is True
