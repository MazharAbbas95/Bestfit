"""Transient OpenCV + YuNet Facial Skin-Undertone & Contrast Analysis (Zero Cloud Persistence)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..opencv_engine.camera_image import decode_camera_or_upload
from .face_detection import (
    _detect_faces_haar_fallback,
    _detect_faces_yunet,
    detect_and_normalize_face,
)

UNDERTONE_PALETTES: Dict[str, Dict[str, List[str]]] = {
    "warm": {
        "recommended": ["Cream", "Olive", "Camel", "Terracotta", "Warm Brown", "Mustard"],
        "avoid": ["Cool Pastel Pink", "Icy Grey", "Stark Optic White"],
    },
    "cool": {
        "recommended": ["Midnight Navy", "Crisp White", "Charcoal", "Lavender", "Sky Blue", "Forest Green"],
        "avoid": ["Warm Camel", "Mustard Yellow", "Rust Orange"],
    },
    "neutral": {
        "recommended": ["Midnight Navy", "Cream", "Slate Grey", "Burgundy", "Beige", "Denim Blue"],
        "avoid": ["Overly Neon Shades"],
    },
}


def analyze_face_skin_tone(
    raw_bytes: Optional[bytes] = None,
    image_data_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Locate face with YuNet, sample cheek/forehead skin in CIELAB, and return undertone + contrast."""
    rgb, _ = decode_camera_or_upload(raw_bytes=raw_bytes, image_data_url=image_data_url)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    det_meta = detect_and_normalize_face(rgb, assume_cropped_dataset_face=False)
    faces = _detect_faces_yunet(bgr)
    if not faces:
        faces = _detect_faces_haar_fallback(gray)

    uncertainty: List[str] = list(det_meta.warnings)
    if not faces:
        return {
            "faceDetected": False,
            "undertone": "neutral",
            "contrastLevel": "medium",
            "confidence": 0.32,
            "recommendedColors": UNDERTONE_PALETTES["neutral"]["recommended"],
            "avoidColors": UNDERTONE_PALETTES["neutral"]["avoid"],
            "notes": (
                "No clear face detected by YuNet. Defaulted conservatively to Neutral/Medium — "
                "capture in even front daylight or set your preference manually."
            ),
            "uncertaintyReasons": list(
                dict.fromkeys(uncertainty + ["No clear frontal face detected for facial skin sampling."])
            ),
            "skinMetrics": {
                "skinPixelRatio": 0.0,
                "itaAngleDeg": 0.0,
                "colorCastMagnitude": 0.0,
                "meanLab": [0.0, 0.0, 0.0],
                "faceDetectionQuality": det_meta.face_detection_quality,
            },
            "model": "opencv-yunet-skin-v1",
            "transient": True,
        }

    # Largest / most central face
    faces.sort(
        key=lambda f: (f[2] * f[3])
        * max(0.3, 1.2 - math.hypot((f[0] + f[2] / 2 - w / 2) / max(1, w), (f[1] + f[3] / 2 - h / 2) / max(1, h))),
        reverse=True,
    )
    fx, fy, fw, fh, _score, landmarks = faces[0]
    x1, y1 = max(0, fx), max(0, fy)
    x2, y2 = min(w, fx + fw), min(h, fy + fh)
    face_rgb = rgb[y1:y2, x1:x2]
    face_bgr = bgr[y1:y2, x1:x2]

    fh_box, fw_box = face_rgb.shape[:2]
    # Define central facial ROI excluding outer edge, hair top, and eyes/mouth bands when landmarks exist
    roi_mask = np.zeros((fh_box, fw_box), dtype=np.uint8)
    roi_mask[int(fh_box * 0.14) : int(fh_box * 0.88), int(fw_box * 0.16) : int(fw_box * 0.84)] = 255

    if landmarks is not None and landmarks.shape == (5, 2):
        eye_r = max(4, int(round(fw_box * 0.11)))
        for lx, ly in landmarks[:2]:  # left/right eyes
            cv2.circle(roi_mask, (int(round(lx - x1)), int(round(ly - y1))), eye_r, 0, -1)
        # Mask mouth strip between landmarks[3] & landmarks[4]
        mx1, my1 = landmarks[3]
        mx2, my2 = landmarks[4]
        pad_x = int(fw_box * 0.07)
        pad_y = int(fh_box * 0.07)
        cv2.rectangle(
            roi_mask,
            (int(min(mx1, mx2) - x1) - pad_x, int(min(my1, my2) - y1) - pad_y),
            (int(max(mx1, mx2) - x1) + pad_x, int(max(my1, my2) - y1) + pad_y),
            0,
            -1,
        )

    # YCrCb + HSV skin segmentation within facial ROI
    ycrcb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2HSV)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    skin_cond = (
        (roi_mask > 0)
        & (cr >= 132)
        & (cr <= 178)
        & (cb >= 76)
        & (cb <= 132)
        & ((hue <= 28) | (hue >= 165))
        & (sat >= 15)
        & (sat <= 190)
        & (val >= 45)
        & (val <= 248)
    )
    skin_pixels_rgb = face_rgb[skin_cond]
    used_roi_fallback = False
    if len(skin_pixels_rgb) < 40:
        used_roi_fallback = True
        skin_pixels_rgb = face_rgb[roi_mask > 0]
        if len(skin_pixels_rgb) == 0:
            skin_pixels_rgb = face_rgb.reshape(-1, 3)
        uncertainty.append("Skin segmentation fell back to inner facial region due to lighting/color cast.")

    skin_ratio = float(len(skin_pixels_rgb) / max(1, fh_box * fw_box))
    if skin_ratio < 0.14:
        uncertainty.append("Low clear skin pixel coverage inside face box.")

    # Convert skin pixels to OpenCV Lab -> standard CIE L* [0..100], a* [-128..127], b* [-128..127]
    skin_patch_rgb = skin_pixels_rgb.reshape(-1, 1, 3).astype(np.uint8)
    skin_lab_cv = cv2.cvtColor(skin_patch_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    l_star = skin_lab_cv[:, 0] * (100.0 / 255.0)
    a_star = skin_lab_cv[:, 1] - 128.0
    b_star = skin_lab_cv[:, 2] - 128.0

    # Trim extreme specular highlights & shadow outliers (middle 80% by L*)
    if len(l_star) >= 25:
        lo, hi = np.percentile(l_star, [10, 90])
        trim = (l_star >= lo) & (l_star <= hi)
        if int(np.count_nonzero(trim)) >= 12:
            l_star, a_star, b_star = l_star[trim], a_star[trim], b_star[trim]

    mean_l = float(np.median(l_star))
    mean_a = float(np.median(a_star))
    mean_b = float(np.median(b_star))

    # Estimate ambient white-balance color cast from background margin (neutral border pixels)
    border_mask = np.ones((h, w), dtype=bool)
    bx1 = max(0, x1 - int(fw * 0.15))
    bx2 = min(w, x2 + int(fw * 0.15))
    by1 = max(0, y1 - int(fh * 0.15))
    by2 = min(h, y2 + int(fh * 0.15))
    border_mask[by1:by2, bx1:bx2] = False
    bg_pixels = rgb[border_mask]
    color_cast_mag = 0.0
    if len(bg_pixels) >= 50:
        bg_med = np.median(bg_pixels, axis=0)
        bg_luma = float(bg_med.mean())
        if bg_luma > 35.0:
            # Deviation of outer bright/neutral surround from grey axis
            bg_rg = abs(float(bg_med[0]) - float(bg_med[1])) / 255.0
            bg_yb = abs(0.5 * (float(bg_med[0]) + float(bg_med[1])) - float(bg_med[2])) / 255.0
            color_cast_mag = round(float(math.hypot(bg_rg, bg_yb) * 2.5), 3)
            if color_cast_mag > 0.28:
                uncertainty.append(
                    f"Ambient lighting color cast detected (cast={color_cast_mag:.2f}); daylight gives cleaner undertone reading."
                )

    # Individual Typology Angle (Chardon et al.): ITA° = atan2(L* - 50, b*) * 180 / pi
    ita_deg = float(math.degrees(math.atan2(mean_l - 50.0, max(1.0, mean_b))))

    # Undertone index in CIELAB: warm skin has significantly higher golden-yellow b* relative to red-pink a*
    warmth_score = mean_b - 1.15 * mean_a
    if warmth_score >= 4.2:
        undertone = "warm"
    elif warmth_score <= -1.2 or (mean_a > mean_b + 0.5):
        undertone = "cool"
    else:
        undertone = "neutral"

    # Visual contrast: spread between facial dark features (hairline/brows/lashes inside expanded face box) & clear skin L*
    exp_y1 = max(0, y1 - int(fh * 0.18))
    exp_y2 = min(h, y2)
    exp_x1 = max(0, x1 - int(fw * 0.06))
    exp_x2 = min(w, x2 + int(fw * 0.06))
    feat_lab = cv2.cvtColor(rgb[exp_y1:exp_y2, exp_x1:exp_x2], cv2.COLOR_RGB2LAB)
    feat_l = (feat_lab[:, :, 0].astype(np.float32) * (100.0 / 255.0)).ravel()
    low_feat_l = float(np.percentile(feat_l, 8))
    contrast_delta = abs(mean_l - low_feat_l)
    if contrast_delta >= 42.0:
        contrast_level = "high"
    elif contrast_delta >= 26.0:
        contrast_level = "medium"
    else:
        contrast_level = "low"

    # Calibrated conservative confidence penalized by lighting/cast/segmentation issues
    margin_strength = min(1.0, abs(warmth_score - 1.5) / 8.0)
    conf = 0.68 + 0.16 * margin_strength
    if det_meta.image_quality_status != "good":
        conf -= 0.12
    if color_cast_mag > 0.28:
        conf -= 0.12
    if used_roi_fallback:
        conf -= 0.14
    conf = round(float(np.clip(conf, 0.38, 0.88)), 2)

    palette = UNDERTONE_PALETTES[undertone]
    notes = (
        f"OpenCV + YuNet isolated facial skin (ITA {ita_deg:.1f}°, L* {mean_l:.1f}, a* {mean_a:.1f}, b* {mean_b:.1f}; "
        f"skin-to-feature L* contrast {contrast_delta:.1f}) indicating {undertone} undertone with {contrast_level} visual contrast."
    )

    return {
        "faceDetected": True,
        "undertone": undertone,
        "contrastLevel": contrast_level,
        "confidence": conf,
        "recommendedColors": palette["recommended"],
        "avoidColors": palette["avoid"],
        "notes": notes,
        "uncertaintyReasons": list(dict.fromkeys(uncertainty)),
        "skinMetrics": {
            "skinPixelRatio": round(skin_ratio, 3),
            "itaAngleDeg": round(ita_deg, 1),
            "colorCastMagnitude": round(color_cast_mag, 3),
            "contrastDeltaL": round(contrast_delta, 1),
            "meanLab": [round(mean_l, 1), round(mean_a, 1), round(mean_b, 1)],
            "faceDetectionQuality": det_meta.face_detection_quality,
        },
        "model": "opencv-yunet-skin-v1",
        "transient": True,
    }
