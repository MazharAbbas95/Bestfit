"""OpenCV Face Detection (YuNet FaceDetectorYN + Landmarks), Quality Assessment & Normalization for System 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import FACE_NORM_SIZE, MODELS_DIR

YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


@dataclass
class FaceDetectionResult:
    face_detected: bool
    num_faces: int
    face_box: Optional[Tuple[int, int, int, int]]
    normalized_face_gray: Optional[np.ndarray]
    face_detection_quality: str  # 'good' | 'fair' | 'ambiguous_multiple' | 'no_face'
    image_quality_status: str  # 'good' | 'poor_lighting' | 'blurry' | 'low_resolution' | 'occluded_or_extreme_pose'
    lighting_score: float
    sharpness_score: float
    occlusion_risk: bool
    warnings: List[str] = field(default_factory=list)


def normalize_face_crop(gray: np.ndarray, size: int = FACE_NORM_SIZE) -> np.ndarray:
    """Resize face crop to fixed resolution and apply gentle CLAHE lighting normalization."""
    interp = cv2.INTER_AREA if min(gray.shape[:2]) > size else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (size, size), interpolation=interp)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))
    return clahe.apply(resized)


def _detect_faces_yunet(bgr: np.ndarray) -> List[Tuple[int, int, int, int, float, Optional[np.ndarray]]]:
    """Run OpenCV FaceDetectorYN (YuNet) and return (x, y, w, h, score, landmarks_5x2)."""
    if not YUNET_MODEL_PATH.exists():
        return []

    h, w = bgr.shape[:2]
    # Upscale very small images slightly so YuNet can detect faces cleanly
    scale = 1.0
    work_bgr = bgr
    if max(h, w) > 640:
        scale = 640.0 / float(max(h, w))
        work_bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    elif min(h, w) < 120:
        scale = 160.0 / float(max(1, min(h, w)))
        work_bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)

    wh, ww = work_bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL_PATH),
        "",
        (ww, wh),
        score_threshold=0.58,
        nms_threshold=0.3,
        top_k=5000,
    )
    _, raw_faces = detector.detect(work_bgr)
    if raw_faces is None or len(raw_faces) == 0:
        return []

    out: List[Tuple[int, int, int, int, float, Optional[np.ndarray]]] = []
    for row in raw_faces:
        fx, fy, fw, fh = float(row[0]) / scale, float(row[1]) / scale, float(row[2]) / scale, float(row[3]) / scale
        score = float(row[14])
        lm = row[4:14].reshape(5, 2) / scale
        x1 = max(0, int(round(fx)))
        y1 = max(0, int(round(fy)))
        bw = max(8, min(w - x1, int(round(fw))))
        bh = max(8, min(h - y1, int(round(fh))))
        out.append((x1, y1, bw, bh, score, lm))
    return out


def _detect_faces_haar_fallback(gray: np.ndarray) -> List[Tuple[int, int, int, int, float, Optional[np.ndarray]]]:
    """Fallback for OpenCV 4 environments if CascadeClassifier exists."""
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return []
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml.exists():
        return []
    clf = cv2.CascadeClassifier(str(xml))
    eq = cv2.equalizeHist(gray)
    min_f = max(24, int(min(gray.shape[:2]) * 0.14))
    faces = clf.detectMultiScale(eq, scaleFactor=1.1, minNeighbors=5, minSize=(min_f, min_f))
    return [(int(x), int(y), int(w), int(h), 0.75, None) for (x, y, w, h) in faces]


def detect_and_normalize_face(
    rgb_or_gray: np.ndarray,
    assume_cropped_dataset_face: bool = False,
) -> FaceDetectionResult:
    """Detect face with OpenCV YuNet, assess lighting/pose/occlusion, and normalize face ROI."""
    if rgb_or_gray.ndim == 3:
        rgb = rgb_or_gray
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        gray = rgb_or_gray.copy()
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    h, w = gray.shape[:2]
    warnings: List[str] = []

    mean_lum = float(gray.mean())
    lum_std = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    poor_lighting = mean_lum < 42.0 or mean_lum > 225.0 or lum_std < 16.0
    blurry = sharpness < 28.0 and min(h, w) >= 64
    low_res = min(h, w) < 40

    if mean_lum < 42.0:
        warnings.append("Poor lighting: image is too dark/underexposed.")
    elif mean_lum > 225.0:
        warnings.append("Poor lighting: image is overexposed.")
    if lum_std < 16.0:
        warnings.append("Very low facial contrast.")
    if blurry:
        warnings.append("Blurry image detected.")
    if low_res:
        warnings.append("Low resolution image.")

    if assume_cropped_dataset_face:
        norm_face = normalize_face_crop(gray, FACE_NORM_SIZE)
        status = "poor_lighting" if poor_lighting else "good"
        return FaceDetectionResult(
            face_detected=True,
            num_faces=1,
            face_box=(0, 0, w, h),
            normalized_face_gray=norm_face,
            face_detection_quality="good",
            image_quality_status=status,
            lighting_score=round(float(np.clip(lum_std / 55.0, 0.0, 1.0)), 3),
            sharpness_score=round(sharpness, 2),
            occlusion_risk=False,
            warnings=warnings,
        )

    face_list = _detect_faces_yunet(bgr)
    if not face_list:
        face_list = _detect_faces_haar_fallback(gray)

    if face_list:
        max_area = max(f[2] * f[3] for f in face_list)
        face_list = [f for f in face_list if (f[2] * f[3]) >= 0.28 * max_area]

    num_faces = len(face_list)
    if num_faces == 0:
        warnings.append("No face detected. Center your face in even lighting without occlusion.")
        return FaceDetectionResult(
            face_detected=False,
            num_faces=0,
            face_box=None,
            normalized_face_gray=None,
            face_detection_quality="no_face",
            image_quality_status="poor_lighting" if poor_lighting else ("blurry" if blurry else "occluded_or_extreme_pose"),
            lighting_score=round(float(np.clip(lum_std / 55.0, 0.0, 1.0)), 3),
            sharpness_score=round(sharpness, 2),
            occlusion_risk=True,
            warnings=warnings,
        )

    # Pick largest/most central face
    face_list.sort(
        key=lambda f: (f[2] * f[3]) * max(0.3, 1.2 - np.hypot((f[0] + f[2] / 2 - w / 2) / w, (f[1] + f[3] / 2 - h / 2) / h)),
        reverse=True,
    )
    ox, oy, ow, oh, det_score, landmarks = face_list[0]
    face_crop = gray[max(0, oy) : min(h, oy + oh), max(0, ox) : min(w, ox + ow)]

    # Pose / occlusion checks using detection score + facial landmarks
    occlusion_risk = False
    if det_score < 0.72:
        occlusion_risk = True
        warnings.append("Partial occlusion or extreme head pose reduced face confidence.")
    if landmarks is not None:
        left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
        eye_dx = max(1.0, abs(float(right_eye[0] - left_eye[0])))
        eye_dy = abs(float(right_eye[1] - left_eye[1]))
        roll_ratio = eye_dy / eye_dx
        eye_mid_x = 0.5 * (left_eye[0] + right_eye[0])
        yaw_offset = abs(float(nose[0]) - float(eye_mid_x)) / eye_dx
        if roll_ratio > 0.35 or yaw_offset > 0.48:
            occlusion_risk = True
            warnings.append("Head pose appears tilted or turned; face-on framing gives more reliable results.")

    f_mean = float(face_crop.mean())
    f_std = float(face_crop.std())
    if f_mean < 42.0 or f_mean > 225.0 or f_std < 15.0:
        poor_lighting = True
        if "Poor lighting" not in " ".join(warnings):
            warnings.append("Face region has poor or uneven lighting.")

    if num_faces > 1:
        warnings.append(f"Detected {num_faces} faces; analyzed primary central face.")
        det_quality = "ambiguous_multiple"
    elif occlusion_risk or poor_lighting:
        det_quality = "fair"
    else:
        det_quality = "good"

    if poor_lighting:
        img_status = "poor_lighting"
    elif blurry:
        img_status = "blurry"
    elif occlusion_risk:
        img_status = "occluded_or_extreme_pose"
    elif low_res:
        img_status = "low_resolution"
    else:
        img_status = "good"

    norm_face = normalize_face_crop(face_crop, FACE_NORM_SIZE)
    return FaceDetectionResult(
        face_detected=True,
        num_faces=num_faces,
        face_box=(ox, oy, ow, oh),
        normalized_face_gray=norm_face,
        face_detection_quality=det_quality,
        image_quality_status=img_status,
        lighting_score=round(float(np.clip(f_std / 55.0, 0.0, 1.0)), 3),
        sharpness_score=round(float(cv2.Laplacian(face_crop, cv2.CV_64F).var()), 2),
        occlusion_risk=occlusion_risk,
        warnings=warnings,
    )
