"""Production Inference Engine for System 2 (Custom Facial Expression Classifier)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from ..common.validation import validate_runtime_rgb
from .config import (
    CONFIDENCE_REVIEW_THRESHOLD,
    EXPRESSION_MODEL_PATH,
    EXPRESSION_TO_MOOD_SUGGESTION,
    MODELS_DIR,
)
from .face_detection import detect_and_normalize_face
from .feature_extraction import extract_expression_features_from_face


class CustomExpressionPredictor:
    """Loads bestfit_expression_classifier.joblib once and performs transient expression inference."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else MODELS_DIR
        self.pipeline = None
        self.label_encoder = None
        self.metadata: Dict[str, Any] = {}
        self.loaded = False
        self.load()

    def load(self) -> None:
        bundle_path = self.model_dir / EXPRESSION_MODEL_PATH.name
        if not bundle_path.exists():
            self.loaded = False
            return

        bundle = joblib.load(bundle_path)
        self.pipeline = bundle["pipeline"]
        self.label_encoder = bundle["label_encoder"]
        self.metadata = bundle.get("metadata", {})
        meta_path = self.model_dir / "metadata.json"
        if not self.metadata and meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.loaded = True

    def predict_rgb(
        self,
        rgb: np.ndarray,
        assume_cropped_face: bool = False,
    ) -> Dict[str, Any]:
        """Detect face, check quality/lighting/occlusion, and predict visible facial expression."""
        if not self.loaded or self.pipeline is None or self.label_encoder is None:
            raise RuntimeError(
                "Trained expression model artifact (bestfit_expression_classifier.joblib) is not loaded."
            )

        validate_runtime_rgb(rgb)
        t0 = time.perf_counter()

        det = detect_and_normalize_face(rgb, assume_cropped_dataset_face=assume_cropped_face)
        if not det.face_detected or det.normalized_face_gray is None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "detected_expression": None,
                "suggested_mood": None,
                "class_probabilities": {},
                "confidence": 0.0,
                "face_detected": False,
                "num_faces": 0,
                "face_box": None,
                "face_detection_quality": det.face_detection_quality,
                "image_quality_status": det.image_quality_status,
                "warnings": det.warnings,
                "uncertain": True,
                "model_version": self.metadata.get("model_version", "bestfit-expression-classifier-v1"),
                "model_family": self.metadata.get("model_family", "unknown"),
                "method": "custom_ml",
                "disclaimer": (
                    "Facial expression is a visual appearance signal only, not a measurement of internal emotion. "
                    "You can select your mood manually."
                ),
                "latency_ms": latency_ms,
            }

        vec = extract_expression_features_from_face(det.normalized_face_gray).reshape(1, -1)
        probs = np.asarray(self.pipeline.predict_proba(vec)[0], dtype=float)
        classes = [str(c) for c in self.label_encoder.classes_]
        ranked = sorted(zip(classes, probs.tolist()), key=lambda x: x[1], reverse=True)

        top_expr, top_prob = ranked[0]
        thresh = float(self.metadata.get("confidence_review_threshold", CONFIDENCE_REVIEW_THRESHOLD))
        warnings = list(det.warnings)
        if top_prob < thresh:
            warnings.append(f"Low expression confidence ({top_prob:.2f}); manual mood confirmation recommended.")

        uncertain = (top_prob < thresh) or (det.face_detection_quality != "good") or (det.image_quality_status != "good")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "detected_expression": top_expr,
            "suggested_mood": EXPRESSION_TO_MOOD_SUGGESTION.get(top_expr, "Minimal"),
            "class_probabilities": {k: round(float(v), 4) for k, v in ranked},
            "confidence": round(float(top_prob), 4),
            "face_detected": True,
            "num_faces": det.num_faces,
            "face_box": (
                {
                    "x": det.face_box[0],
                    "y": det.face_box[1],
                    "width": det.face_box[2],
                    "height": det.face_box[3],
                }
                if det.face_box
                else None
            ),
            "face_detection_quality": det.face_detection_quality,
            "image_quality_status": det.image_quality_status,
            "warnings": warnings,
            "uncertain": uncertain,
            "model_version": self.metadata.get("model_version", "bestfit-expression-classifier-v1"),
            "model_family": self.metadata.get("model_family", "unknown"),
            "method": "custom_ml",
            "disclaimer": (
                "Facial expression reflects visible facial cues only, not internal emotional state. "
                "Always choose the mood that best fits how you want to style today."
            ),
            "latency_ms": latency_ms,
        }
