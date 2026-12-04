"""Shared Runtime Color Inference Engine for BestFit Custom ML Classifier."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

from .config import CANONICAL_COLOR_META, CONFIDENCE_REVIEW_THRESHOLD, MODELS_DIR
from .features import FEATURE_NAMES, extract_features_from_rgb


def _hex_to_lab(hex_code: str) -> np.ndarray:
    clean = hex_code.lstrip("#")
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    bgr = np.uint8([[[b, g, r]]])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return np.array([lab[0] * (100.0 / 255.0), lab[1] - 128.0, lab[2] - 128.0], dtype=np.float32)


_META_LAB_CACHE: Dict[str, np.ndarray] = {
    name: _hex_to_lab(meta["hex"]) for name, meta in CANONICAL_COLOR_META.items()
}


def _nearest_canonical_for_lab(lab_vec: np.ndarray) -> str:
    best_name = "Grey"
    best_dist = float("inf")
    for name, ref_lab in _META_LAB_CACHE.items():
        d = float(np.linalg.norm(lab_vec - ref_lab))
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def decode_image_bytes_to_rgb(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in {"RGBA", "LA"} or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
            rgb_im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb_im = im.convert("RGB")
        return np.asarray(rgb_im, dtype=np.uint8)


class CustomColorPredictor:
    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else MODELS_DIR
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.class_mapping: Dict[str, Dict[str, str]] = {}
        self.metadata: Dict[str, Any] = {}
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.loaded = False
        self.load()

    def load(self) -> None:
        model_path = self.model_dir / "model.joblib"
        scaler_path = self.model_dir / "scaler.joblib"
        le_path = self.model_dir / "label_encoder.joblib"
        if not (model_path.exists() and scaler_path.exists() and le_path.exists()):
            self.loaded = False
            return

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(le_path)

        mapping_path = self.model_dir / "class_mapping.json"
        if mapping_path.exists():
            self.class_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

        meta_path = self.model_dir / "model_metadata.json"
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        fn_path = self.model_dir / "feature_names.json"
        if fn_path.exists():
            self.feature_names = json.loads(fn_path.read_text(encoding="utf-8"))

        self.loaded = True

    def predict_rgb(
        self,
        rgb: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self.loaded or self.model is None or self.scaler is None or self.label_encoder is None:
            raise RuntimeError("Trained custom ML model artifacts are not loaded.")

        t0 = time.perf_counter()
        thresh = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(self.metadata.get("confidence_review_threshold", CONFIDENCE_REVIEW_THRESHOLD))
        )

        extracted = extract_features_from_rgb(rgb, allow_grabcut=True)
        X = np.nan_to_num(extracted.vector.reshape(1, -1), nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = self.scaler.transform(X)

        probs = np.asarray(self.model.predict_proba(X_scaled)[0], dtype=float)
        classes = [str(c) for c in self.label_encoder.classes_]

        ranked = sorted(
            zip(classes, probs.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        top_name, top_prob = ranked[0]
        second_name, second_prob = ranked[1] if len(ranked) > 1 else ("", 0.0)

        meta = self.class_mapping.get(
            top_name,
            CANONICAL_COLOR_META.get(top_name, {"hex": "#6E7485", "bestfitName": top_name}),
        )

        secondary_colors: List[Dict[str, Any]] = []
        seen_sec = {top_name}
        for cl in extracted.secondary_clusters:
            matched = next((dc for dc in extracted.dominant_clusters[1:] if dc["hex"] == cl["hex"]), None)
            if matched is None:
                continue
            c_lab = np.array([matched["l"], matched["a"], matched["b_lab"]], dtype=np.float32)
            sec_name = _nearest_canonical_for_lab(c_lab)
            if sec_name in seen_sec:
                continue
            seen_sec.add(sec_name)
            sec_meta = self.class_mapping.get(
                sec_name,
                CANONICAL_COLOR_META.get(sec_name, {"hex": cl["hex"], "bestfitName": sec_name}),
            )
            secondary_colors.append(
                {
                    "name": sec_name,
                    "bestfitName": sec_meta.get("bestfitName", sec_name),
                    "hex": sec_meta.get("hex", cl["hex"]),
                    "detectedHex": cl["hex"],
                    "percentage": cl["percentage"],
                }
            )

        reasons: List[str] = []
        if top_prob < thresh:
            reasons.append(f"low_confidence:{top_prob:.2f}<{thresh:.2f}")
        if (top_prob - second_prob) < 0.12 and top_prob < 0.70:
            reasons.append(f"ambiguous_top2:{top_name}_vs_{second_name}")
        if not extracted.segmentation.segmentation_ok:
            reasons.append("weak_foreground_segmentation")
        if len(secondary_colors) > 0 and secondary_colors[0]["percentage"] >= 28.0 and top_prob < 0.75:
            reasons.append("multicolor_garment_review")

        uncertain = len(reasons) > 0
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "primaryColor": {
                "name": top_name,
                "bestfitName": meta.get("bestfitName", top_name),
                "hex": meta.get("hex", "#6E7485"),
                "detectedHex": extracted.dominant_clusters[0]["hex"],
                "confidence": round(float(top_prob), 4),
            },
            "secondaryColors": secondary_colors,
            "classProbabilities": {k: round(float(v), 4) for k, v in ranked},
            "model": self.metadata.get("model_version", "bestfit-color-classifier-v1"),
            "modelFamily": self.metadata.get("model_family", "unknown"),
            "method": "custom_ml",
            "uncertain": uncertain,
            "reviewReason": "; ".join(reasons) if reasons else None,
            "segmentationQuality": {
                "ok": extracted.segmentation.segmentation_ok,
                "bgMethod": extracted.segmentation.bg_method,
                "fgRatio": extracted.segmentation.fg_ratio,
                "borderBleedRisk": extracted.segmentation.border_bleed_risk,
                "warnings": extracted.segmentation.warnings,
            },
            "latencyMs": latency_ms,
        }
