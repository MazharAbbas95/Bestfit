"""Production Inference Engine for System 1 (Custom Shirt Color Classifier)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from ..common.image_utils import hex_to_lab
from ..common.validation import validate_runtime_rgb
from .config import (
    CANONICAL_COLOR_META,
    COLOR_MODEL_PATH,
    CONFIDENCE_REVIEW_THRESHOLD,
    MODELS_DIR,
)
from .feature_extraction import FEATURE_NAMES, extract_color_features_from_rgb

_META_LAB_CACHE: Dict[str, np.ndarray] = {
    name: hex_to_lab(meta["hex"]) for name, meta in CANONICAL_COLOR_META.items()
}

# Fine-grained BestFit 18-color palette shades grouped under each canonical ML class.
# The ML model chooses the canonical class; CIELAB distance selects the closest shade within that class.
BESTFIT_SHADES_FOR_CANONICAL: Dict[str, List[Dict[str, str]]] = {
    "Black": [{"bestfitName": "Black", "hex": "#141418"}],
    "White": [
        {"bestfitName": "White", "hex": "#F7F7FA"},
        {"bestfitName": "Cream", "hex": "#EDE4D3"},
    ],
    "Grey": [
        {"bestfitName": "Charcoal", "hex": "#3B3E47"},
        {"bestfitName": "Slate Grey", "hex": "#6E7485"},
    ],
    "Blue": [
        {"bestfitName": "Midnight Navy", "hex": "#182040"},
        {"bestfitName": "Denim Blue", "hex": "#395C8A"},
        {"bestfitName": "Sky Blue", "hex": "#88B4E3"},
    ],
    "Green": [
        {"bestfitName": "Forest Green", "hex": "#284C3B"},
        {"bestfitName": "Olive", "hex": "#5A6644"},
    ],
    "Beige": [
        {"bestfitName": "Cream", "hex": "#EDE4D3"},
        {"bestfitName": "Beige", "hex": "#D4C2A8"},
        {"bestfitName": "Camel", "hex": "#B68A5A"},
    ],
    "Brown": [
        {"bestfitName": "Brown", "hex": "#6B4631"},
        {"bestfitName": "Camel", "hex": "#B68A5A"},
    ],
    "Red": [
        {"bestfitName": "Burgundy", "hex": "#C83232"},
        {"bestfitName": "Terracotta", "hex": "#B85A3F"},
    ],
    "Maroon": [{"bestfitName": "Burgundy", "hex": "#6B2435"}],
    "Orange": [{"bestfitName": "Terracotta", "hex": "#B85A3F"}],
    "Yellow": [{"bestfitName": "Mustard", "hex": "#C89B3C"}],
    "Pink": [{"bestfitName": "Blush Pink", "hex": "#E3B4C2"}],
    "Purple": [{"bestfitName": "Lavender", "hex": "#C89BE8"}],
}


def _refine_bestfit_shade(canonical_name: str, detected_hex: str, default_meta: Dict[str, str]) -> Dict[str, str]:
    candidates = BESTFIT_SHADES_FOR_CANONICAL.get(canonical_name)
    if not candidates:
        return default_meta
    if len(candidates) == 1:
        return candidates[0]
    try:
        det_lab = hex_to_lab(detected_hex)
    except Exception:
        return default_meta
    best = candidates[0]
    best_dist = float("inf")
    for cand in candidates:
        d = float(np.linalg.norm(det_lab - hex_to_lab(cand["hex"])))
        if d < best_dist:
            best_dist = d
            best = cand
    return best


def _nearest_canonical_for_lab(lab_vec: np.ndarray) -> str:
    best_name = "Grey"
    best_dist = float("inf")
    for name, ref_lab in _META_LAB_CACHE.items():
        d = float(np.linalg.norm(lab_vec - ref_lab))
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


class CustomColorPredictor:
    """Loads bestfit_color_classifier.joblib once and serves production predictions."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else MODELS_DIR
        self.pipeline = None
        self.label_encoder = None
        self.class_mapping: Dict[str, Dict[str, str]] = {}
        self.metadata: Dict[str, Any] = {}
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.loaded = False
        self.load()

    def load(self) -> None:
        bundle_path = self.model_dir / COLOR_MODEL_PATH.name
        if not bundle_path.exists():
            self.loaded = False
            return

        bundle = joblib.load(bundle_path)
        self.pipeline = bundle["pipeline"]
        self.label_encoder = bundle["label_encoder"]
        self.class_mapping = bundle.get("class_mapping", {})
        self.feature_names = bundle.get("feature_names", list(FEATURE_NAMES))
        self.metadata = bundle.get("metadata", {})

        meta_path = self.model_dir / "metadata.json"
        if not self.metadata and meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.loaded = True

    def predict_rgb(
        self,
        rgb: np.ndarray,
        foreground_mask: Optional[np.ndarray] = None,
        confidence_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Predict garment color from an RGB image and optional precomputed foreground mask."""
        if not self.loaded or self.pipeline is None or self.label_encoder is None:
            raise RuntimeError("Trained color model artifact (bestfit_color_classifier.joblib) is not loaded.")

        validate_runtime_rgb(rgb)
        t0 = time.perf_counter()
        thresh = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(self.metadata.get("confidence_review_threshold", CONFIDENCE_REVIEW_THRESHOLD))
        )

        extracted = extract_color_features_from_rgb(
            rgb,
            allow_grabcut=(foreground_mask is None),
            external_mask=foreground_mask,
        )
        X = np.nan_to_num(extracted.vector.reshape(1, -1), nan=0.0, posinf=0.0, neginf=0.0)
        probs = np.asarray(self.pipeline.predict_proba(X)[0], dtype=float)
        classes = [str(c) for c in self.label_encoder.classes_]

        ranked = sorted(zip(classes, probs.tolist()), key=lambda x: x[1], reverse=True)
        top_name, top_prob = ranked[0]
        second_name, second_prob = ranked[1] if len(ranked) > 1 else ("", 0.0)

        base_meta = self.class_mapping.get(
            top_name,
            CANONICAL_COLOR_META.get(top_name, {"hex": "#6E7485", "bestfitName": top_name}),
        )
        dominant_hex = extracted.dominant_clusters[0]["hex"]
        meta = _refine_bestfit_shade(top_name, dominant_hex, base_meta)

        # Color proportions from K-means garment clusters
        color_proportions = [
            {
                "hex": c["hex"],
                "proportion": round(float(c["ratio"]), 4),
                "percentage": round(float(c["ratio"]) * 100.0, 1),
            }
            for c in extracted.dominant_clusters
            if c["ratio"] > 0.01
        ]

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
            sec_base = self.class_mapping.get(
                sec_name,
                CANONICAL_COLOR_META.get(sec_name, {"hex": cl["hex"], "bestfitName": sec_name}),
            )
            sec_meta = _refine_bestfit_shade(sec_name, cl["hex"], sec_base)
            secondary_colors.append(
                {
                    "name": sec_name,
                    "bestfitName": sec_meta.get("bestfitName", sec_name),
                    "hex": sec_meta.get("hex", cl["hex"]),
                    "detectedHex": cl["hex"],
                    "percentage": cl["percentage"],
                }
            )

        prob_map = {k: v for k, v in ranked}
        reasons: List[str] = []
        if top_prob < thresh:
            reasons.append(f"low_confidence:{top_prob:.2f}<{thresh:.2f}")
        if (top_prob - second_prob) < 0.12 and top_prob < 0.70:
            reasons.append(f"ambiguous_top2:{top_name}_vs_{second_name}")
        if top_name == "Black" and prob_map.get("Brown", 0.0) >= 0.14:
            reasons.append("ambiguous_dark_brown_vs_black")
        if foreground_mask is None and not extracted.segmentation.segmentation_ok:
            reasons.append("weak_foreground_segmentation")
        if len(secondary_colors) > 0 and secondary_colors[0]["percentage"] >= 28.0 and top_prob < 0.75:
            reasons.append("multicolor_garment_review")

        uncertain = len(reasons) > 0
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            # Specification fields
            "primary_color": top_name,
            "secondary_colors": secondary_colors,
            "dominant_hex": dominant_hex,
            "color_proportions": color_proportions,
            "class_probabilities": {k: round(float(v), 4) for k, v in ranked},
            "confidence": round(float(top_prob), 4),
            "uncertain": uncertain,
            "review_reason": "; ".join(reasons) if reasons else None,
            "model_version": self.metadata.get("model_version", "bestfit-color-classifier-v1"),
            "model_family": self.metadata.get("model_family", "unknown"),
            "method": "custom_ml",
            "latency_ms": latency_ms,
            # CamelCase aliases compatible with existing BestFit Express/React contracts
            "primaryColor": {
                "name": top_name,
                "bestfitName": meta.get("bestfitName", top_name),
                "hex": meta.get("hex", "#6E7485"),
                "detectedHex": dominant_hex,
                "confidence": round(float(top_prob), 4),
            },
            "secondaryColors": secondary_colors,
            "classProbabilities": {k: round(float(v), 4) for k, v in ranked},
            "model": self.metadata.get("model_version", "bestfit-color-classifier-v1"),
            "modelFamily": self.metadata.get("model_family", "unknown"),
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
