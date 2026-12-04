"""Unit & Integration Tests for System 2 (Custom Facial Expression Classifier)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.expression_model.config import EXPRESSION_MODEL_PATH, MODELS_DIR
from src.expression_model.face_detection import detect_and_normalize_face
from src.expression_model.feature_extraction import extract_expression_features_from_face
from src.expression_model.predict import CustomExpressionPredictor
from src.expression_model.train import train_expression_model


def _make_synthetic_face(expression_variant: int, size: int = 48, dark: bool = False) -> np.ndarray:
    img = np.full((size, size), 155 if not dark else 22, dtype=np.uint8)
    # Eyes
    cv2.circle(img, (15, 17), 3, 40 if not dark else 10, -1)
    cv2.circle(img, (33, 17), 3, 40 if not dark else 10, -1)
    # Brows & mouth varied by class
    if expression_variant == 0:  # Happy
        cv2.ellipse(img, (24, 32), (9, 5), 0, 0, 180, 45, 2)
    elif expression_variant == 1:  # Sad
        cv2.ellipse(img, (24, 38), (8, 4), 0, 180, 360, 45, 2)
    elif expression_variant == 2:  # Surprise
        cv2.circle(img, (24, 35), 5, 35, 2)
    else:  # Neutral
        cv2.line(img, (16, 35), (32, 35), 50, 2)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def test_face_detection_flags_no_face_and_poor_lighting():
    blank = np.full((200, 200, 3), 18, dtype=np.uint8)
    det = detect_and_normalize_face(blank, assume_cropped_dataset_face=False)
    assert not det.face_detected
    assert det.face_detection_quality == "no_face"
    assert det.image_quality_status == "poor_lighting"
    assert len(det.warnings) >= 1


def test_expression_train_save_reload_and_edge_cases(tmp_path: Path):
    classes = ["Happy", "Sad", "Surprise", "Neutral"]
    vecs = []
    rows = []
    idx = 0
    rng = np.random.default_rng(11)
    for cls_idx, cls_name in enumerate(classes):
        for _ in range(24):
            idx += 1
            face_rgb = _make_synthetic_face(cls_idx)
            noise = rng.integers(-4, 5, face_rgb.shape)
            face_rgb = np.clip(face_rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            det = detect_and_normalize_face(face_rgb, assume_cropped_dataset_face=True)
            assert det.normalized_face_gray is not None
            vec = extract_expression_features_from_face(det.normalized_face_gray)
            vecs.append(vec)
            rows.append(
                {
                    "id": f"e_{idx:03d}",
                    "expression": cls_name,
                    "raw_label": cls_name.lower(),
                    "dup_group_id": f"grp_{idx:03d}",
                    "image_path": str(tmp_path / f"e_{idx:03d}.png"),
                }
            )

    f_npz = tmp_path / "features.npz"
    l_csv = tmp_path / "labels.csv"
    df = pd.DataFrame(rows)
    np.savez_compressed(f_npz, X=np.vstack(vecs), ids=df["id"].to_numpy(dtype=str))
    df.to_csv(l_csv, index=False)

    model_out = tmp_path / "expr_models"
    metrics = train_expression_model(
        features_npz=f_npz,
        labels_csv=l_csv,
        model_version="test-expr-v1",
        output_dir=model_out,
    )
    assert (model_out / EXPRESSION_MODEL_PATH.name).exists()
    assert metrics["test_metrics"]["accuracy"] >= 0.65

    predictor = CustomExpressionPredictor(model_dir=model_out)
    assert predictor.loaded

    # Test prediction on cropped face
    out = predictor.predict_rgb(_make_synthetic_face(0), assume_cropped_face=True)
    assert out["face_detected"] is True
    assert out["detected_expression"] == "Happy"
    assert "disclaimer" in out

    # Test no-face input
    no_face = np.full((180, 180, 3), 200, dtype=np.uint8)
    nf_out = predictor.predict_rgb(no_face, assume_cropped_face=False)
    assert nf_out["face_detected"] is False
    assert nf_out["face_detection_quality"] == "no_face"
    assert nf_out["uncertain"] is True


def test_production_expression_model_if_trained():
    if not EXPRESSION_MODEL_PATH.exists():
        pytest.skip("Production expression model not trained yet.")
    predictor = CustomExpressionPredictor(MODELS_DIR)
    assert predictor.loaded
    assert len(predictor.metadata.get("classes", [])) == 7
