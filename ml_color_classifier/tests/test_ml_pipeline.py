"""Phase 11 — Automated Test Suite for BestFit Custom ML Color Classifier."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml_color_classifier.src import api as ml_api
from ml_color_classifier.src.cleaning_pipeline import (
    _assign_near_duplicate_groups,
    _normalize_label,
    _validate_image_and_hash,
)
from ml_color_classifier.src.config import MODELS_DIR
from ml_color_classifier.src.features import FEATURE_NAMES, extract_features_from_rgb
from ml_color_classifier.src.predictor import CustomColorPredictor
from ml_color_classifier.src.retrain_from_feedback import (
    promote_version,
    validate_and_extract_feedback,
)
from ml_color_classifier.src.segmentation import segment_garment_foreground
from ml_color_classifier.src.train import (
    stratified_group_train_val_test_split,
    train_and_evaluate,
)


def _make_shirt_rgb(fg_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int] = (242, 242, 242), seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = 160, 160
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = bg_rgb
    yy, xx = np.ogrid[:h, :w]
    body = (np.abs(xx - w // 2) < 42) & (np.abs(yy - h // 2) < 52)
    sleeves = (np.abs(xx - w // 2) < 60) & (yy > 32) & (yy < 75)
    garment = body | sleeves
    noise = rng.integers(-6, 7, size=(h, w, 3))
    fg_arr = np.clip(np.array(fg_rgb)[None, None, :] + noise, 0, 255).astype(np.uint8)
    img[garment] = fg_arr[garment]
    return img


def _encode_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_label_normalization_preserves_taxonomy():
    assert _normalize_label("Navy Blue") == ("Blue", "ok")
    assert _normalize_label("Off White") == ("White", "ok")
    assert _normalize_label("Charcoal") == ("Grey", "ok")
    assert _normalize_label("Maroon") == ("Red", "ok")
    assert _normalize_label("Multi")[0] is None
    assert _normalize_label("NA")[0] is None
    assert _normalize_label("")[0] is None


def test_image_validation_rejects_corrupt_zero_byte_and_tiny(tmp_path: Path):
    zero = tmp_path / "zero.jpg"
    zero.write_bytes(b"")
    ok, reason, _ = _validate_image_and_hash(zero)
    assert not ok and reason == "zero_byte_file"

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-image-header-12345")
    ok, reason, _ = _validate_image_and_hash(corrupt)
    assert not ok and "corrupt" in reason

    tiny = tmp_path / "tiny.jpg"
    Image.new("RGB", (20, 20), (120, 40, 40)).save(tiny)
    ok, reason, _ = _validate_image_and_hash(tiny)
    assert not ok and "invalid_dimensions" in reason

    flat = tmp_path / "flat.jpg"
    Image.new("RGB", (80, 80), (120, 120, 120)).save(flat)
    ok, reason, _ = _validate_image_and_hash(flat)
    assert not ok and reason == "degenerate_flat_image"

    # Valid RGBA image with transparency should composite cleanly
    rgba_path = tmp_path / "shirt.png"
    rgba = Image.new("RGBA", (80, 80), (240, 240, 240, 0))
    shirt = _make_shirt_rgb((30, 60, 140))
    Image.fromarray(shirt).convert("RGBA").resize((80, 80)).save(rgba_path)
    ok, reason, meta = _validate_image_and_hash(rgba_path)
    assert ok and reason == "ok" and len(meta["phash"]) > 0


def test_near_duplicate_grouping_and_leakage_free_split():
    # Two identical hashes + two different hashes
    recs = [
        {"phash": "ffff0000ffff0000"},
        {"phash": "ffff0000ffff0001"},  # 1 bit apart -> same dup group
        {"phash": "0000ffff0000ffff"},
        {"phash": "123456789abcdef0"},
    ]
    clusters = _assign_near_duplicate_groups(recs, max_hamming=4)
    assert clusters == 1
    assert recs[0]["dup_group_id"] == recs[1]["dup_group_id"]
    assert recs[0]["dup_group_id"] != recs[2]["dup_group_id"]

    # Group split test across 60 samples and 30 groups
    y = np.array([i % 3 for i in range(60)])
    groups = np.array([f"g_{i // 2}" for i in range(60)])
    tr, va, te = stratified_group_train_val_test_split(y, groups)
    assert set(groups[tr]).isdisjoint(set(groups[va]))
    assert set(groups[tr]).isdisjoint(set(groups[te]))
    assert set(groups[va]).isdisjoint(set(groups[te]))
    assert len(tr) + len(va) + len(te) == 60


def test_segmentation_and_feature_consistency():
    blue_shirt = _make_shirt_rgb((34, 72, 145))
    seg = segment_garment_foreground(blue_shirt)
    assert seg.segmentation_ok
    assert 0.15 < seg.fg_ratio < 0.85

    f1 = extract_features_from_rgb(blue_shirt)
    f2 = extract_features_from_rgb(blue_shirt)
    assert f1.vector.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f1.vector))
    assert np.allclose(f1.vector, f2.vector, atol=1e-6)
    # Solid shirt must NOT invent secondary colors
    assert len(f1.secondary_clusters) == 0

    # Striped blue + yellow shirt (~30% stripe coverage) SHOULD detect an authentic secondary cluster
    striped = blue_shirt.copy()
    for y in range(44, 118, 14):
        striped[y : y + 5, 45:115] = (235, 200, 35)
    f_striped = extract_features_from_rgb(striped)
    assert len(f_striped.secondary_clusters) >= 1


def test_synthetic_end_to_end_training_loading_and_api(tmp_path: Path):
    palette = {
        "Blue": (35, 72, 150),
        "Red": (188, 36, 42),
        "Green": (40, 120, 62),
        "White": (244, 244, 246),
        "Black": (22, 22, 26),
    }
    feat_rows = []
    lbl_rows = []
    idx = 0
    for color_name, rgb_val in palette.items():
        for k in range(18):
            idx += 1
            jitter = tuple(int(np.clip(c + ((k % 5) - 2) * 5, 5, 250)) for c in rgb_val)
            img = _make_shirt_rgb(jitter, bg_rgb=(215, 215, 212), seed=idx)
            ext = extract_features_from_rgb(img, allow_grabcut=False)
            sid = f"syn_{idx:03d}"
            feat_rows.append({"id": sid, **{n: float(v) for n, v in zip(FEATURE_NAMES, ext.vector)}})
            lbl_rows.append(
                {
                    "id": sid,
                    "canonical_color": color_name,
                    "raw_shade": color_name,
                    "articleType": "Shirts",
                    "dup_group_id": f"grp_{idx:03d}",
                    "image_path": str(tmp_path / f"{sid}.png"),
                }
            )

    f_csv = tmp_path / "features.csv"
    l_csv = tmp_path / "labels.csv"
    pd.DataFrame(feat_rows).to_csv(f_csv, index=False)
    pd.DataFrame(lbl_rows).to_csv(l_csv, index=False)

    model_out = tmp_path / "models"
    metrics = train_and_evaluate(
        features_csv=f_csv,
        labels_csv=l_csv,
        model_version="test-v1",
        output_dir=model_out,
    )
    assert metrics["test_metrics"]["accuracy"] >= 0.70

    pred_engine = CustomColorPredictor(model_dir=model_out)
    assert pred_engine.loaded

    red_test = _make_shirt_rgb((192, 32, 38), bg_rgb=(220, 220, 220), seed=999)
    res = pred_engine.predict_rgb(red_test)
    assert res["method"] == "custom_ml"
    assert res["primaryColor"]["name"] == "Red"
    assert 0.0 <= res["primaryColor"]["confidence"] <= 1.0

    # Low-confidence threshold should trigger uncertain review flag
    uncertain_res = pred_engine.predict_rgb(red_test, confidence_threshold=0.9999)
    assert uncertain_res["uncertain"] is True
    assert uncertain_res["reviewReason"] is not None

    # Test rollback helper
    promote_version("test-v1", models_dir=model_out)
    assert (model_out / "active_version.txt").read_text(encoding="utf-8").strip() == "test-v1"

    # Test FastAPI endpoints against trained temp model
    old_predictor = ml_api.predictor
    ml_api.predictor = pred_engine
    try:
        client = TestClient(ml_api.app)
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["modelLoaded"] is True

        info = client.get("/model/info")
        assert info.status_code == 200
        assert info.json()["metadata"]["model_version"] == "test-v1"

        png_bytes = _encode_png_bytes(red_test)
        resp = client.post("/predict/color", files={"file": ("shirt.png", png_bytes, "image/png")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["primaryColor"]["name"] == "Red"
        assert body["method"] == "custom_ml"

        # JSON data URL upload
        b64 = base64.b64encode(png_bytes).decode("ascii")
        resp_json = client.post("/predict/color", json={"imageDataUrl": f"data:image/png;base64,{b64}"})
        assert resp_json.status_code == 200
        assert resp_json.json()["primaryColor"]["name"] == "Red"

        # Invalid bytes -> 400
        bad_resp = client.post("/predict/color", files={"file": ("bad.png", b"corrupt", "image/png")})
        assert bad_resp.status_code == 400
    finally:
        ml_api.predictor = old_predictor


def test_feedback_validation_enforces_consent_and_quality(tmp_path: Path):
    shirt_bytes = _encode_png_bytes(_make_shirt_rgb((40, 110, 60)))
    b64 = base64.b64encode(shirt_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{b64}"

    records = [
        {"id": "no_consent", "consentForTraining": False, "correctedColor": "Green", "imageDataUrl": data_url},
        {"id": "bad_color", "consentForTraining": True, "correctedColor": "NeonUltraviolet", "imageDataUrl": data_url},
        {"id": "valid_1", "consentForTraining": True, "correctedColor": "Olive", "imageDataUrl": data_url},
        {"id": "dup_1", "consentForTraining": True, "correctedColor": "Green", "imageDataUrl": data_url},
    ]
    feats, lbls, rejected = validate_and_extract_feedback(records, set(), tmp_path / "fb_imgs")
    assert len(feats) == 1
    assert lbls[0]["canonical_color"] == "Green"
    assert len(rejected) == 3
    reasons = {r["id"]: r["reason"] for r in rejected}
    assert reasons["no_consent"] == "missing_training_consent"
    assert "invalid_corrected_color" in reasons["bad_color"]
    assert reasons["dup_1"] == "duplicate_feedback_image"


def test_production_model_predicts_unseen_repo_sample_assets():
    if not (MODELS_DIR / "model.joblib").exists():
        pytest.skip("Production model not trained yet in workspace.")
    predictor = CustomColorPredictor(MODELS_DIR)
    sample_shirt = Path(__file__).resolve().parents[2] / "src" / "assets" / "images" / "sample_garment_shirt_1795847763371.jpg"
    if not sample_shirt.exists():
        pytest.skip("Sample asset missing.")
    with Image.open(sample_shirt) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    out = predictor.predict_rgb(rgb)
    assert out["method"] == "custom_ml"
    assert out["primaryColor"]["name"] in {"Blue"}
