"""Unit & Integration Tests for System 1 (Custom Shirt Color Classifier)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.color_model.clean_dataset import normalize_color_label
from src.color_model.config import COLOR_MODEL_PATH, MODELS_DIR
from src.color_model.feature_extraction import FEATURE_NAMES, extract_color_features_from_rgb
from src.color_model.predict import CustomColorPredictor
from src.color_model.train import train_color_model
from src.common.dataset_utils import assign_near_duplicate_groups, stratified_group_train_val_test_split
from src.common.validation import validate_image_file


def _make_shirt_rgb(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = (242, 242, 242),
    seed: int = 7,
) -> np.ndarray:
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


def test_color_label_normalization():
    assert normalize_color_label("Navy Blue") == ("Blue", "ok")
    assert normalize_color_label("Off White") == ("White", "ok")
    assert normalize_color_label("Charcoal") == ("Grey", "ok")
    assert normalize_color_label("Maroon") == ("Maroon", "ok")
    assert normalize_color_label("Burgundy") == ("Maroon", "ok")
    assert normalize_color_label("Multi")[0] is None
    assert normalize_color_label("NA")[0] is None
    assert normalize_color_label("")[0] is None


def test_image_file_validation_and_hashing(tmp_path: Path):
    zero = tmp_path / "zero.jpg"
    zero.write_bytes(b"")
    ok, reason, _ = validate_image_file(zero, min_dim=48)
    assert not ok and reason == "zero_byte_file"

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"corrupt-bytes")
    ok, reason, _ = validate_image_file(corrupt, min_dim=48)
    assert not ok and "corrupt" in reason

    tiny = tmp_path / "tiny.jpg"
    Image.new("RGB", (20, 20), (100, 40, 40)).save(tiny)
    ok, reason, _ = validate_image_file(tiny, min_dim=48)
    assert not ok and "invalid_dimensions" in reason

    valid = tmp_path / "shirt.png"
    Image.fromarray(_make_shirt_rgb((35, 70, 145))).save(valid)
    ok, reason, meta = validate_image_file(valid, min_dim=48)
    assert ok and reason == "ok" and len(meta["sha256"]) == 64 and len(meta["phash"]) > 0


def test_near_duplicate_grouping_and_leakage_free_split():
    recs = [
        {"phash": "ffff0000ffff0000"},
        {"phash": "ffff0000ffff0001"},
        {"phash": "0000ffff0000ffff"},
        {"phash": "123456789abcdef0"},
    ]
    clusters = assign_near_duplicate_groups(recs, max_hamming=4)
    assert clusters == 1
    assert recs[0]["dup_group_id"] == recs[1]["dup_group_id"]
    assert recs[0]["dup_group_id"] != recs[2]["dup_group_id"]

    y = np.array([i % 3 for i in range(60)])
    groups = np.array([f"g_{i // 2}" for i in range(60)])
    tr, va, te = stratified_group_train_val_test_split(y, groups)
    assert set(groups[tr]).isdisjoint(set(groups[va]))
    assert set(groups[tr]).isdisjoint(set(groups[te]))
    assert set(groups[va]).isdisjoint(set(groups[te]))


def test_feature_consistency_and_multicolor_detection():
    blue = _make_shirt_rgb((34, 72, 145))
    f1 = extract_color_features_from_rgb(blue)
    f2 = extract_color_features_from_rgb(blue)
    assert f1.vector.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f1.vector))
    assert np.allclose(f1.vector, f2.vector, atol=1e-6)
    assert len(f1.secondary_clusters) == 0

    striped = blue.copy()
    for y in range(44, 118, 14):
        striped[y : y + 5, 45:115] = (235, 200, 35)
    f_striped = extract_color_features_from_rgb(striped)
    assert len(f_striped.secondary_clusters) >= 1


def test_color_pipeline_train_save_reload_and_predict(tmp_path: Path):
    palette = {
        "Blue": (35, 72, 150),
        "Red": (195, 36, 42),
        "Maroon": (110, 26, 38),
        "Green": (40, 120, 62),
        "White": (244, 244, 246),
        "Black": (22, 22, 26),
    }
    feat_rows = []
    lbl_rows = []
    idx = 0
    for color_name, rgb_val in palette.items():
        for k in range(15):
            idx += 1
            jitter = tuple(int(np.clip(c + ((k % 5) - 2) * 4, 5, 250)) for c in rgb_val)
            img = _make_shirt_rgb(jitter, bg_rgb=(215, 215, 212), seed=idx)
            ext = extract_color_features_from_rgb(img, allow_grabcut=False)
            sid = f"c_{idx:03d}"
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
    metrics = train_color_model(features_csv=f_csv, labels_csv=l_csv, model_version="test-color-v1", output_dir=model_out)
    assert (model_out / COLOR_MODEL_PATH.name).exists()
    assert metrics["test_metrics"]["accuracy"] >= 0.70

    predictor = CustomColorPredictor(model_dir=model_out)
    assert predictor.loaded
    res = predictor.predict_rgb(_make_shirt_rgb((196, 34, 40), bg_rgb=(220, 220, 220), seed=99))
    assert res["primary_color"] == "Red"
    assert res["dominant_hex"].startswith("#")
    assert len(res["color_proportions"]) >= 1
    assert res["model_version"] == "test-color-v1"


def test_production_color_model_if_trained():
    if not COLOR_MODEL_PATH.exists():
        pytest.skip("Production color model not trained yet.")
    predictor = CustomColorPredictor(MODELS_DIR)
    assert predictor.loaded
    for expected, rgb_val in [("Red", (200, 35, 42)), ("Blue", (36, 76, 148)), ("Black", (18, 18, 22)), ("White", (245, 245, 247))]:
        out = predictor.predict_rgb(_make_shirt_rgb(rgb_val, bg_rgb=(220, 220, 220)))
        assert out["primary_color"] == expected
