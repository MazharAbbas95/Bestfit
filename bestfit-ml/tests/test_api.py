"""FastAPI Endpoint Integration Tests across All Three BestFit Systems."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app
from src.api.category_fallback import _apply_shoe_detector, _guard_face_confounded_category
from src.color_model.config import COLOR_MODEL_PATH
from src.expression_model.config import EXPRESSION_MODEL_PATH, RAW_EXPRESSION_DIR


def _encode_rgb_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_shirt_b64(fg: tuple[int, int, int] = (38, 76, 152)) -> str:
    h, w = 180, 180
    img = np.full((h, w, 3), 238, dtype=np.uint8)
    img[36:146, 48:132] = fg
    return _encode_rgb_b64(img)


def test_prominent_face_invalidates_footwear_and_accessory_predictions():
    category, confidence, notice = _guard_face_confounded_category("Shoes", 0.551, 0.122)
    assert category == "Other"
    assert confidence == 0.2
    assert notice and "prominent face" in notice

    category, confidence, notice = _guard_face_confounded_category("Shirts", 0.82, 0.122)
    assert category == "Shirts"
    assert confidence == 0.82
    assert notice is None


def test_shoe_detector_corrects_category_only_at_its_validation_threshold():
    assert _apply_shoe_detector("Accessories", 0.924, 0.973) == ("Shoes", 0.973)
    assert _apply_shoe_detector("Accessories", 0.924, 0.599) == ("Accessories", 0.924)
    assert _apply_shoe_detector("Shoes", 0.991, 0.2) == ("Shoes", 0.991)


def test_fastapi_health_models_status_and_opencv_process():
    client = TestClient(app)

    h = client.get("/api/ml/health")
    assert h.status_code == 200
    assert h.json()["opencvEngineReady"] is True

    st = client.get("/api/ml/models/status")
    assert st.status_code == 200
    assert st.json()["opencv_engine"]["ready"] is True

    proc = client.post(
        "/api/ml/image/process",
        json={"imageDataUrl": _make_shirt_b64(), "sourceType": "camera"},
    )
    assert proc.status_code == 200
    body = proc.json()
    assert body["segmentation"]["status"] in {"success", "low_confidence"}
    assert body["color_regions"]["dominant_hex"].startswith("#")

    bad = client.post("/api/ml/image/process", json={"imageDataUrl": "not-a-valid-image"})
    assert bad.status_code == 400


def test_fastapi_production_three_system_inference():
    if not (COLOR_MODEL_PATH.exists() and EXPRESSION_MODEL_PATH.exists()):
        pytest.skip("Production .joblib models not trained yet.")

    client = TestClient(app)
    h = client.get("/api/ml/health")
    assert h.status_code == 200
    hj = h.json()
    assert hj["status"] == "ok"
    assert hj["systems"]["color_classifier"]["loaded"] is True
    assert hj["systems"]["expression_classifier"]["loaded"] is True
    assert hj["systems"]["opencv_engine"]["loaded"] is True

    # Test System 3 -> System 1 color prediction on real repo garment photo
    repo_shirt = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "assets"
        / "images"
        / "sample_garment_shirt_1795847763371.jpg"
    )
    if repo_shirt.exists():
        b64 = "data:image/jpeg;base64," + base64.b64encode(repo_shirt.read_bytes()).decode("ascii")
        proc = client.post("/api/ml/image/process", json={"imageDataUrl": b64, "sourceType": "upload"})
        assert proc.status_code == 200
        assert proc.json()["geometry"]["garment_dimensions_px"]["width"] > 50

        col = client.post("/api/ml/color/predict", json={"imageDataUrl": b64})
        assert col.status_code == 200
        cj = col.json()
        assert cj["method"] == "custom_ml"
        assert cj["primary_color"] == "Blue"
        assert cj["model_version"] == "bestfit-color-classifier-v1"
        assert "opencv_preprocessing" in cj

    # Test System 2 expression prediction on a real FER-2013 test image and on a no-face image
    fer_happy = RAW_EXPRESSION_DIR / "extracted" / "test" / "happy"
    if fer_happy.is_dir():
        first_face = next(fer_happy.iterdir(), None)
        if first_face is not None:
            fb64 = "data:image/jpeg;base64," + base64.b64encode(first_face.read_bytes()).decode("ascii")
            expr = client.post(
                "/api/ml/expression/predict",
                json={"imageDataUrl": fb64, "assumeCroppedFace": True},
            )
            assert expr.status_code == 200
            ej = expr.json()
            assert ej["face_detected"] is True
            assert ej["detected_expression"] in {"Happy", "Surprise", "Neutral", "Angry", "Sad", "Fear", "Disgust"}
            assert ej["model_version"] == "bestfit-expression-classifier-v1"

    no_face_b64 = _encode_rgb_b64(np.full((180, 180, 3), 210, dtype=np.uint8))
    nf = client.post("/api/ml/expression/predict", json={"imageDataUrl": no_face_b64})
    assert nf.status_code == 200
    assert nf.json()["face_detected"] is False
    assert nf.json()["face_detection_quality"] == "no_face"

    # Test local garment category/pattern fallback
    repo_tee = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "assets"
        / "images"
        / "sample_garment_tee_1795847765083.jpg"
    )
    if repo_tee.exists():
        tb64 = "data:image/jpeg;base64," + base64.b64encode(repo_tee.read_bytes()).decode("ascii")
        fb = client.post("/api/ml/garment/fallback-attributes", json={"imageDataUrl": tb64})
        assert fb.status_code == 200
        fbj = fb.json()
        assert fbj["category"] == "T-shirts"
        assert fbj["pattern"] == "Solid"

    # Test transient YuNet + CIELAB facial skin undertone endpoint
    sk = client.post("/api/ml/skin/analyze", json={"imageDataUrl": no_face_b64})
    assert sk.status_code == 200
    skj = sk.json()
    assert skj["faceDetected"] is False
    assert skj["undertone"] == "neutral"
    assert skj["contrastLevel"] == "medium"
    assert skj["transient"] is True
    assert skj["model"] == "opencv-yunet-skin-v1"
