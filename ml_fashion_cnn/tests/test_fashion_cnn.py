"""Automated unit & integration tests for the BestFit Fashion-MNIST CNN & BestFit Suggester."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from ml_color_classifier.src.predictor import decode_image_bytes_to_rgb
from ml_fashion_cnn.src.config import FASHION_MNIST_CLASSES, MODELS_DIR
from ml_fashion_cnn.src.predictor import FashionCnnBestFitPredictor
from ml_fashion_cnn.src.preprocessing import rgb_to_fashion_mnist_tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SHIRT = REPO_ROOT / "src" / "assets" / "images" / "sample_garment_shirt_1795847763371.jpg"
SAMPLE_TROUSERS = REPO_ROOT / "src" / "assets" / "images" / "sample_garment_trousers_1795847763952.jpg"
SAMPLE_SHOES = REPO_ROOT / "src" / "assets" / "images" / "sample_garment_shoes_1795847765094.jpg"


def test_preprocessing_produces_valid_fashion_mnist_tensor():
    synthetic = np.full((120, 120, 3), 245, dtype=np.uint8)
    synthetic[25:95, 35:85] = [60, 110, 180]
    tensor = rgb_to_fashion_mnist_tensor(synthetic)
    assert tensor.shape == (1, 28, 28, 1)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0
    # Corners must be 0.0 (inverted background) and center must be bright silhouette
    assert float(tensor[0, 0, 0, 0]) == 0.0
    assert float(tensor[0, 14, 14, 0]) > 0.15


def test_trained_cnn_prediction_and_bestfit_suggester():
    if not (MODELS_DIR / "fashion_mnist_cnn.keras").exists():
        pytest.skip("Trained Fashion-MNIST CNN artifact not present yet.")

    predictor = FashionCnnBestFitPredictor(MODELS_DIR)
    assert predictor.loaded is True

    if SAMPLE_SHIRT.exists():
        rgb = decode_image_bytes_to_rgb(SAMPLE_SHIRT.read_bytes())
        pred = predictor.predict_rgb(rgb)
        assert pred["predictedClass"] in FASHION_MNIST_CLASSES
        assert 0.0 <= pred["confidence"] <= 1.0
        assert len(pred["styleEmbedding"]) == 128
        assert pred["bestfitMapping"]["role"] in {"top", "bottom", "outerwear", "shoes", "dress", "accessory"}

    garments = [
        {
            "id": "g_shirt",
            "name": "Sky Blue Oxford Shirt",
            "category": "Shirts",
            "primaryColor": "Sky Blue",
            "primaryColorHex": "#7EB6D9",
            "formality": "Business",
            "status": "available",
            "fabricWeight": "light",
        },
        {
            "id": "g_wash",
            "name": "In-Wash Trousers",
            "category": "Trousers",
            "primaryColor": "Beige",
            "primaryColorHex": "#D7C4A3",
            "formality": "Smart Casual",
            "status": "in_wash",
            "fabricWeight": "medium",
        },
        {
            "id": "g_chino",
            "name": "Charcoal Tailored Trousers",
            "category": "Trousers",
            "primaryColor": "Charcoal",
            "primaryColorHex": "#2C303A",
            "formality": "Business",
            "status": "available",
            "fabricWeight": "medium",
        },
        {
            "id": "g_shoe",
            "name": "Black Chelsea Boots",
            "category": "Shoes",
            "subcategory": "Ankle Boots",
            "primaryColor": "Black",
            "primaryColorHex": "#141417",
            "formality": "Smart Casual",
            "status": "available",
            "fabricWeight": "medium",
        },
    ]

    result = predictor.suggest_bestfit(
        garments=garments,
        occasion="Office Day",
        dress_code="Business",
        anchor_garment_id="g_shirt",
        top_k=3,
    )
    assert len(result["suggestions"]) == 1
    top_outfit = result["suggestions"][0]
    assert "g_shirt" in top_outfit["garmentIds"]
    assert "g_wash" not in top_outfit["garmentIds"]
    assert 0 <= top_outfit["score"] <= 100
