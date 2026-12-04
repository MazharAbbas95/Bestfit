"""FastAPI Application Entrypoint for BestFit Three-System ML & OpenCV Service."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import hmac
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from .category_fallback import LocalCategoryPredictor
from .routes.color import color_predictor, router as color_router
from .routes.expression import expression_predictor, router as expression_router
from .routes.image_processing import router as image_router

category_predictor = LocalCategoryPredictor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    color_predictor.load()
    expression_predictor.load()
    category_predictor.load()
    yield


app = FastAPI(
    title="BestFit Three-System ML & Computer Vision API",
    version="2.0.0",
    description=(
        "Independent FastAPI inference service exposing System 1 (Custom Shirt Color Classifier), "
        "System 2 (Custom Facial Expression Classifier), and System 3 (OpenCV Image Intelligence)."
    ),
    lifespan=lifespan,
)


class InternalSecretMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        expected_secret = os.getenv("BESTFIT_ML_SECRET", "").strip()
        if expected_secret:
            supplied_secret = request.headers.get("x-bestfit-internal-secret", "")
            if not supplied_secret or not hmac.compare_digest(supplied_secret, expected_secret):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Internal ML service authentication required."},
                )
        return await call_next(request)


app.add_middleware(InternalSecretMiddleware)

app.include_router(color_router)
app.include_router(expression_router)
app.include_router(image_router)


@app.get("/api/ml/health")
@app.get("/health")
def health() -> Dict[str, Any]:
    if not color_predictor.loaded:
        color_predictor.load()
    if not expression_predictor.loaded:
        expression_predictor.load()

    c_meta = color_predictor.metadata or {}
    e_meta = expression_predictor.metadata or {}
    all_loaded = color_predictor.loaded and expression_predictor.loaded

    return {
        "status": "ok" if all_loaded else "degraded",
        "opencvEngineReady": True,
        # Backward-compatible top-level keys for existing Express /api/health
        "modelLoaded": color_predictor.loaded,
        "modelVersion": c_meta.get("model_version"),
        "modelFamily": c_meta.get("model_family"),
        "numFeatures": c_meta.get("num_features", len(color_predictor.feature_names)),
        "classes": c_meta.get("classes", []),
        "method": "custom_ml",
        "systems": {
            "color_classifier": {
                "loaded": color_predictor.loaded,
                "model_version": c_meta.get("model_version"),
                "model_family": c_meta.get("model_family"),
            },
            "category_fallback": {
                "loaded": category_predictor.loaded,
                "model_version": "local-category-v1",
                "model_family": "HistGradientBoosting",
            },
            "expression_classifier": {
                "loaded": expression_predictor.loaded,
                "model_version": e_meta.get("model_version"),
                "model_family": e_meta.get("model_family"),
            },
            "opencv_engine": {
                "loaded": True,
                "version": "opencv-hybrid-v1",
            },
        },
    }


@app.get("/api/ml/models/status")
def models_status() -> Dict[str, Any]:
    if not color_predictor.loaded:
        color_predictor.load()
    if not expression_predictor.loaded:
        expression_predictor.load()

    return {
        "color_model": {
            "loaded": color_predictor.loaded,
            "artifact": "models/color/bestfit_color_classifier.joblib",
            "metadata": color_predictor.metadata,
        },
        "category_fallback_model": {
            "loaded": category_predictor.loaded,
            "artifact": "models/garment_category_fallback.joblib",
            "classes": list(category_predictor.label_encoder.classes_) if category_predictor.label_encoder is not None else [],
        },
        "expression_model": {
            "loaded": expression_predictor.loaded,
            "artifact": "models/expression/bestfit_expression_classifier.joblib",
            "metadata": expression_predictor.metadata,
        },
        "opencv_engine": {
            "ready": True,
            "capabilities": [
                "exif_orientation",
                "quality_assessment",
                "hybrid_lab_edge_grabcut_segmentation",
                "manual_crop_refinement",
                "contour_and_pattern_stats",
                "cielab_color_regions",
            ],
        },
    }


@app.post("/api/ml/garment/fallback-attributes")
async def fallback_garment_attributes(request: Request) -> Dict[str, Any]:
    """Local Kaggle-trained category + OpenCV pattern fallback when optional Gemini key is unset."""
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Valid JSON body with imageDataUrl is required.") from exc
    data_url = body.get("imageDataUrl")
    if not isinstance(data_url, str) or len(data_url) < 32:
        raise HTTPException(status_code=400, detail="Valid imageDataUrl string is required.")
    crop_box = body.get("cropBox") if isinstance(body.get("cropBox"), dict) else None
    return category_predictor.predict_attributes(data_url=data_url, crop_box=crop_box)


@app.get("/model/info")
def legacy_color_model_info() -> Dict[str, Any]:
    if not color_predictor.loaded:
        color_predictor.load()
    if not color_predictor.loaded:
        raise HTTPException(status_code=503, detail="Color classifier not loaded.")
    return {
        "modelLoaded": True,
        "metadata": color_predictor.metadata,
        "trainingConfig": color_predictor.metadata.get("training_config", {}),
        "classMapping": color_predictor.class_mapping,
    }
