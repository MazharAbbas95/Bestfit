"""Phase 8 — FastAPI Custom ML Garment Color Inference Service."""

from __future__ import annotations

import base64
import json
import re
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .config import CONFIDENCE_REVIEW_THRESHOLD, MODELS_DIR
from .predictor import CustomColorPredictor, decode_image_bytes_to_rgb

MAX_IMAGE_BYTES = 8 * 1024 * 1024
DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)$")

predictor = CustomColorPredictor(MODELS_DIR)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    predictor.load()
    yield


app = FastAPI(
    title="BestFit Custom ML Garment Color Classifier",
    version="1.0.0",
    description="Classical ML garment color classifier trained from scratch on cleaned Kaggle apparel imagery.",
    lifespan=lifespan,
)


def _extract_bytes_from_data_url(data_url: str) -> bytes:
    match = DATA_URL_RE.match(data_url.strip())
    if not match:
        raise HTTPException(status_code=400, detail="Invalid base64 image data URL.")
    try:
        raw = base64.b64decode(match.group(2), validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Malformed base64 payload: {exc}") from exc
    if len(raw) == 0 or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image payload is empty or exceeds 8 MB limit.")
    return raw


@app.get("/health")
def health() -> Dict[str, Any]:
    if not predictor.loaded:
        predictor.load()
    meta = predictor.metadata or {}
    return {
        "status": "ok" if predictor.loaded else "degraded",
        "modelLoaded": predictor.loaded,
        "modelVersion": meta.get("model_version", None),
        "modelFamily": meta.get("model_family", None),
        "numFeatures": meta.get("num_features", len(predictor.feature_names)),
        "classes": meta.get("classes", []),
        "method": "custom_ml",
    }


@app.get("/model/info")
def model_info() -> Dict[str, Any]:
    if not predictor.loaded:
        predictor.load()
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="Trained color classifier artifacts are not available.")

    training_cfg_path = predictor.model_dir / "training_config.json"
    training_cfg = json.loads(training_cfg_path.read_text(encoding="utf-8")) if training_cfg_path.exists() else {}

    return {
        "modelLoaded": True,
        "metadata": predictor.metadata,
        "trainingConfig": training_cfg,
        "classMapping": predictor.class_mapping,
        "confidenceReviewThreshold": predictor.metadata.get(
            "confidence_review_threshold", CONFIDENCE_REVIEW_THRESHOLD
        ),
    }


@app.post("/predict/color")
async def predict_color(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    confidence_threshold: Optional[float] = Form(default=None),
) -> JSONResponse:
    if not predictor.loaded:
        predictor.load()
    if not predictor.loaded:
        raise HTTPException(
            status_code=503,
            detail="Custom ML color model is not trained/loaded yet. Run training pipeline first.",
        )

    raw_bytes: Optional[bytes] = None
    threshold = confidence_threshold

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="Uploaded file is empty or exceeds 8 MB limit.")
    else:
        content_type = (request.headers.get("content-type") or "").lower()
        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
            data_url = body.get("imageDataUrl")
            if not isinstance(data_url, str) or len(data_url) < 32:
                raise HTTPException(status_code=400, detail="imageDataUrl string is required.")
            raw_bytes = _extract_bytes_from_data_url(data_url)
            if isinstance(body.get("confidenceThreshold"), (int, float)):
                threshold = float(body["confidenceThreshold"])
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide either multipart 'file' upload or JSON body with 'imageDataUrl'.",
            )

    try:
        rgb = decode_image_bytes_to_rgb(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to decode uploaded image: {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[0] < 16 or rgb.shape[1] < 16:
        raise HTTPException(status_code=400, detail="Image dimensions must be at least 16x16 pixels.")

    result = predictor.predict_rgb(rgb, confidence_threshold=threshold)
    return JSONResponse(content=result)
