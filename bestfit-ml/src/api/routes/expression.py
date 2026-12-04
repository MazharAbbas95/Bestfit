"""FastAPI Route — System 2 Facial Expression Classification (Transient In-Memory Processing)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from ...common.image_utils import decode_data_url_bytes, decode_image_bytes_to_rgb
from ...expression_model.config import MODELS_DIR
from ...expression_model.predict import CustomExpressionPredictor
from ...expression_model.skin_tone import analyze_face_skin_tone

router = APIRouter(tags=["expression-classifier"])
MAX_IMAGE_BYTES = 8 * 1024 * 1024

expression_predictor = CustomExpressionPredictor(MODELS_DIR)


@router.post("/api/ml/expression/predict")
async def predict_expression_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    assume_cropped_face: bool = Form(default=False),
) -> JSONResponse:
    """Transiently classify visible facial expression; never stores selfies on disk."""
    if not expression_predictor.loaded:
        expression_predictor.load()
    if not expression_predictor.loaded:
        raise HTTPException(
            status_code=503,
            detail="System 2 expression model (bestfit_expression_classifier.joblib) is not loaded.",
        )

    raw_bytes: Optional[bytes] = None
    cropped_flag = assume_cropped_face

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image is empty or exceeds 8 MB limit.")
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Provide multipart file or JSON with imageDataUrl.") from exc
        data_url = body.get("imageDataUrl")
        if not isinstance(data_url, str) or len(data_url) < 32:
            raise HTTPException(status_code=400, detail="Valid imageDataUrl string is required.")
        try:
            _, raw_bytes = decode_data_url_bytes(data_url, max_bytes=MAX_IMAGE_BYTES)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if isinstance(body.get("assumeCroppedFace"), bool):
            cropped_flag = body["assumeCroppedFace"]

    try:
        rgb = decode_image_bytes_to_rgb(raw_bytes)
        result = expression_predictor.predict_rgb(rgb, assume_cropped_face=cropped_flag)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to process face image: {exc}") from exc

    return JSONResponse(content=result)


@router.post("/api/ml/skin/analyze")
async def analyze_skin_tone_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
) -> JSONResponse:
    """Transiently estimate facial skin undertone & contrast using OpenCV YuNet + CIELAB/ITA."""
    raw_bytes: Optional[bytes] = None
    data_url: Optional[str] = None

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image is empty or exceeds 8 MB limit.")
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Provide multipart file or JSON with imageDataUrl.") from exc
        data_url = body.get("imageDataUrl")
        if not isinstance(data_url, str) or len(data_url) < 32:
            raise HTTPException(status_code=400, detail="Valid imageDataUrl string is required.")

    try:
        result = analyze_face_skin_tone(raw_bytes=raw_bytes, image_data_url=data_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to analyze facial skin tone: {exc}") from exc

    return JSONResponse(content=result)
