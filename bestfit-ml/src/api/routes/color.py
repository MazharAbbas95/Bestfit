"""FastAPI Route — System 1 Custom Shirt Color Classification."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from ...color_model.config import MODELS_DIR
from ...color_model.predict import CustomColorPredictor
from ...opencv_engine.camera_image import decode_camera_or_upload
from ...opencv_engine.pipeline import process_garment_image

router = APIRouter(tags=["color-classifier"])
MAX_IMAGE_BYTES = 10 * 1024 * 1024

color_predictor = CustomColorPredictor(MODELS_DIR)


def _run_color_prediction(
    raw_bytes: Optional[bytes],
    data_url: Optional[str],
    crop_box: Optional[Dict[str, float]],
    use_opencv_seg: bool,
    confidence_threshold: Optional[float],
) -> Dict[str, Any]:
    if not color_predictor.loaded:
        color_predictor.load()
    if not color_predictor.loaded:
        raise HTTPException(
            status_code=503,
            detail="System 1 color model (bestfit_color_classifier.joblib) is not loaded.",
        )

    if use_opencv_seg:
        # Enforce System 3 -> System 1 pipeline separation
        cv_res = process_garment_image(
            raw_bytes=raw_bytes,
            image_data_url=data_url,
            crop_box=crop_box,
            source_type="color_pipeline",
        )
        seg_mask = cv_res["cropped_mask"] if cv_res["segmentation"]["status"] != "failed" else None
        pred = color_predictor.predict_rgb(
            cv_res["cropped_rgb"],
            foreground_mask=seg_mask,
            confidence_threshold=confidence_threshold,
        )
        pred["opencv_preprocessing"] = {
            "segmentation_status": cv_res["segmentation"]["status"],
            "segmentation_method": cv_res["segmentation"]["method"],
            "segmentation_confidence": cv_res["segmentation"]["confidence"],
            "manual_crop_recommended": cv_res["segmentation"]["manual_crop_recommended"],
            "image_quality_ok": cv_res["image_quality"]["quality_ok"],
            "image_quality_score": cv_res["image_quality"]["quality_score"],
            "warnings": list(
                dict.fromkeys(cv_res["image_quality"]["warnings"] + cv_res["segmentation"]["warnings"])
            ),
        }
        return pred

    rgb, _ = decode_camera_or_upload(raw_bytes=raw_bytes, image_data_url=data_url)
    return color_predictor.predict_rgb(rgb, confidence_threshold=confidence_threshold)


@router.post("/api/ml/color/predict")
@router.post("/predict/color")
async def predict_color_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    confidence_threshold: Optional[float] = Form(default=None),
    use_opencv_segmentation: bool = Form(default=True),
    crop_box_json: Optional[str] = Form(default=None),
) -> JSONResponse:
    """Predict shirt/garment color using System 3 garment segmentation + System 1 trained ML model."""
    raw_bytes: Optional[bytes] = None
    data_url: Optional[str] = None
    crop_box: Optional[Dict[str, float]] = None
    threshold = confidence_threshold
    use_seg = use_opencv_segmentation

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file is empty or exceeds 10 MB limit.")
        if crop_box_json:
            try:
                crop_box = json.loads(crop_box_json)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid crop_box_json: {exc}") from exc
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Provide multipart file or JSON with imageDataUrl.") from exc
        data_url = body.get("imageDataUrl")
        if not isinstance(data_url, str) or len(data_url) < 32:
            raise HTTPException(status_code=400, detail="Valid imageDataUrl string is required.")
        if isinstance(body.get("cropBox"), dict):
            crop_box = body["cropBox"]
        if isinstance(body.get("confidenceThreshold"), (int, float)):
            threshold = float(body["confidenceThreshold"])
        if isinstance(body.get("useOpencvSegmentation"), bool):
            use_seg = body["useOpencvSegmentation"]

    try:
        pred = _run_color_prediction(raw_bytes, data_url, crop_box, use_seg, threshold)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to classify garment color: {exc}") from exc

    return JSONResponse(content=pred)
