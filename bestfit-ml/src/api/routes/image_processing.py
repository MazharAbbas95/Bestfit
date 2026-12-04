"""FastAPI Route — System 3 OpenCV Image Intelligence."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from ...opencv_engine.pipeline import process_garment_image

router = APIRouter(tags=["opencv-image-processing"])
MAX_IMAGE_BYTES = 10 * 1024 * 1024


@router.post("/api/ml/image/process")
async def process_image_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    crop_box_json: Optional[str] = Form(default=None),
    source_type: str = Form(default="upload"),
) -> JSONResponse:
    """Process camera/upload/wardrobe image through OpenCV preprocessing, segmentation, and attribute extraction."""
    raw_bytes: Optional[bytes] = None
    data_url: Optional[str] = None
    crop_box: Optional[Dict[str, float]] = None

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
        source_type = str(body.get("sourceType") or source_type)

    try:
        result = process_garment_image(
            raw_bytes=raw_bytes,
            image_data_url=data_url,
            crop_box=crop_box,
            source_type=source_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to process image: {exc}") from exc

    # Strip internal numpy arrays from HTTP JSON payload
    payload = {k: v for k, v in result.items() if k not in {"source_rgb", "cropped_rgb", "cropped_mask"}}
    return JSONResponse(content=payload)
