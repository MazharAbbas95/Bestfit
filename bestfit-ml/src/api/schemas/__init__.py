"""Pydantic Schemas for BestFit Three-System FastAPI Endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CropBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class ImageProcessRequest(BaseModel):
    imageDataUrl: str = Field(..., min_length=32)
    cropBox: Optional[CropBox] = None
    sourceType: str = "upload"


class ColorPredictRequest(BaseModel):
    imageDataUrl: str = Field(..., min_length=32)
    cropBox: Optional[CropBox] = None
    useOpencvSegmentation: bool = True
    confidenceThreshold: Optional[float] = None


class ExpressionPredictRequest(BaseModel):
    imageDataUrl: str = Field(..., min_length=32)
    assumeCroppedFace: bool = False
