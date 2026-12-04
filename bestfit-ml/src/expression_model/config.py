"""Configuration and expression taxonomy for System 2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

ML_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ML_ROOT / "datasets"
RAW_EXPRESSION_DIR = Path(
    os.environ.get("BESTFIT_EXPRESSION_RAW_DIR") or (DATASETS_DIR / "raw" / "expression")
)
CLEANED_DIR = DATASETS_DIR / "cleaned" / "expression"
QUARANTINE_DIR = DATASETS_DIR / "cleaned" / "expression_quarantine"
PROCESSED_DIR = DATASETS_DIR / "processed" / "expression"
MANIFESTS_DIR = DATASETS_DIR / "manifests"

MODELS_DIR = ML_ROOT / "models" / "expression"
EXPRESSION_MODEL_PATH = MODELS_DIR / "bestfit_expression_classifier.joblib"
EXPRESSION_METADATA_PATH = MODELS_DIR / "metadata.json"
REPORTS_DIR = ML_ROOT / "reports" / "expression"

RANDOM_SEED = 42
FACE_NORM_SIZE = 48
MIN_IMAGE_DIM = 32
CONFIDENCE_REVIEW_THRESHOLD = 0.45

KAGGLE_EXPRESSION_SLUG = "msambare/fer2013"
KAGGLE_EXPRESSION_ARCHIVE = "fer2013.zip"

EXPRESSION_CLASSES: List[str] = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

RAW_TO_EXPRESSION_LABEL: Dict[str, str] = {
    "angry": "Angry",
    "anger": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "happy": "Happy",
    "sad": "Sad",
    "surprise": "Surprise",
    "surprised": "Surprise",
    "neutral": "Neutral",
}

# Optional non-prescriptive BestFit styling mood suggestions (user always chooses mood manually)
EXPRESSION_TO_MOOD_SUGGESTION: Dict[str, str] = {
    "Happy": "Energetic",
    "Surprise": "Creative",
    "Neutral": "Minimal",
    "Sad": "Low-Energy",
    "Angry": "Confident & Bold",
    "Fear": "Relaxed",
    "Disgust": "Minimal",
}
