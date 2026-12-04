"""Configuration and controlled BestFit color taxonomy for System 1."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

ML_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ML_ROOT / "datasets"
RAW_COLOR_DIR = Path(os.environ.get("BESTFIT_COLOR_RAW_DIR") or (DATASETS_DIR / "raw" / "color"))
CLEANED_DIR = DATASETS_DIR / "cleaned" / "color"
QUARANTINE_DIR = DATASETS_DIR / "cleaned" / "color_quarantine"
PROCESSED_DIR = DATASETS_DIR / "processed" / "color"
MANIFESTS_DIR = DATASETS_DIR / "manifests"

MODELS_DIR = ML_ROOT / "models" / "color"
COLOR_MODEL_PATH = MODELS_DIR / "bestfit_color_classifier.joblib"
COLOR_METADATA_PATH = MODELS_DIR / "metadata.json"
REPORTS_DIR = ML_ROOT / "reports" / "color"

RANDOM_SEED = 42
TARGET_IMAGE_SIZE = 224
MIN_IMAGE_DIM = 48
MAX_ASPECT_RATIO = 4.0
MINIMUM_SAMPLES_PER_CLASS = 30
CONFIDENCE_REVIEW_THRESHOLD = 0.55

KAGGLE_COLOR_SLUG = "paramaggarwal/fashion-product-images-small"
KAGGLE_COLOR_ARCHIVE = "fashion-product-images-small.zip"

# Upper-body garment categories for System 1
UPPER_BODY_ARTICLE_TYPES = {
    "Shirts",
    "Tshirts",
    "Tops",
    "Sweatshirts",
    "Sweaters",
    "Kurtas",
    "Tunics",
    "Jackets",
    "Blazers",
}

# Controlled BestFit canonical color taxonomy (13 well-populated classes from dataset)
CANONICAL_COLORS: List[str] = [
    "Black",
    "White",
    "Grey",
    "Red",
    "Maroon",
    "Pink",
    "Orange",
    "Yellow",
    "Beige",
    "Brown",
    "Blue",
    "Green",
    "Purple",
]

# Representative display HEX + BestFit 18-color palette mapping
CANONICAL_COLOR_META: Dict[str, Dict[str, str]] = {
    "Black": {"hex": "#141418", "bestfitName": "Black"},
    "White": {"hex": "#F7F7FA", "bestfitName": "White"},
    "Grey": {"hex": "#6E7485", "bestfitName": "Slate Grey"},
    "Red": {"hex": "#C83232", "bestfitName": "Burgundy"},
    "Maroon": {"hex": "#8B2635", "bestfitName": "Burgundy"},
    "Pink": {"hex": "#E3B4C2", "bestfitName": "Blush Pink"},
    "Orange": {"hex": "#B85A3F", "bestfitName": "Terracotta"},
    "Yellow": {"hex": "#C89B3C", "bestfitName": "Mustard"},
    "Beige": {"hex": "#D4C2A8", "bestfitName": "Beige"},
    "Brown": {"hex": "#6B4631", "bestfitName": "Brown"},
    "Blue": {"hex": "#395C8A", "bestfitName": "Denim Blue"},
    "Green": {"hex": "#284C3B", "bestfitName": "Forest Green"},
    "Purple": {"hex": "#C89BE8", "bestfitName": "Lavender"},
}

# Raw shade -> canonical class mapping (original raw_shade preserved in metadata)
RAW_TO_CANONICAL_COLOR: Dict[str, str] = {
    "black": "Black",
    "white": "White",
    "off white": "White",
    "off-white": "White",
    "grey": "Grey",
    "gray": "Grey",
    "grey melange": "Grey",
    "charcoal": "Grey",
    "silver": "Grey",
    "slate grey": "Grey",
    "steel": "Grey",
    "red": "Red",
    "maroon": "Maroon",
    "burgundy": "Maroon",
    "wine": "Maroon",
    "pink": "Pink",
    "rose": "Pink",
    "magenta": "Pink",
    "blush pink": "Pink",
    "orange": "Orange",
    "peach": "Orange",
    "coral": "Orange",
    "rust": "Orange",
    "terracotta": "Orange",
    "yellow": "Yellow",
    "mustard": "Yellow",
    "gold": "Yellow",
    "beige": "Beige",
    "cream": "Beige",
    "khaki": "Beige",
    "skin": "Beige",
    "tan": "Beige",
    "nude": "Beige",
    "taupe": "Beige",
    "brown": "Brown",
    "coffee brown": "Brown",
    "mushroom brown": "Brown",
    "camel": "Brown",
    "bronze": "Brown",
    "copper": "Brown",
    "blue": "Blue",
    "navy blue": "Blue",
    "turquoise blue": "Blue",
    "teal": "Blue",
    "sky blue": "Blue",
    "light blue": "Blue",
    "midnight navy": "Blue",
    "denim blue": "Blue",
    "green": "Green",
    "olive": "Green",
    "sea green": "Green",
    "lime green": "Green",
    "forest green": "Green",
    "fluorescent green": "Green",
    "purple": "Purple",
    "lavender": "Purple",
    "mauve": "Purple",
}
