import os
from pathlib import Path
from typing import Dict, List

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PACKAGE_ROOT / "datasets"
# Raw archive & 44k extracted JPEGs default to /tmp cache when workspace sync is active unless overridden
_DEFAULT_CACHE = Path(os.environ.get("BESTFIT_DATASET_CACHE_DIR", "/tmp/bestfit_ml_datasets"))
RAW_DIR = _DEFAULT_CACHE / "raw"
EXTRACTED_DIR = _DEFAULT_CACHE / "extracted"
CLEANED_DIR = DATASETS_DIR / "cleaned"
PROCESSED_DIR = DATASETS_DIR / "processed"
MODELS_DIR = PACKAGE_ROOT / "models"
VERSIONS_DIR = MODELS_DIR / "versions"
REPORTS_DIR = PACKAGE_ROOT / "reports"

RANDOM_SEED = 42
TARGET_IMAGE_SIZE = 224
MIN_IMAGE_DIM = 48
MAX_ASPECT_RATIO = 4.0

# Kaggle source configuration (credentials read strictly from env or ~/.kaggle/kaggle.json)
KAGGLE_DATASET_SLUG = "paramaggarwal/fashion-product-images-small"
KAGGLE_ARCHIVE_NAME = "fashion-product-images-small.zip"

# Upper-body articleType allowlist in Fashion Product Images styles.csv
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

# Controlled color taxonomy compatible with BestFit's wardrobe palette & UI
# Maps raw Kaggle `baseColour` strings into clean canonical ML color classes while preserving `raw_shade`.
CANONICAL_COLORS: List[str] = [
    "Black",
    "Blue",
    "White",
    "Grey",
    "Red",
    "Green",
    "Beige",
    "Brown",
    "Pink",
    "Yellow",
    "Purple",
    "Orange",
]

# Representative display HEX + BestFit 18-palette mapping for canonical ML classes
CANONICAL_COLOR_META: Dict[str, Dict[str, str]] = {
    "Black": {"hex": "#141418", "bestfitName": "Black"},
    "Blue": {"hex": "#395C8A", "bestfitName": "Denim Blue"},
    "White": {"hex": "#F7F7FA", "bestfitName": "White"},
    "Grey": {"hex": "#6E7485", "bestfitName": "Slate Grey"},
    "Red": {"hex": "#8B2635", "bestfitName": "Burgundy"},
    "Green": {"hex": "#284C3B", "bestfitName": "Forest Green"},
    "Beige": {"hex": "#D4C2A8", "bestfitName": "Beige"},
    "Brown": {"hex": "#6B4631", "bestfitName": "Brown"},
    "Pink": {"hex": "#E3B4C2", "bestfitName": "Blush Pink"},
    "Yellow": {"hex": "#C89B3C", "bestfitName": "Mustard"},
    "Purple": {"hex": "#C89BE8", "bestfitName": "Lavender"},
    "Orange": {"hex": "#B85A3F", "bestfitName": "Terracotta"},
}

# Documented label normalization rules:
# - Navy Blue / Turquoise Blue / Teal -> Blue (raw_shade preserved)
# - Maroon / Burgundy -> Red; Magenta / Rose -> Pink
# - Off White -> White; Cream -> Beige
# - Charcoal / Silver / Steel -> Grey (Charcoal mapped to Grey so Black stays jet-black/near-black)
# - Olive -> Green; Khaki / Skin / Tan / Taupe -> Beige; Coffee Brown -> Brown
# - Peach / Coral / Rust -> Orange; Mustard / Gold -> Yellow; Lavender / Mauve -> Purple
# - Ambiguous "Multi" / "NA" or rare < threshold labels are quarantined.
RAW_TO_CANONICAL_COLOR: Dict[str, str] = {
    "black": "Black",
    "blue": "Blue",
    "navy blue": "Blue",
    "turquoise blue": "Blue",
    "teal": "Blue",
    "sky blue": "Blue",
    "light blue": "Blue",
    "midnight navy": "Blue",
    "denim blue": "Blue",
    "white": "White",
    "off white": "White",
    "grey": "Grey",
    "gray": "Grey",
    "grey melange": "Grey",
    "charcoal": "Grey",
    "silver": "Grey",
    "slate grey": "Grey",
    "steel": "Grey",
    "red": "Red",
    "maroon": "Red",
    "burgundy": "Red",
    "rust": "Orange",
    "orange": "Orange",
    "peach": "Orange",
    "coral": "Orange",
    "terracotta": "Orange",
    "green": "Green",
    "olive": "Green",
    "sea green": "Green",
    "lime green": "Green",
    "forest green": "Green",
    "fluorescent green": "Green",
    "beige": "Beige",
    "cream": "Beige",
    "khaki": "Beige",
    "skin": "Beige",
    "tan": "Beige",
    "nude": "Beige",
    "taupe": "Beige",
    "mushroom brown": "Brown",
    "brown": "Brown",
    "coffee brown": "Brown",
    "camel": "Brown",
    "bronze": "Brown",
    "copper": "Brown",
    "pink": "Pink",
    "rose": "Pink",
    "magenta": "Pink",
    "blush pink": "Pink",
    "yellow": "Yellow",
    "mustard": "Yellow",
    "gold": "Yellow",
    "purple": "Purple",
    "lavender": "Purple",
    "mauve": "Purple",
}

CONFIDENCE_REVIEW_THRESHOLD = 0.55
MINIMUM_SAMPLES_PER_CLASS = 30
