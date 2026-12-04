"""Configuration, Fashion-MNIST taxonomy mapping, and BestFit pairing compatibility matrix."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PACKAGE_ROOT / "models"
REPORTS_DIR = PACKAGE_ROOT / "reports"
CACHE_DIR = Path(os.environ.get("BESTFIT_FASHION_MNIST_DIR", "/tmp/bestfit_fashion_mnist"))

IMG_ROWS = 28
IMG_COLS = 28
NUM_CLASSES = 10
RANDOM_STATE = 42

# Official Fashion-MNIST 10 classes from cnn-with-tensorflow-keras-for-fashion-mnist
FASHION_MNIST_CLASSES: List[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot",
]

# Maps each Fashion-MNIST CNN class to BestFit's controlled wardrobe taxonomy & outfit role
CLASS_TO_BESTFIT: Dict[str, Dict[str, str]] = {
    "T-shirt/top": {"category": "T-shirts", "role": "top", "formality": "Casual"},
    "Trouser": {"category": "Trousers", "role": "bottom", "formality": "Smart Casual"},
    "Pullover": {"category": "Sweaters", "role": "top", "formality": "Smart Casual"},
    "Dress": {"category": "Dresses", "role": "dress", "formality": "Smart Casual"},
    "Coat": {"category": "Jackets", "role": "outerwear", "formality": "Smart Casual"},
    "Sandal": {"category": "Shoes", "role": "shoes", "formality": "Casual"},
    "Shirt": {"category": "Shirts", "role": "top", "formality": "Business"},
    "Sneaker": {"category": "Shoes", "role": "shoes", "formality": "Casual"},
    "Bag": {"category": "Accessories", "role": "accessory", "formality": "Smart Casual"},
    "Ankle Boot": {"category": "Shoes", "role": "shoes", "formality": "Smart Casual"},
}

BESTFIT_CATEGORY_TO_FASHION_CLASS: Dict[str, str] = {
    "T-shirts": "T-shirt/top",
    "Shirts": "Shirt",
    "Sweaters": "Pullover",
    "Trousers": "Trouser",
    "Jeans": "Trouser",
    "Dresses": "Dress",
    "Jackets": "Coat",
    "Hoodies": "Pullover",
    "Shoes": "Sneaker",
    "Accessories": "Bag",
    "Other": "Shirt",
}

# Cross-class BestFit compatibility affinity scores (0..1) used by the CNN outfit suggester
PAIRING_AFFINITY_MATRIX: Dict[str, Dict[str, float]] = {
    "T-shirt/top": {
        "Trouser": 0.92,
        "Coat": 0.88,
        "Sneaker": 0.96,
        "Sandal": 0.82,
        "Ankle Boot": 0.78,
        "Bag": 0.84,
    },
    "Shirt": {
        "Trouser": 0.96,
        "Coat": 0.94,
        "Ankle Boot": 0.90,
        "Sneaker": 0.79,
        "Sandal": 0.42,
        "Bag": 0.88,
    },
    "Pullover": {
        "Trouser": 0.94,
        "Coat": 0.89,
        "Ankle Boot": 0.92,
        "Sneaker": 0.84,
        "Sandal": 0.30,
        "Bag": 0.85,
    },
    "Dress": {
        "Coat": 0.88,
        "Sandal": 0.90,
        "Ankle Boot": 0.89,
        "Sneaker": 0.74,
        "Bag": 0.92,
    },
    "Coat": {
        "Shirt": 0.94,
        "Pullover": 0.89,
        "T-shirt/top": 0.88,
        "Trouser": 0.94,
        "Dress": 0.88,
        "Ankle Boot": 0.94,
        "Sneaker": 0.82,
        "Sandal": 0.25,
    },
    "Trouser": {
        "Shirt": 0.96,
        "T-shirt/top": 0.92,
        "Pullover": 0.94,
        "Coat": 0.94,
        "Sneaker": 0.90,
        "Ankle Boot": 0.92,
        "Sandal": 0.65,
    },
    "Sneaker": {
        "T-shirt/top": 0.96,
        "Trouser": 0.90,
        "Pullover": 0.84,
        "Shirt": 0.79,
        "Coat": 0.82,
        "Dress": 0.74,
    },
    "Ankle Boot": {
        "Shirt": 0.90,
        "Pullover": 0.92,
        "Trouser": 0.92,
        "Coat": 0.94,
        "Dress": 0.89,
        "T-shirt/top": 0.78,
    },
    "Sandal": {
        "Dress": 0.90,
        "T-shirt/top": 0.82,
        "Trouser": 0.65,
        "Shirt": 0.42,
        "Coat": 0.25,
        "Pullover": 0.30,
    },
    "Bag": {
        "Shirt": 0.88,
        "Dress": 0.92,
        "Coat": 0.86,
        "Trouser": 0.85,
        "T-shirt/top": 0.84,
    },
}
