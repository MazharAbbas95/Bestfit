"""Local Supervised Garment Category Fallback (from Kaggle fashion-product-images-small) for offline/no-Gemini mode."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from skimage.feature import hog

from ..color_model.config import ML_ROOT, RAW_COLOR_DIR, KAGGLE_COLOR_ARCHIVE
from ..opencv_engine.pipeline import process_garment_image
from ..expression_model.face_detection import detect_and_normalize_face

CATEGORY_MODEL_PATH = ML_ROOT / "models" / "garment_category_fallback.joblib"

ARTICLE_TO_BESTFIT_CATEGORY: Dict[str, str] = {
    "Shirts": "Shirts",
    "Kurtas": "Shirts",
    "Tshirts": "T-shirts",
    "Tops": "T-shirts",
    "Tunics": "T-shirts",
    "Trousers": "Trousers",
    "Shorts": "Trousers",
    "Jeans": "Jeans",
    "Dresses": "Dresses",
    "Jackets": "Jackets",
    "Blazers": "Jackets",
    "Sweaters": "Sweaters",
    "Sweatshirts": "Hoodies",
    "Casual Shoes": "Shoes",
    "Formal Shoes": "Shoes",
    "Sports Shoes": "Shoes",
    "Heels": "Shoes",
    "Flats": "Shoes",
    "Sandals": "Shoes",
    "Flip Flops": "Shoes",
    "Watches": "Accessories",
    "Handbags": "Accessories",
    "Belts": "Accessories",
    "Sunglasses": "Accessories",
    "Backpacks": "Accessories",
    "Wallets": "Accessories",
}

SHOE_ARTICLE_TYPES = frozenset(
    article_type
    for article_type, category in ARTICLE_TO_BESTFIT_CATEGORY.items()
    if category == "Shoes"
)
SHOE_DETECTOR_THRESHOLD = 0.6

CATEGORY_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "Shirts": {"formality": "Smart Casual", "washAfterWears": 1, "seasons": ["All-Season"]},
    "T-shirts": {"formality": "Casual", "washAfterWears": 1, "seasons": ["Spring", "Summer"]},
    "Trousers": {"formality": "Business", "washAfterWears": 2, "seasons": ["All-Season"]},
    "Jeans": {"formality": "Casual", "washAfterWears": 4, "seasons": ["All-Season"]},
    "Dresses": {"formality": "Smart Casual", "washAfterWears": 1, "seasons": ["Spring", "Summer"]},
    "Jackets": {"formality": "Smart Casual", "washAfterWears": 6, "seasons": ["Autumn", "Winter"]},
    "Hoodies": {"formality": "Casual", "washAfterWears": 3, "seasons": ["Autumn", "Winter"]},
    "Sweaters": {"formality": "Smart Casual", "washAfterWears": 3, "seasons": ["Autumn", "Winter"]},
    "Shoes": {"formality": "Smart Casual", "washAfterWears": 0, "seasons": ["All-Season"]},
    "Accessories": {"formality": "Smart Casual", "washAfterWears": 0, "seasons": ["All-Season"]},
    "Other": {"formality": "Smart Casual", "washAfterWears": 2, "seasons": ["All-Season"]},
}

PROMINENT_FACE_AREA_RATIO = 0.08


def _guard_face_confounded_category(
    category: str,
    confidence: float,
    face_area_ratio: float,
) -> Tuple[str, float, Optional[str]]:
    if face_area_ratio >= PROMINENT_FACE_AREA_RATIO and category in {"Shoes", "Accessories"}:
        return (
            "Other",
            min(confidence, 0.2),
            "A prominent face was found in the crop, but the model classified it as footwear or an accessory. Re-crop the garment or confirm its category before saving.",
        )
    return category, confidence, None


def _apply_shoe_detector(
    category: str,
    confidence: float,
    shoe_confidence: float,
    threshold: float = SHOE_DETECTOR_THRESHOLD,
) -> Tuple[str, float]:
    if category != "Shoes" and shoe_confidence >= threshold:
        return "Shoes", round(shoe_confidence, 3)
    return category, confidence


def _tight_catalog_crop(rgb: np.ndarray) -> np.ndarray:
    """Strip bright studio margins on Kaggle catalog photos so aspect & scale match OpenCV cropped_rgb."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fg = gray < 240
    ys, xs = np.where(fg)
    if len(ys) < 20 or len(xs) < 20:
        return rgb
    h, w = rgb.shape[:2]
    y1 = max(0, int(ys.min()) - 2)
    y2 = min(h, int(ys.max()) + 3)
    x1 = max(0, int(xs.min()) - 2)
    x2 = min(w, int(xs.max()) + 3)
    if (y2 - y1) < 12 or (x2 - x1) < 12:
        return rgb
    return rgb[y1:y2, x1:x2]


def _compose_kaggle_shoe_pair(
    shoe1: np.ndarray,
    shoe2: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a realistic staggered or side-by-side pair from two real Kaggle shoe crops."""
    s1 = cv2.resize(shoe1, (70, 54), interpolation=cv2.INTER_AREA)
    s2 = cv2.resize(cv2.flip(shoe2, 1), (70, 54), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        s1 = np.rot90(s1, k=1 if rng.random() < 0.5 else 3)
        s2 = np.rot90(s2, k=1 if rng.random() < 0.5 else 3)
    h1, w1 = s1.shape[:2]
    h2, w2 = s2.shape[:2]
    canvas = np.full((max(150, h1 + h2 + 24), max(110, w1 + w2 - 12), 3), 255, dtype=np.uint8)
    ch, cw = canvas.shape[:2]
    # Place upper-left shoe and staggered lower-right shoe cleanly without overlap
    y1, x1 = 6, 6
    y2 = min(ch - h2 - 4, h1 + 6)
    x2 = min(cw - w2 - 4, max(x1 + 12, cw - w2 - 6))
    canvas[y1 : y1 + h1, x1 : x1 + w1] = s1
    canvas[y2 : y2 + h2, x2 : x2 + w2] = s2
    return _tight_catalog_crop(canvas)


def extract_category_features(
    rgb: np.ndarray,
    fg_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract scale/aspect-aware HOG + spatial edge + paired-silhouette topology features."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    hog_vec = hog(
        resized.astype(np.float32) / 255.0,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    edges = cv2.Canny(resized, 40, 120).astype(np.float32) / 255.0
    grid_stats: List[float] = []
    for r in range(4):
        for c in range(3):
            patch = edges[r * 16 : (r + 1) * 16, c * 21 : (c + 1) * 21]
            grid_stats.append(float(patch.mean()))

    if fg_mask is not None and fg_mask.shape[:2] == rgb.shape[:2]:
        fg_u8 = (fg_mask > 0).astype(np.uint8) * 255
        fg_small = cv2.resize(fg_u8, (64, 64), interpolation=cv2.INTER_NEAREST) > 0
    else:
        fg_small = resized < 240

    fg = fg_small.astype(np.float32)
    fg_flip = np.fliplr(fg)
    sym = float(1.0 - np.abs(fg - fg_flip).mean())
    top_mass = float(fg[:32, :].mean())
    bot_mass = float(fg[32:, :].mean())
    top_center_fill = float(fg[:18, 20:44].mean())
    bot_center_gap = float(1.0 - fg[40:, 24:40].mean())

    # Connected component island count distinguishes paired shoes (2 islands) from single garments (1 island)
    fg_bin = fg_small.astype(np.uint8)
    n_lbl, _, comp_stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    total_fg = max(1, int(fg_bin.sum()))
    n_major_islands = 0
    for lbl in range(1, n_lbl):
        if int(comp_stats[lbl, cv2.CC_STAT_AREA]) >= max(24, int(0.14 * total_fg)):
            n_major_islands += 1

    diag_tl = float(fg[:32, :32].mean())
    diag_tr = float(fg[:32, 32:].mean())
    diag_bl = float(fg[32:, :32].mean())
    diag_br = float(fg[32:, 32:].mean())
    diag_stagger = abs((diag_tl + diag_br) - (diag_tr + diag_bl))

    h, w = rgb.shape[:2]
    aspect = float(w / max(1.0, float(h)))
    grid_stats.extend(
        [
            aspect,
            float(np.log1p(aspect)),
            sym,
            top_mass,
            bot_mass,
            top_center_fill,
            bot_center_gap,
            float(n_major_islands),
            float(diag_stagger),
        ]
    )
    return np.concatenate([hog_vec, np.asarray(grid_stats, dtype=np.float32)])


def _train_shoe_detector(archive_path: Path) -> Tuple[Pipeline, float, float]:
    """Train a balanced shoe-vs-other detector with shoe-type-stratified examples."""
    by_label: Dict[str, List[str]] = defaultdict(list)
    with zipfile.ZipFile(archive_path, "r") as zf:
        names = set(zf.namelist())
        styles_member = sorted([name for name in names if name.endswith("styles.csv")], key=len)[0]
        prefix = styles_member[: -len("styles.csv")]
        with zf.open(styles_member) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            for row in reader:
                article_type = (row.get("articleType") or "").strip()
                category = ARTICLE_TO_BESTFIT_CATEGORY.get(article_type)
                item_id = (row.get("id") or "").strip()
                if not category or not item_id:
                    continue
                label = article_type if article_type in SHOE_ARTICLE_TYPES else category
                member = f"{prefix}images/{item_id}.jpg"
                if member in names:
                    by_label[label].append(member)

        rng = np.random.default_rng(42)
        features: List[np.ndarray] = []
        targets: List[int] = []
        for label, members in sorted(by_label.items()):
            rng.shuffle(members)
            sample_limit = 240 if label in SHOE_ARTICLE_TYPES else 100
            target = int(label in SHOE_ARTICLE_TYPES)
            loaded = 0
            for member in members:
                if loaded >= sample_limit:
                    break
                try:
                    with Image.open(io.BytesIO(zf.read(member))) as im:
                        rgb = _tight_catalog_crop(np.asarray(im.convert("RGB"), dtype=np.uint8))
                    features.append(extract_category_features(rgb))
                    targets.append(target)
                    loaded += 1
                except Exception:
                    continue

    X = np.vstack(features).astype(np.float32)
    y = np.asarray(targets)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=120,
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    detector.fit(X_train, y_train)
    shoe_probs = detector.predict_proba(X_test)[:, 1]
    shoe_preds = (shoe_probs >= SHOE_DETECTOR_THRESHOLD).astype(int)
    precision = round(float(precision_score(y_test, shoe_preds, zero_division=0)), 4)
    recall = round(float(recall_score(y_test, shoe_preds, zero_division=0)), 4)
    return detector, precision, recall


def train_local_category_fallback(max_per_class: int = 900) -> Dict[str, Any]:
    """Train local category classifier directly from Kaggle fashion-product-images-small.zip."""
    archive_path = RAW_COLOR_DIR / KAGGLE_COLOR_ARCHIVE
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    rng = np.random.default_rng(42)
    by_cat: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    with zipfile.ZipFile(archive_path, "r") as zf:
        names = zf.namelist()
        styles_member = sorted([n for n in names if n.endswith("styles.csv")], key=len)[0]
        prefix = styles_member[: -len("styles.csv")]
        with zf.open(styles_member) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            for row in reader:
                at = (row.get("articleType") or "").strip()
                cat = ARTICLE_TO_BESTFIT_CATEGORY.get(at)
                if not cat:
                    continue
                item_id = (row.get("id") or "").strip()
                if item_id:
                    by_cat[cat].append((item_id, f"{prefix}images/{item_id}.jpg"))

        name_set = set(names)
        X_list: List[np.ndarray] = []
        y_list: List[str] = []

        for cat, items in sorted(by_cat.items()):
            rng.shuffle(items)
            kept = 0
            shoe_pool: List[np.ndarray] = []
            for _, member in items:
                if kept >= max_per_class:
                    break
                if member not in name_set:
                    continue
                try:
                    raw = zf.read(member)
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = _tight_catalog_crop(np.asarray(im.convert("RGB"), dtype=np.uint8))
                    if cat == "Shoes" and len(shoe_pool) < 420:
                        shoe_pool.append(rgb)
                    X_list.append(extract_category_features(rgb))
                    y_list.append(cat)
                    kept += 1
                except Exception:
                    continue
            if cat == "Shoes" and len(shoe_pool) >= 20:
                n_pairs = min(380, len(shoe_pool))
                for pi in range(n_pairs):
                    s1 = shoe_pool[pi]
                    s2 = shoe_pool[(pi + 17) % len(shoe_pool)]
                    pair_rgb = _compose_kaggle_shoe_pair(s1, s2, rng)
                    X_list.append(extract_category_features(pair_rgb))
                    y_list.append("Shoes")
                    kept += 1
            print(f"[Category Fallback] Loaded {kept} samples for {cat}", flush=True)

    X = np.vstack(X_list).astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(y_list)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.18, stratify=y, random_state=42)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=180,
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    acc = round(float(accuracy_score(y_te, preds)), 4)
    macro_f1 = round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4)
    shoe_detector, shoe_precision, shoe_recall = _train_shoe_detector(archive_path)

    CATEGORY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "label_encoder": le,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "shoe_detector": shoe_detector,
            "shoe_detector_threshold": SHOE_DETECTOR_THRESHOLD,
            "shoe_detector_precision": shoe_precision,
            "shoe_detector_recall": shoe_recall,
        },
        CATEGORY_MODEL_PATH,
    )
    print(f"[Category Fallback] Saved {CATEGORY_MODEL_PATH.name} | Test Acc={acc:.4f}, Macro-F1={macro_f1:.4f}")
    print(
        f"[Category Fallback] Shoe detector | Test Precision={shoe_precision:.4f}, "
        f"Recall={shoe_recall:.4f} at threshold={SHOE_DETECTOR_THRESHOLD:.2f}"
    )
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "shoe_detector_precision": shoe_precision,
        "shoe_detector_recall": shoe_recall,
        "classes": list(le.classes_),
    }


class LocalCategoryPredictor:
    def __init__(self, model_path: Path = CATEGORY_MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline = None
        self.label_encoder = None
        self.shoe_detector = None
        self.shoe_detector_enabled = False
        self.shoe_detector_threshold = SHOE_DETECTOR_THRESHOLD
        self.loaded = False
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            self.loaded = False
            return
        bundle = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.label_encoder = bundle["label_encoder"]
        self.shoe_detector = bundle.get("shoe_detector")
        self.shoe_detector_threshold = float(
            bundle.get("shoe_detector_threshold", SHOE_DETECTOR_THRESHOLD)
        )
        self.shoe_detector_enabled = (
            self.shoe_detector is not None
            and float(bundle.get("shoe_detector_precision", 0.0)) >= 0.95
            and float(bundle.get("shoe_detector_recall", 0.0)) >= 0.90
        )
        self.loaded = True

    def predict_attributes(
        self,
        raw_bytes: Optional[bytes] = None,
        data_url: Optional[str] = None,
        crop_box: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        if not self.loaded:
            self.load()
        cv_res = process_garment_image(
            raw_bytes=raw_bytes,
            image_data_url=data_url,
            crop_box=crop_box,
            source_type="upload",
        )
        source_rgb = cv_res["source_rgb"]
        cropped_rgb = cv_res["cropped_rgb"]
        cropped_mask = cv_res["cropped_mask"]
        pstat = cv_res["geometry"]["pattern_statistics"]
        is_multi = cv_res["color_regions"]["is_multicolor_region"]
        face_result = detect_and_normalize_face(cropped_rgb)
        face_area_ratio = 0.0
        if face_result.face_detected and face_result.face_box:
            _, _, face_width, face_height = face_result.face_box
            face_area_ratio = (face_width * face_height) / float(cropped_rgb.shape[0] * cropped_rgb.shape[1])

        # Conservative pattern detection from OpenCV statistics
        if not is_multi and pstat["edge_density"] < 0.30 and pstat["luminance_std"] < 32.0:
            pattern = "Solid"
            pattern_conf = 0.70
        else:
            pattern = "Unknown"
            pattern_conf = 0.25

        if self.loaded and self.pipeline is not None and self.label_encoder is not None:
            fg_mask = cropped_mask if cv_res["segmentation"].get("status") != "failed" else None
            vec_crop = extract_category_features(cropped_rgb, fg_mask=fg_mask).reshape(1, -1)
            probs = np.asarray(self.pipeline.predict_proba(vec_crop)[0], dtype=float)
            fg_ratio = float(cv_res["segmentation"].get("foreground_ratio", 0.0))
            soft_masked = None
            if fg_mask is not None and fg_ratio >= 0.12:
                alpha = cv2.GaussianBlur((cropped_mask > 0).astype(np.float32), (9, 9), 0)[:, :, None]
                soft_masked = np.clip(
                    cropped_rgb.astype(np.float32) * alpha + 255.0 * (1.0 - alpha), 0, 255
                ).astype(np.uint8)
                vec_masked = extract_category_features(soft_masked, fg_mask=fg_mask).reshape(1, -1)
                probs_masked = np.asarray(self.pipeline.predict_proba(vec_masked)[0], dtype=float)
                probs = 0.35 * probs + 0.65 * probs_masked
            top_idx = int(np.argmax(probs))
            cat = str(self.label_encoder.classes_[top_idx])
            cat_conf = round(float(probs[top_idx]), 3)
            if self.shoe_detector_enabled:
                shoe_views = [
                    extract_category_features(source_rgb),
                    extract_category_features(cropped_rgb),
                ]
                if soft_masked is not None:
                    shoe_views.append(extract_category_features(soft_masked, fg_mask=fg_mask))
                shoe_conf = max(
                    float(self.shoe_detector.predict_proba(view.reshape(1, -1))[0, 1])
                    for view in shoe_views
                )
                cat, cat_conf = _apply_shoe_detector(
                    cat,
                    cat_conf,
                    shoe_conf,
                    self.shoe_detector_threshold,
                )
        else:
            cat = "Other"
            cat_conf = 0.2

        cat, cat_conf, category_review_notice = _guard_face_confounded_category(
            cat,
            cat_conf,
            face_area_ratio,
        )
        defaults = CATEGORY_DEFAULTS.get(cat, CATEGORY_DEFAULTS["Other"])
        return {
            "category": cat,
            "category_confidence": cat_conf,
            "pattern": pattern,
            "pattern_confidence": pattern_conf,
            "formality": defaults["formality"],
            "seasons": defaults["seasons"],
            "washAfterWears": defaults["washAfterWears"],
            "geometry_summary": f"Aspect ratio {cv_res['geometry']['aspect_ratio']}, FG {int(round(cv_res['segmentation']['foreground_ratio']*100))}%",
            "review_notice": category_review_notice
            or "Offline model only predicts broad category and limited pattern cues. Fabric type and weight require manual confirmation; wash frequency is a category default.",
        }


if __name__ == "__main__":
    train_local_category_fallback()
