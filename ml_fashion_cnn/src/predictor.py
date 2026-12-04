"""Runtime Fashion-MNIST CNN Garment Predictor & BestFit Outfit Suggester."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import (
    BESTFIT_CATEGORY_TO_FASHION_CLASS,
    CLASS_TO_BESTFIT,
    FASHION_MNIST_CLASSES,
    MODELS_DIR,
    PAIRING_AFFINITY_MATRIX,
)
from .preprocessing import rgb_to_fashion_mnist_tensor


def _hex_to_hsl(hex_code: str) -> Tuple[int, int, int]:
    clean = str(hex_code or "#6E7485").lstrip("#").strip()
    if len(clean) == 3:
        clean = "".join(c * 2 for c in clean)
    clean = clean.ljust(6, "0")[:6]
    try:
        r = int(clean[0:2], 16) / 255.0
        g = int(clean[2:4], 16) / 255.0
        b = int(clean[4:6], 16) / 255.0
    except ValueError:
        return 0, 0, 50

    mx, mn = max(r, g, b), min(r, g, b)
    l = (mx + mn) / 2.0
    if mx == mn:
        return 0, 0, int(round(l * 100))
    d = mx - mn
    s = d / (2.0 - mx - mn) if l > 0.5 else d / (mx + mn)
    if mx == r:
        h = (g - b) / d + (6.0 if g < b else 0.0)
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return int(round((h / 6.0) * 360)), int(round(s * 100)), int(round(l * 100))


def _is_neutral(hsl: Tuple[int, int, int]) -> bool:
    _, s, l = hsl
    return s <= 18 or l <= 14 or l >= 92


def _score_color_harmony_25(hexes: List[str]) -> Tuple[int, str]:
    if len(hexes) < 2:
        return 19, "Single Anchor"
    hsls = [_hex_to_hsl(h) for h in hexes]
    l_spread = max(c[2] for c in hsls) - min(c[2] for c in hsls)
    chromatic = [c for c in hsls if not _is_neutral(c)]
    if not chromatic:
        if l_spread >= 25:
            return 24, "Neutral Contrast"
        return (19, "Low-Contrast Neutral") if l_spread < 10 else (21, "Tonal Neutral")
    if len(chromatic) == 1:
        return (24 if l_spread >= 18 else 22), "Neutral + Accent"

    h1, h2 = chromatic[0][0], chromatic[1][0]
    diff = min(abs(h1 - h2), 360 - abs(h1 - h2))
    if diff <= 18:
        return 23, "Monochromatic"
    if diff <= 50:
        return 22, "Analogous"
    if 150 <= diff <= 180:
        return 23, "Complementary"
    if 105 <= diff < 150:
        return 19, "Triadic Balance"
    return 15, "Contrasting Mix"


FORMALITY_RANK: Dict[str, int] = {
    "Athletic": 0,
    "Casual": 1,
    "Smart Casual": 2,
    "Business": 3,
    "Formal": 4,
}


def _dress_code_compatible(garment: Dict[str, Any], dress_code: str) -> bool:
    formality = str(garment.get("formality") or "Smart Casual")
    if dress_code == "Formal" and formality in {"Athletic", "Casual"}:
        return False
    if dress_code == "Business" and formality == "Athletic":
        return False
    if dress_code == "Athletic" and formality in {"Formal", "Business"}:
        return False
    return True


def _resolve_fashion_class(garment: Dict[str, Any]) -> str:
    explicit = garment.get("cnnClass")
    if isinstance(explicit, str) and explicit in PAIRING_AFFINITY_MATRIX:
        return explicit
    cat = str(garment.get("category") or "Other")
    sub = str(garment.get("subcategory") or "").lower()
    if cat == "Shoes":
        if any(k in sub for k in ["boot", "chelsea", "ankle"]):
            return "Ankle Boot"
        if any(k in sub for k in ["sandal", "slide", "flip"]):
            return "Sandal"
        return "Sneaker"
    return BESTFIT_CATEGORY_TO_FASHION_CLASS.get(cat, "Shirt")


def _get_role(garment: Dict[str, Any]) -> str:
    cat = str(garment.get("category") or "Other")
    if cat in {"Shirts", "T-shirts", "Sweaters"}:
        return "top"
    if cat in {"Trousers", "Jeans"}:
        return "bottom"
    if cat in {"Jackets", "Hoodies"}:
        return "outerwear"
    if cat == "Shoes":
        return "shoes"
    if cat == "Dresses":
        return "dress"
    return "accessory"


class FashionCnnBestFitPredictor:
    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else MODELS_DIR
        self.model: Optional[keras.Model] = None
        self.embedding_model: Optional[keras.Model] = None
        self.metadata: Dict[str, Any] = {}
        self.loaded = False
        self.load()

    def load(self) -> None:
        model_path = self.model_dir / "fashion_mnist_cnn.keras"
        if not model_path.exists():
            self.loaded = False
            return
        self.model = keras.models.load_model(model_path)
        try:
            emb_layer = self.model.get_layer("style_embedding").output
            out_layer = self.model.get_layer("class_probs").output
            self.embedding_model = keras.Model(inputs=self.model.inputs, outputs=[out_layer, emb_layer])
        except Exception:
            self.embedding_model = None

        meta_path = self.model_dir / "cnn_metadata.json"
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.loaded = True

    def predict_rgb(self, rgb: np.ndarray) -> Dict[str, Any]:
        if not self.loaded or self.model is None:
            raise RuntimeError("Trained Fashion-MNIST CNN model is not loaded.")

        t0 = time.perf_counter()
        tensor = rgb_to_fashion_mnist_tensor(rgb)

        if self.embedding_model is not None:
            probs_arr, emb_arr = self.embedding_model.predict(tensor, verbose=0)
            probs = np.asarray(probs_arr[0], dtype=float)
            emb = np.asarray(emb_arr[0], dtype=float)
        else:
            probs = np.asarray(self.model.predict(tensor, verbose=0)[0], dtype=float)
            emb = np.zeros(128, dtype=float)

        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm

        ranked = sorted(
            zip(FASHION_MNIST_CLASSES, probs.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        top_class, top_prob = ranked[0]
        mapped = CLASS_TO_BESTFIT[top_class]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "predictedClass": top_class,
            "confidence": round(float(top_prob), 4),
            "bestfitMapping": {
                "category": mapped["category"],
                "role": mapped["role"],
                "formality": mapped["formality"],
            },
            "top3Predictions": [
                {
                    "className": cls_name,
                    "confidence": round(float(prob), 4),
                    "bestfitCategory": CLASS_TO_BESTFIT[cls_name]["category"],
                }
                for cls_name, prob in ranked[:3]
            ],
            "classProbabilities": {k: round(float(v), 4) for k, v in ranked},
            "styleEmbedding": [round(float(x), 5) for x in emb.tolist()],
            "model": self.metadata.get("model_version", "bestfit-fashion-cnn-v1"),
            "latencyMs": latency_ms,
        }

    def suggest_bestfit(
        self,
        garments: List[Dict[str, Any]],
        occasion: str = "Smart Casual",
        dress_code: str = "Smart Casual",
        mood: str = "Confident & Bold",
        weather: Optional[Dict[str, Any]] = None,
        anchor_garment_id: Optional[str] = None,
        anchor_prediction: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        available = [g for g in garments if g.get("status", "available") == "available"]
        compatible = [g for g in available if _dress_code_compatible(g, dress_code)]
        if not compatible:
            compatible = available

        # Inject live CNN class if anchor garment or anchor prediction exists
        if anchor_garment_id and anchor_prediction:
            for g in compatible:
                if g.get("id") == anchor_garment_id:
                    g = dict(g)

        tops = [g for g in compatible if _get_role(g) == "top"]
        bottoms = [g for g in compatible if _get_role(g) == "bottom"]
        outerwear = [g for g in compatible if _get_role(g) == "outerwear"]
        shoes = [g for g in compatible if _get_role(g) == "shoes"]
        dresses = [g for g in compatible if _get_role(g) == "dress"]

        # If an image anchor prediction was supplied for a new garment not yet saved
        synthetic_anchor: Optional[Dict[str, Any]] = None
        if anchor_prediction and not anchor_garment_id:
            mapped = anchor_prediction.get("bestfitMapping") or CLASS_TO_BESTFIT.get(
                anchor_prediction.get("predictedClass", "Shirt"),
                {"category": "Shirts", "role": "top", "formality": "Smart Casual"},
            )
            synthetic_anchor = {
                "id": "__uploaded_anchor__",
                "name": f"Uploaded {anchor_prediction.get('predictedClass', 'Garment')}",
                "category": mapped["category"],
                "primaryColor": anchor_prediction.get("primaryColor", "Slate Grey"),
                "primaryColorHex": anchor_prediction.get("primaryColorHex", "#6E7485"),
                "formality": mapped["formality"],
                "cnnClass": anchor_prediction.get("predictedClass"),
                "cnnConfidence": anchor_prediction.get("confidence", 0.85),
                "fabricWeight": "medium",
            }
            role = _get_role(synthetic_anchor)
            if role == "top":
                tops = [synthetic_anchor, *tops]
            elif role == "bottom":
                bottoms = [synthetic_anchor, *bottoms]
            elif role == "outerwear":
                outerwear = [synthetic_anchor, *outerwear]
            elif role == "shoes":
                shoes = [synthetic_anchor, *shoes]
            elif role == "dress":
                dresses = [synthetic_anchor, *dresses]

        anchor_target_id = anchor_garment_id or (synthetic_anchor["id"] if synthetic_anchor else None)

        has_two_piece = bool(tops and bottoms and shoes)
        has_dress = bool(dresses and shoes)
        if not has_two_piece and not has_dress:
            missing: List[str] = []
            if not tops and not dresses:
                missing.append("Top or Dress")
            if not bottoms and not dresses:
                missing.append("Bottom (Trousers/Jeans)")
            if not shoes:
                missing.append("Shoes")
            return {
                "suggestions": [],
                "model": self.metadata.get("model_version", "bestfit-fashion-cnn-v1"),
                "modelLoaded": self.loaded,
                "missingRoles": missing,
                "message": f"Add compatible available {', '.join(missing)} to generate CNN BestFit pairings.",
            }

        eff_temp = None
        rain_prob = 0
        if weather and not weather.get("weatherIndependent"):
            eff_temp = float(weather.get("feelsLikeC", weather.get("temperatureC", 20)))
            rain_prob = int(weather.get("rainProbability", 0))

        need_layer = eff_temp is not None and eff_temp <= 19.0
        layer_opts: List[Optional[Dict[str, Any]]] = (
            ([*outerwear[:3], None] if need_layer else [None, *outerwear[:3]]) if outerwear else [None]
        )

        candidates: List[Tuple[int, str, List[Dict[str, Any]], Dict[str, Any]]] = []

        def _evaluate(items: List[Dict[str, Any]]) -> None:
            ids = [str(it.get("id", "")) for it in items]
            if len(set(ids)) != len(ids):
                return
            if anchor_target_id and anchor_target_id not in ids:
                return

            f_classes = [_resolve_fashion_class(it) for it in items]
            # 1. CNN Pairwise Compatibility Affinity (0..35)
            pair_scores: List[float] = []
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    c1, c2 = f_classes[i], f_classes[j]
                    aff = PAIRING_AFFINITY_MATRIX.get(c1, {}).get(
                        c2, PAIRING_AFFINITY_MATRIX.get(c2, {}).get(c1, 0.78)
                    )
                    conf1 = float(items[i].get("cnnConfidence", items[i].get("aiConfidence", 0.90)) or 0.90)
                    conf2 = float(items[j].get("cnnConfidence", items[j].get("aiConfidence", 0.90)) or 0.90)
                    conf_factor = 0.85 + 0.15 * min(1.0, (conf1 + conf2) / 2.0)
                    pair_scores.append(aff * conf_factor)
            avg_aff = sum(pair_scores) / max(1, len(pair_scores))
            cnn_pts = int(round(max(0.0, min(35.0, avg_aff * 35.0))))

            # 2. Color Harmony (0..25)
            color_pts, harmony_type = _score_color_harmony_25(
                [str(it.get("primaryColorHex") or "#6E7485") for it in items]
            )

            # 3. Dress-code & occasion fit (0..25)
            target_rank = FORMALITY_RANK.get(dress_code, 2)
            item_pts: List[float] = []
            for it in items:
                r = FORMALITY_RANK.get(str(it.get("formality") or "Smart Casual"), 2)
                diff = abs(r - target_rank)
                item_pts.append(25.0 if diff == 0 else max(6.0, 22.0 - diff * 6.0))
            formality_pts = int(round(sum(item_pts) / max(1, len(item_pts))))

            # 4. Weather Suitability (0..15)
            has_layer = any(_get_role(it) == "outerwear" for it in items)
            has_heavy = any(it.get("fabricWeight") == "heavy" or it.get("category") == "Sweaters" for it in items)
            if eff_temp is None:
                weather_pts = 13
            elif eff_temp <= 14.0:
                weather_pts = 15 if (has_layer or has_heavy) else 6
            elif eff_temp >= 25.0:
                weather_pts = 14 if (not has_layer and not has_heavy) else 7
            else:
                weather_pts = 14
            if rain_prob >= 45:
                weather_pts = min(15, weather_pts + 1) if has_layer else max(4, weather_pts - 3)

            total_score = int(max(0, min(100, cnn_pts + color_pts + formality_pts + weather_pts)))
            sig = "|".join(sorted(ids))
            meta = {
                "score": total_score,
                "cnnAffinityScore": round(avg_aff, 3),
                "pairedClasses": f_classes,
                "colorHarmonyType": harmony_type,
                "scoreBreakdown": {
                    "cnnPairingAffinity": cnn_pts,
                    "colorHarmony": color_pts,
                    "dressCodeFit": formality_pts,
                    "weatherFit": weather_pts,
                },
            }
            candidates.append((total_score, sig, items, meta))

        if has_two_piece:
            for t in tops[:10]:
                for b in bottoms[:10]:
                    for s in shoes[:8]:
                        for layer in layer_opts[:3]:
                            combo = [t, b, layer, s] if layer else [t, b, s]
                            _evaluate(combo)

        if has_dress:
            for d in dresses[:6]:
                for s in shoes[:6]:
                    for layer in layer_opts[:2]:
                        combo = [d, layer, s] if layer else [d, s]
                        _evaluate(combo)

        candidates.sort(key=lambda x: (-x[0], x[1]))

        picked: List[Dict[str, Any]] = []
        seen_sigs = set()
        for idx_rank, (score, sig, items, meta) in enumerate(candidates):
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            item_desc = " + ".join(
                f"{it.get('primaryColor', '')} {it.get('name', it.get('category', 'Piece'))}".strip()
                for it in items
            )
            picked.append(
                {
                    "rank": len(picked) + 1,
                    "title": f"CNN BestFit #{len(picked) + 1} ({occasion})",
                    "occasion": occasion,
                    "dressCode": dress_code,
                    "mood": mood,
                    "score": score,
                    "garmentIds": [str(it.get("id", "")) for it in items],
                    "pairedClasses": meta["pairedClasses"],
                    "cnnAffinityScore": meta["cnnAffinityScore"],
                    "colorHarmonyType": meta["colorHarmonyType"],
                    "scoreBreakdown": meta["scoreBreakdown"],
                    "items": [
                        {
                            "garmentId": str(it.get("id", "")),
                            "name": str(it.get("name", "Garment")),
                            "category": str(it.get("category", "Other")),
                            "role": _get_role(it),
                            "fashionMnistClass": _resolve_fashion_class(it),
                            "primaryColor": str(it.get("primaryColor", "Slate Grey")),
                            "primaryColorHex": str(it.get("primaryColorHex", "#6E7485")),
                            "formality": str(it.get("formality", "Smart Casual")),
                            "imageRef": str(it.get("imageRef", "")),
                        }
                        for it in items
                    ],
                    "rationale": (
                        f"CNN paired {' + '.join(meta['pairedClasses'])} "
                        f"({int(round(meta['cnnAffinityScore'] * 100))}% class affinity) "
                        f"with {meta['colorHarmonyType']} palette across {item_desc}."
                    ),
                }
            )
            if len(picked) >= top_k:
                break

        return {
            "suggestions": picked,
            "model": self.metadata.get("model_version", "bestfit-fashion-cnn-v1"),
            "modelLoaded": self.loaded,
            "missingRoles": [],
        }
