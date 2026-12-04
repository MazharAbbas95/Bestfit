"""Phase 7 — Comprehensive Model Evaluation & Independent Real-World Stress Testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from .config import MODELS_DIR, PACKAGE_ROOT, REPORTS_DIR
from .predictor import CustomColorPredictor


def _save_confusion_matrix_plot(cm: List[List[int]], labels: List[str], out_path: Path) -> None:
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Color")
    ax.set_ylabel("True Color")
    ax.set_title("Held-Out Test Confusion Matrix (Row-Normalized + Raw Counts)")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(arr[i, j])
            pct = norm[i, j]
            color = "white" if pct > 0.52 else "#1E293B"
            ax.text(j, i, f"{val}\n({pct*100:.0f}%)", ha="center", va="center", color=color, fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _create_stress_scenarios() -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []

    repo_root = PACKAGE_ROOT.parent
    sample_dir = repo_root / "src" / "assets" / "images"
    expected_hints = {
        "sample_garment_shirt_1795847763371.jpg": "Blue",
        "sample_garment_tee_1795847765083.jpg": "Beige",
        "sample_garment_jacket_1795847764695.jpg": "Blue",
    }
    if sample_dir.is_dir():
        for fname, expected_cls in expected_hints.items():
            p = sample_dir / fname
            if not p.exists():
                continue
            with Image.open(p) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            scenarios.append(
                {
                    "name": f"repo_asset:{p.name}",
                    "expected": expected_cls,
                    "category": "unseen_repo_photo",
                    "rgb": rgb,
                }
            )

    h, w = 224, 224
    yy, xx = np.ogrid[:h, :w]
    shirt_mask = (np.abs(xx - w // 2) < 64) & (np.abs(yy - h // 2) < 76)
    sleeves = (np.abs(xx - w // 2) < 86) & (yy > 42) & (yy < 105)
    garment = shirt_mask | sleeves

    def make_case(name: str, expected: str, category: str, bg_rgb: tuple, fg_rgb_fn) -> Dict[str, Any]:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:, :] = bg_rgb
        rng = np.random.default_rng(100 + len(scenarios))
        noise = rng.integers(-6, 7, size=(h, w, 3))
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        fg_vals = fg_rgb_fn(h, w, rng)
        canvas[garment] = fg_vals[garment]
        return {"name": name, "expected": expected, "category": category, "rgb": canvas}

    scenarios.append(
        make_case(
            "white_on_white_wall",
            "White",
            "low_contrast_background",
            (238, 238, 240),
            lambda hh, ww, r: np.clip(246 + r.integers(-5, 6, (hh, ww, 3)), 0, 255).astype(np.uint8),
        )
    )
    scenarios.append(
        make_case(
            "black_on_dark_bg",
            "Black",
            "low_contrast_background",
            (38, 40, 46),
            lambda hh, ww, r: np.clip(20 + r.integers(-4, 5, (hh, ww, 3)), 0, 255).astype(np.uint8),
        )
    )
    scenarios.append(
        make_case(
            "low_light_navy_shirt",
            "Blue",
            "poor_lighting",
            (175, 168, 160),
            lambda hh, ww, r: np.clip(
                np.array([22, 34, 62])[None, None, :] + r.integers(-5, 6, (hh, ww, 3)), 0, 255
            ).astype(np.uint8),
        )
    )

    def bright_red_with_folds(hh: int, ww: int, r) -> np.ndarray:
        base = np.zeros((hh, ww, 3), dtype=np.float32)
        base[:, :] = [205, 38, 44]
        wave = 22.0 * np.sin(np.linspace(0, 6 * np.pi, ww))[None, :, None]
        return np.clip(base + wave + r.integers(-6, 7, (hh, ww, 3)), 0, 255).astype(np.uint8)

    scenarios.append(
        make_case("sunlight_wrinkled_red_shirt", "Red", "bright_sunlight_wrinkles", (212, 210, 204), bright_red_with_folds)
    )

    def striped_blue_white(hh: int, ww: int, r) -> np.ndarray:
        base = np.zeros((hh, ww, 3), dtype=np.uint8)
        base[:, :] = [38, 76, 136]
        for y in range(0, hh, 16):
            base[y : y + 5, :] = [242, 244, 248]
        return base

    scenarios.append(
        make_case("striped_blue_white_shirt", "Blue", "patterned_multicolor", (225, 224, 220), striped_blue_white)
    )

    def wood_bg_olive() -> Dict[str, Any]:
        rng = np.random.default_rng(77)
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        grain = (18 * np.sin(np.linspace(0, 14 * np.pi, h)))[:, None, None]
        bg[:, :] = np.clip(np.array([148, 108, 72])[None, None, :] + grain + rng.integers(-6, 7, (h, w, 3)), 0, 255)
        bg[garment] = np.clip(np.array([62, 82, 48])[None, None, :] + rng.integers(-6, 7, (h, w, 3)), 0, 255)[garment]
        return {"name": "cluttered_wood_bg_olive_shirt", "expected": "Green", "category": "complex_background", "rgb": bg}

    scenarios.append(wood_bg_olive())
    return scenarios


def generate_evaluation_report(model_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_json = json.loads((model_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    meta_json = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    quality_path = REPORTS_DIR / "dataset_quality_report.json"
    quality_json = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}

    cm = eval_json["confusion_matrix"]
    labels = eval_json["confusion_matrix_labels"]
    _save_confusion_matrix_plot(cm, labels, REPORTS_DIR / "confusion_matrix.png")

    predictor = CustomColorPredictor(model_dir=model_dir)
    stress_results: List[Dict[str, Any]] = []
    for case in _create_stress_scenarios():
        pred = predictor.predict_rgb(case["rgb"])
        stress_results.append(
            {
                "scenario": case["name"],
                "category": case["category"],
                "expected": case["expected"],
                "predicted": pred["primaryColor"]["name"],
                "bestfitName": pred["primaryColor"]["bestfitName"],
                "confidence": pred["primaryColor"]["confidence"],
                "uncertain": pred["uncertain"],
                "reviewReason": pred["reviewReason"],
                "secondaryColors": pred["secondaryColors"],
                "segMethod": pred["segmentationQuality"]["bgMethod"],
                "segOk": pred["segmentationQuality"]["ok"],
                "latencyMs": pred["latencyMs"],
                "match": pred["primaryColor"]["name"] == case["expected"],
            }
        )

    (REPORTS_DIR / "real_world_stress_results.json").write_text(
        json.dumps(stress_results, indent=2), encoding="utf-8"
    )

    tm = eval_json["test_metrics"]
    per_cls = eval_json["per_class_test_report"]

    lines = [
        "# Phase 7 — BestFit Custom ML Color Classifier Evaluation Report",
        "",
        f"- **Active Model Version**: `{meta_json.get('model_version')}`",
        f"- **Winning Algorithm**: `{meta_json.get('model_family')}` (Calibrated: `{meta_json.get('calibrated')}` via `{meta_json.get('calibration_method')}`)",
        f"- **Zero-LLM Compliance**: {meta_json.get('zero_llm_policy')}",
        "",
        "## 1. Dataset & Cleaning Statistics",
    ]
    if quality_json:
        lines.extend(
            [
                f"- **Upper-Body Candidate Records**: {quality_json.get('upper_body_candidates', 0):,}",
                f"- **Cleaned Deduplicated Samples**: {quality_json.get('cleaned_samples', 0):,} ({quality_json.get('retention_rate_pct', 0)}% retained)",
                f"- **Quarantined Records**: {quality_json.get('quarantined_samples', 0):,}",
                f"- **Near-Duplicate Clusters Grouped (`dup_group_id`)**: {quality_json.get('near_duplicate_clusters_detected', 0):,}",
                f"- **Split Counts (70 / 15 / 15 Group-Stratified)**: Train `{meta_json['split_counts']['train']:,}` | Val `{meta_json['split_counts']['val']:,}` | Test `{meta_json['split_counts']['test']:,}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Classical ML Model Comparison (Validation Fold)",
            "| Model Family | CV Macro-F1 | Train Acc | Val Acc | Val Macro-F1 | Val Bal Acc | Val Log Loss | Latency (ms/img) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in eval_json["model_comparison"]:
        lines.append(
            f"| {row['model_family']} | {row['cv_train_macro_f1']:.4f} | {row['train_accuracy']:.4f} | "
            f"{row['val_accuracy']:.4f} | {row['val_macro_f1']:.4f} | {row['val_balanced_accuracy']:.4f} | "
            f"{row['val_log_loss']:.4f} | {row['inference_ms_per_sample']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Held-Out Test Set Performance (Evaluated Once)",
            f"- **Top-1 Accuracy**: {tm['accuracy']:.4f}",
            f"- **Top-2 Accuracy**: {tm['top2_accuracy']:.4f}",
            f"- **Macro F1**: {tm['macro_f1']:.4f}",
            f"- **Weighted F1**: {tm['weighted_f1']:.4f}",
            f"- **Balanced Accuracy**: {tm['balanced_accuracy']:.4f}",
            f"- **Log Loss**: {tm['log_loss']:.4f}",
            f"- **Test Inference Latency**: {tm['inference_ms_per_sample']:.4f} ms/sample (feature vector)",
            "",
            "### Per-Class Precision / Recall / F1 (Held-Out Test)",
            "| Color Class | Precision | Recall | F1-Score | Support |",
            "|---|---|---|---|---|",
        ]
    )
    for cls in labels:
        m = per_cls.get(cls, {})
        lines.append(
            f"| {cls} | {m.get('precision', 0.0):.4f} | {m.get('recall', 0.0):.4f} | "
            f"{m.get('f1-score', 0.0):.4f} | {int(m.get('support', 0))} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top Numerical Features",
            "| Rank | Feature | Importance |",
            "|---|---|---|",
        ]
    )
    for i, f in enumerate(eval_json.get("top_features", [])[:15], start=1):
        lines.append(f"| {i} | `{f['feature']}` | {f['importance']:.5f} |")

    lines.extend(
        [
            "",
            "## 5. Independent Non-Training Real-World & Stress Scenarios",
            "| Scenario | Category | Expected | Predicted | Confidence | Uncertain Flag | Seg Method | Latency (ms) | Match |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for sr in stress_results:
        lines.append(
            f"| {sr['scenario']} | {sr['category']} | {sr['expected']} | {sr['predicted']} | "
            f"{sr['confidence']:.3f} | {sr['uncertain']} | `{sr['segMethod']}` | {sr['latencyMs']:.1f} | "
            f"{'PASS' if sr['match'] else 'MISS'} |"
        )

    lines.extend(
        [
            "",
            "## 6. Observed Failure Modes & Honest Limitations",
            "- Adjacent dark/neutral boundaries (e.g., `Black` vs dark `Grey`/charcoal, `Blue` navy vs `Black`, `White` vs light `Beige`) account for the majority of remaining test confusions.",
            "- Training thumbnails are studio catalog photographs; heavily shadowed or yellow-cast indoor phone uploads trigger the calibrated uncertainty flag so users can confirm before saving.",
            "- Low-contrast white-on-white or dark-on-dark photos rely on the elliptical center fallback when border separation is weak.",
            "",
            "Generated chart: `reports/confusion_matrix.png`",
        ]
    )

    (REPORTS_DIR / "phase7_evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"stress_results": stress_results, "test_metrics": tm}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BestFit custom ML color classifier.")
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    args = parser.parse_args()
    out = generate_evaluation_report(Path(args.model_dir))
    passes = sum(1 for r in out["stress_results"] if r["match"])
    print(
        f"[Phase 7] Evaluation report generated. Test Acc={out['test_metrics']['accuracy']:.4f}, "
        f"Stress matches={passes}/{len(out['stress_results'])}."
    )


if __name__ == "__main__":
    main()
