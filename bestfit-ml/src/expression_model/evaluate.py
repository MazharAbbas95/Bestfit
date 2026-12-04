"""Phase 9 & 10 — Expression Model Evaluation (Including Lighting Perturbation & Quality Flags)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd

from ..common.image_utils import load_image_rgb
from .config import MODELS_DIR, REPORTS_DIR
from .face_detection import normalize_face_crop
from .feature_extraction import extract_expression_features_from_face
from .predict import CustomExpressionPredictor


def _save_cm_plot(cm: List[List[int]], labels: List[str], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    arr = np.asarray(cm, dtype=np.float64)
    norm = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(norm, cmap="Purples", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Expression")
    ax.set_ylabel("True Expression")
    ax.set_title("System 2 — Held-Out Test Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(arr[i, j])
            pct = norm[i, j]
            color = "white" if pct > 0.52 else "#1E293B"
            ax.text(j, i, f"{val}\n({pct*100:.0f}%)", ha="center", va="center", color=color, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _evaluate_lighting_robustness(model_dir: Path, sample_limit: int = 400) -> List[Dict[str, Any]]:
    """Measure accuracy stability on held-out test images under dark and bright lighting shifts."""
    split_csv = model_dir / "split_manifest.csv"
    if not split_csv.exists():
        return []
    df = pd.read_csv(split_csv, dtype=str)
    test_all = df[df["split"] == "test"]
    if test_all.empty:
        return []
    test_df = test_all.sample(n=min(sample_limit, len(test_all)), random_state=42)

    predictor = CustomExpressionPredictor(model_dir=model_dir)
    if not predictor.loaded:
        return []

    conditions = [("normal", 1.0, 0), ("dim_underexposed", 0.55, -15), ("bright_overexposed", 1.35, 25)]
    results: List[Dict[str, Any]] = []

    for cond_name, alpha, beta in conditions:
        correct = 0
        total = 0
        for _, row in test_df.iterrows():
            p = Path(row["image_path"])
            if not p.exists():
                continue
            rgb = load_image_rgb(p)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            perturbed = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            norm = normalize_face_crop(perturbed)
            vec = extract_expression_features_from_face(norm).reshape(1, -1)
            probs = predictor.pipeline.predict_proba(vec)[0]
            pred_label = str(predictor.label_encoder.classes_[int(np.argmax(probs))])
            if pred_label == row["expression"]:
                correct += 1
            total += 1
        results.append(
            {
                "lighting_condition": cond_name,
                "evaluated_samples": total,
                "accuracy": round(correct / max(1, total), 4),
            }
        )
    return results


def generate_expression_evaluation_report(model_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_json = json.loads((model_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    meta_json = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))

    cm = eval_json["confusion_matrix"]
    labels = eval_json["confusion_matrix_labels"]
    _save_cm_plot(cm, labels, REPORTS_DIR / "confusion_matrix.png")

    lighting_results = _evaluate_lighting_robustness(model_dir)
    summary = {
        "model_version": meta_json.get("model_version"),
        "model_family": meta_json.get("model_family"),
        "test_metrics": eval_json["test_metrics"],
        "lighting_robustness": lighting_results,
    }
    (REPORTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tm = eval_json["test_metrics"]
    per_cls = eval_json["per_class_test_report"]
    lines = [
        "# System 2 — Facial Expression Classifier Evaluation Report",
        "",
        f"- **Model Artifact**: `models/expression/bestfit_expression_classifier.joblib`",
        f"- **Model Version**: `{meta_json.get('model_version')}`",
        f"- **Selected Algorithm**: `{meta_json.get('model_family')}` (Calibrated: `{meta_json.get('calibrated')}`)",
        f"- **Split Counts (70/15/15 Group-Stratified)**: Train `{meta_json['split_counts']['train']:,}` | Val `{meta_json['split_counts']['val']:,}` | Test `{meta_json['split_counts']['test']:,}`",
        "",
        "## Model Comparison (Validation Fold)",
        "| Algorithm | CV Macro-F1 | Val Acc | Val Macro-F1 | Val Bal Acc | Val Log Loss | Latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in eval_json["model_comparison"]:
        lines.append(
            f"| {row['model_family']} | {row['cv_train_macro_f1']:.4f} | {row['val_accuracy']:.4f} | "
            f"{row['val_macro_f1']:.4f} | {row['val_balanced_accuracy']:.4f} | "
            f"{row['val_log_loss']:.4f} | {row['inference_ms_per_sample']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Held-Out Test Metrics",
            f"- **Accuracy**: {tm['accuracy']:.4f}",
            f"- **Macro F1**: {tm['macro_f1']:.4f}",
            f"- **Weighted F1**: {tm['weighted_f1']:.4f}",
            f"- **Balanced Accuracy**: {tm['balanced_accuracy']:.4f}",
            f"- **Macro Precision / Recall**: {tm['precision_macro']:.4f} / {tm['recall_macro']:.4f}",
            f"- **Log Loss**: {tm['log_loss']:.4f}",
            "",
            "## Per-Class Test Performance",
            "| Expression | Precision | Recall | F1-Score | Support |",
            "|---|---|---|---|---|",
        ]
    )
    for cls in labels:
        m = per_cls.get(cls, {})
        lines.append(
            f"| {cls} | {m.get('precision', 0):.4f} | {m.get('recall', 0):.4f} | "
            f"{m.get('f1-score', 0):.4f} | {int(m.get('support', 0))} |"
        )

    if lighting_results:
        lines.extend(
            [
                "",
                "## Lighting Condition Robustness (Held-Out Subset)",
                "| Lighting Condition | Samples | Accuracy |",
                "|---|---|---|",
            ]
        )
        for lr in lighting_results:
            lines.append(f"| {lr['lighting_condition']} | {lr['evaluated_samples']} | {lr['accuracy']:.4f} |")

    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate System 2 expression classifier.")
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    args = parser.parse_args()
    out = generate_expression_evaluation_report(Path(args.model_dir))
    tm = out["test_metrics"]
    print(f"[Expression Evaluate] Test Acc={tm['accuracy']:.4f}, Macro-F1={tm['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
