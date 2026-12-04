"""Phase 5 & 6 — Color Classifier Evaluation, Difficult-Pair Audit & Confusion Matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import MODELS_DIR, REPORTS_DIR
from .predict import CustomColorPredictor


def _save_confusion_matrix_plot(cm: List[List[int]], labels: List[str], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Color Evaluate] Skipping confusion matrix PNG: {exc}")
        return

    arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Color")
    ax.set_ylabel("True Color")
    ax.set_title("System 1 — Held-Out Test Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(arr[i, j])
            pct = norm[i, j]
            color = "white" if pct > 0.52 else "#1E293B"
            ax.text(j, i, f"{val}\n({pct*100:.0f}%)", ha="center", va="center", color=color, fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _evaluate_difficult_pairs(test_preds_csv: Path) -> List[Dict[str, Any]]:
    """Measure confusion rates on difficult real-world shade pairs from held-out test set."""
    if not test_preds_csv.exists():
        return []
    df = pd.read_csv(test_preds_csv, dtype=str)

    pairs = [
        ("Navy vs Black", df["raw_shade"].str.lower() == "navy blue", "Blue", "Black"),
        ("Grey vs Silver/Charcoal", df["raw_shade"].str.lower().isin(["silver", "charcoal", "grey"]), "Grey", "Black"),
        ("Cream/Off-White vs White", df["raw_shade"].str.lower().isin(["cream", "off white"]), "White", "Beige"),
        ("Maroon vs Red", df["true_color"].isin(["Maroon", "Red"]), "Maroon", "Red"),
        ("Beige vs Brown", df["true_color"].isin(["Beige", "Brown"]), "Beige", "Brown"),
    ]

    results: List[Dict[str, Any]] = []
    for label, mask, cls_a, cls_b in pairs:
        sub = df[mask]
        if sub.empty:
            continue
        exact_acc = float((sub["true_color"] == sub["pred_color"]).mean())
        cross_err = float(
            (
                ((sub["true_color"] == cls_a) & (sub["pred_color"] == cls_b))
                | ((sub["true_color"] == cls_b) & (sub["pred_color"] == cls_a))
            ).mean()
        )
        results.append(
            {
                "pair": label,
                "support": int(len(sub)),
                "accuracy": round(exact_acc, 4),
                "cross_confusion_rate": round(cross_err, 4),
            }
        )
    return results


def _run_stress_scenarios(predictor: CustomColorPredictor) -> List[Dict[str, Any]]:
    h, w = 224, 224
    yy, xx = np.ogrid[:h, :w]
    shirt_mask = (np.abs(xx - w // 2) < 64) & (np.abs(yy - h // 2) < 76)
    sleeves = (np.abs(xx - w // 2) < 86) & (yy > 42) & (yy < 105)
    garment = shirt_mask | sleeves

    scenarios = [
        ("white_on_white", "White", (238, 238, 240), (246, 246, 248)),
        ("black_on_dark", "Black", (38, 40, 46), (20, 20, 24)),
        ("navy_low_light", "Blue", (175, 168, 160), (22, 34, 62)),
        ("maroon_shirt", "Maroon", (230, 228, 225), (112, 28, 40)),
        ("beige_on_wood", "Beige", (148, 108, 72), (212, 194, 168)),
        ("red_bright", "Red", (215, 215, 212), (202, 38, 44)),
    ]
    out: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for idx, (name, expected, bg, fg) in enumerate(scenarios):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:, :] = bg
        canvas = np.clip(canvas.astype(np.int16) + rng.integers(-5, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        fg_arr = np.clip(np.array(fg)[None, None, :] + rng.integers(-5, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        canvas[garment] = fg_arr[garment]
        pred = predictor.predict_rgb(canvas)
        out.append(
            {
                "scenario": name,
                "expected": expected,
                "predicted": pred["primary_color"],
                "confidence": pred["confidence"],
                "uncertain": pred["uncertain"],
                "latency_ms": pred["latency_ms"],
                "match": pred["primary_color"] == expected,
            }
        )
    return out


def generate_color_evaluation_report(model_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_json = json.loads((model_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    meta_json = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))

    cm = eval_json["confusion_matrix"]
    labels = eval_json["confusion_matrix_labels"]
    _save_confusion_matrix_plot(cm, labels, REPORTS_DIR / "confusion_matrix.png")

    difficult_pairs = _evaluate_difficult_pairs(model_dir / "test_predictions.csv")
    predictor = CustomColorPredictor(model_dir=model_dir)
    stress = _run_stress_scenarios(predictor)

    report = {
        "model_version": meta_json.get("model_version"),
        "model_family": meta_json.get("model_family"),
        "test_metrics": eval_json["test_metrics"],
        "difficult_color_pairs": difficult_pairs,
        "stress_scenarios": stress,
    }
    (REPORTS_DIR / "evaluation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    tm = eval_json["test_metrics"]
    per_cls = eval_json["per_class_test_report"]
    lines = [
        "# System 1 — Shirt Color Classifier Evaluation Report",
        "",
        f"- **Model Artifact**: `models/color/bestfit_color_classifier.joblib`",
        f"- **Model Version**: `{meta_json.get('model_version')}`",
        f"- **Selected Algorithm**: `{meta_json.get('model_family')}` (Calibrated: `{meta_json.get('calibrated')}`)",
        f"- **Split Counts (70/15/15 Group-Stratified)**: Train `{meta_json['split_counts']['train']:,}` | Val `{meta_json['split_counts']['val']:,}` | Test `{meta_json['split_counts']['test']:,}`",
        "",
        "## Model Comparison (Validation Fold)",
        "| Algorithm | CV Macro-F1 | Val Acc | Val Macro-F1 | Val Weighted-F1 | Val Bal Acc | Val Log Loss | Latency (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in eval_json["model_comparison"]:
        lines.append(
            f"| {row['model_family']} | {row['cv_train_macro_f1']:.4f} | {row['val_accuracy']:.4f} | "
            f"{row['val_macro_f1']:.4f} | {row['val_weighted_f1']:.4f} | {row['val_balanced_accuracy']:.4f} | "
            f"{row['val_log_loss']:.4f} | {row['inference_ms_per_sample']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Held-Out Test Metrics",
            f"- **Accuracy**: {tm['accuracy']:.4f}",
            f"- **Top-2 Accuracy**: {tm['top2_accuracy']:.4f}",
            f"- **Macro F1**: {tm['macro_f1']:.4f}",
            f"- **Weighted F1**: {tm['weighted_f1']:.4f}",
            f"- **Balanced Accuracy**: {tm['balanced_accuracy']:.4f}",
            f"- **Macro Precision / Recall**: {tm['precision_macro']:.4f} / {tm['recall_macro']:.4f}",
            f"- **Log Loss**: {tm['log_loss']:.4f}",
            "",
            "## Per-Class Test Performance",
            "| Color | Precision | Recall | F1-Score | Support |",
            "|---|---|---|---|---|",
        ]
    )
    for cls in labels:
        m = per_cls.get(cls, {})
        lines.append(
            f"| {cls} | {m.get('precision', 0):.4f} | {m.get('recall', 0):.4f} | "
            f"{m.get('f1-score', 0):.4f} | {int(m.get('support', 0))} |"
        )

    if difficult_pairs:
        lines.extend(
            [
                "",
                "## Difficult Color Pairs Evaluation",
                "| Pair | Support | Subset Accuracy | Cross-Confusion Rate |",
                "|---|---|---|---|",
            ]
        )
        for dp in difficult_pairs:
            lines.append(
                f"| {dp['pair']} | {dp['support']:,} | {dp['accuracy']:.4f} | {dp['cross_confusion_rate']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Synthetic Stress Tests",
            "| Scenario | Expected | Predicted | Confidence | Uncertain | Match |",
            "|---|---|---|---|---|---|",
        ]
    )
    for sr in stress:
        lines.append(
            f"| {sr['scenario']} | {sr['expected']} | {sr['predicted']} | "
            f"{sr['confidence']:.3f} | {sr['uncertain']} | {'PASS' if sr['match'] else 'MISS'} |"
        )

    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate System 1 color classifier.")
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    args = parser.parse_args()
    out = generate_color_evaluation_report(Path(args.model_dir))
    tm = out["test_metrics"]
    print(
        f"[Color Evaluate] Test Acc={tm['accuracy']:.4f}, Macro-F1={tm['macro_f1']:.4f}, "
        f"Stress={sum(1 for s in out['stress_scenarios'] if s['match'])}/{len(out['stress_scenarios'])}"
    )


if __name__ == "__main__":
    main()
