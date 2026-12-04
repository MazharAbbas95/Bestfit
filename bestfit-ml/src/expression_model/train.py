"""Phase 9 & 10 — Supervised Facial Expression Classifier Training & Joblib Serialization."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC

from ..common.dataset_utils import stratified_group_train_val_test_split
from .config import (
    CONFIDENCE_REVIEW_THRESHOLD,
    EXPRESSION_METADATA_PATH,
    EXPRESSION_MODEL_PATH,
    EXPRESSION_TO_MOOD_SUGGESTION,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)


def _calibrate_on_validation(pipeline: Pipeline, X_val: np.ndarray, y_val: np.ndarray) -> Any:
    try:
        from sklearn.frozen import FrozenEstimator  # type: ignore

        cal = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
    except Exception:
        cal = CalibratedClassifierCV(pipeline, method="sigmoid", cv="prefit")
    cal.fit(X_val, y_val)
    return cal


def _candidate_specs(n_features: int, n_samples: int) -> List[Dict[str, Any]]:
    pca_dim = min(180, n_features, max(16, n_samples // 4))
    return [
        {
            "family": "LogisticRegression",
            "use_pca": True,
            "pca_dim": pca_dim,
            "candidates": [
                LogisticRegression(C=0.25, max_iter=1200, class_weight="balanced", random_state=RANDOM_SEED),
                LogisticRegression(C=1.0, max_iter=1200, class_weight="balanced", random_state=RANDOM_SEED),
            ],
        },
        {
            "family": "SVM_RBF",
            "use_pca": True,
            "pca_dim": pca_dim,
            "candidates": [
                SVC(
                    C=2.0,
                    kernel="rbf",
                    gamma="scale",
                    probability=False,
                    cache_size=600,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
                SVC(
                    C=5.0,
                    kernel="rbf",
                    gamma="scale",
                    probability=False,
                    cache_size=600,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ],
        },
        {
            "family": "RandomForest",
            "use_pca": True,
            "pca_dim": min(140, pca_dim),
            "candidates": [
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=24,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_SEED,
                    n_jobs=2,
                ),
            ],
        },
        {
            "family": "KNN",
            "use_pca": True,
            "pca_dim": min(120, pca_dim),
            "candidates": [
                KNeighborsClassifier(n_neighbors=9, weights="distance", n_jobs=2),
                KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=2),
            ],
        },
        {
            "family": "GradientBoosting",
            "use_pca": True,
            "pca_dim": min(140, pca_dim),
            "candidates": [
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.07,
                    max_leaf_nodes=31,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ],
        },
    ]


def _build_pipe(clf: Any, use_pca: bool, pca_dim: int) -> Pipeline:
    steps: List[Tuple[str, Any]] = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_dim, random_state=RANDOM_SEED)))
    steps.append(("clf", clone(clf)))
    return Pipeline(steps)


def train_expression_model(
    features_npz: Optional[Path] = None,
    labels_csv: Optional[Path] = None,
    model_version: str = "bestfit-expression-classifier-v1",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train, compare, calibrate, and serialize bestfit_expression_classifier.joblib."""
    feat_path = features_npz or (PROCESSED_DIR / "features.npz")
    lbl_path = labels_csv or (PROCESSED_DIR / "labels.csv")
    models_root = output_dir or MODELS_DIR
    models_root.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    npz = np.load(feat_path, allow_pickle=False)
    X_all = np.asarray(npz["X"], dtype=np.float32)
    ids_all = np.asarray(npz["ids"], dtype=str)
    lbl_df = pd.read_csv(lbl_path, dtype={"id": str, "dup_group_id": str})

    id_to_row = {sid: idx for idx, sid in enumerate(ids_all)}
    keep_mask = lbl_df["id"].isin(id_to_row)
    lbl_df = lbl_df[keep_mask].copy().reset_index(drop=True)
    X = np.vstack([X_all[id_to_row[sid]] for sid in lbl_df["id"]]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    le = LabelEncoder()
    y = le.fit_transform(lbl_df["expression"].astype(str).to_numpy())
    groups = lbl_df["dup_group_id"].astype(str).to_numpy()

    train_idx, val_idx, test_idx = stratified_group_train_val_test_split(y, groups, seed=RANDOM_SEED)

    split_labels = np.empty(len(lbl_df), dtype=object)
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "val"
    split_labels[test_idx] = "test"
    split_df = lbl_df[["id", "expression", "raw_label", "dup_group_id", "image_path"]].copy()
    split_df["split"] = split_labels
    split_df.to_csv(models_root / "split_manifest.csv", index=False)

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    groups_train = groups[train_idx]

    cv = StratifiedGroupKFold(n_splits=3)
    comparison_rows: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for spec in _candidate_specs(X.shape[1], len(train_idx)):
        family = spec["family"]
        t_start = time.perf_counter()
        best_cand = spec["candidates"][0]
        best_cv_f1 = -1.0

        for cand in spec["candidates"]:
            fold_f1s: List[float] = []
            for tr_i, va_i in cv.split(X_train, y_train, groups_train):
                pipe = _build_pipe(cand, spec["use_pca"], spec["pca_dim"])
                pipe.fit(X_train[tr_i], y_train[tr_i])
                preds = pipe.predict(X_train[va_i])
                fold_f1s.append(float(f1_score(y_train[va_i], preds, average="macro", zero_division=0)))
            mean_f1 = float(np.mean(fold_f1s))
            if mean_f1 > best_cv_f1:
                best_cv_f1 = mean_f1
                best_cand = cand

        final_cand = clone(best_cand)
        if isinstance(final_cand, SVC) and not final_cand.probability:
            final_cand.set_params(probability=True)

        pipe = _build_pipe(final_cand, spec["use_pca"], spec["pca_dim"])
        pipe.fit(X_train, y_train)
        fit_seconds = round(time.perf_counter() - t_start, 2)

        tr_pred = pipe.predict(X_train)
        va_pred = pipe.predict(X_val)
        va_prob = pipe.predict_proba(X_val)

        lat_start = time.perf_counter()
        _ = pipe.predict_proba(X_val[: min(200, len(X_val))])
        latency_ms = round(((time.perf_counter() - lat_start) / max(1, min(200, len(X_val)))) * 1000.0, 3)

        row = {
            "model_family": family,
            "cv_train_macro_f1": round(best_cv_f1, 4),
            "train_accuracy": round(float(accuracy_score(y_train, tr_pred)), 4),
            "val_accuracy": round(float(accuracy_score(y_val, va_pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, va_pred, average="macro", zero_division=0)), 4),
            "val_weighted_f1": round(float(f1_score(y_val, va_pred, average="weighted", zero_division=0)), 4),
            "val_balanced_accuracy": round(float(balanced_accuracy_score(y_val, va_pred)), 4),
            "val_log_loss": round(float(log_loss(y_val, va_prob, labels=list(range(len(le.classes_))))), 4),
            "inference_ms_per_sample": latency_ms,
            "fit_seconds": fit_seconds,
        }
        comparison_rows.append(row)
        trained_pipelines[family] = pipe
        print(
            f"[Expression Train] {family:18s} | CV-F1={row['cv_train_macro_f1']:.4f} | "
            f"Val Acc={row['val_accuracy']:.4f} | Macro-F1={row['val_macro_f1']:.4f} | "
            f"BalAcc={row['val_balanced_accuracy']:.4f}"
        )

    comparison_rows.sort(
        key=lambda r: (r["val_macro_f1"], r["val_balanced_accuracy"], -r["val_log_loss"]),
        reverse=True,
    )
    winner_family = comparison_rows[0]["model_family"]
    raw_winner_pipe = trained_pipelines[winner_family]

    calibrated_pipe = _calibrate_on_validation(raw_winner_pipe, X_val, y_val)
    raw_val_loss = float(log_loss(y_val, raw_winner_pipe.predict_proba(X_val), labels=list(range(len(le.classes_)))))
    cal_val_loss = float(log_loss(y_val, calibrated_pipe.predict_proba(X_val), labels=list(range(len(le.classes_)))))
    use_calibrated = cal_val_loss <= raw_val_loss + 0.015
    final_model = calibrated_pipe if use_calibrated else raw_winner_pipe

    t_test = time.perf_counter()
    test_prob = final_model.predict_proba(X_test)
    test_pred = np.argmax(test_prob, axis=1)
    test_latency_ms = round(((time.perf_counter() - t_test) / max(1, len(X_test))) * 1000.0, 4)

    class_names = list(le.classes_)
    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, test_pred, average="weighted", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, test_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_test, test_prob, labels=list(range(len(class_names))))), 4),
        "inference_ms_per_sample": test_latency_ms,
    }

    per_class_report = classification_report(
        y_test,
        test_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, test_pred, labels=list(range(len(class_names)))).tolist()

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "model_version": model_version,
        "model_family": winner_family,
        "calibrated": use_calibrated,
        "calibration_method": "sigmoid" if use_calibrated else "none",
        "trained_at": trained_at,
        "num_features": int(X.shape[1]),
        "classes": class_names,
        "mood_suggestions": EXPRESSION_TO_MOOD_SUGGESTION,
        "confidence_review_threshold": CONFIDENCE_REVIEW_THRESHOLD,
        "feature_extractor_config": {
            "face_size": 48,
            "clahe_clip": 1.8,
            "hog_orientations": 8,
            "hog_pixels_per_cell": [8, 8],
            "hog_cells_per_block": [2, 2],
            "lbp_grid": [4, 4],
            "lbp_method": "uniform",
            "regional_stats": 15,
        },
        "split_counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "test_metrics": test_metrics,
        "ethics_notice": (
            "Facial expression classification predicts visible facial muscle appearance only and is "
            "not a definitive measurement of internal emotional state. Users may always select mood manually."
        ),
    }

    bundle = {
        "pipeline": final_model,
        "label_encoder": le,
        "metadata": metadata,
    }
    joblib.dump(bundle, models_root / EXPRESSION_MODEL_PATH.name)
    (models_root / EXPRESSION_METADATA_PATH.name).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    eval_metrics = {
        "generated_at": trained_at,
        "model_version": model_version,
        "winner_family": winner_family,
        "calibrated": use_calibrated,
        "model_comparison": comparison_rows,
        "test_metrics": test_metrics,
        "per_class_test_report": per_class_report,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": cm,
        "split_class_counts": {
            "train": dict(Counter(lbl_df["expression"].iloc[train_idx])),
            "val": dict(Counter(lbl_df["expression"].iloc[val_idx])),
            "test": dict(Counter(lbl_df["expression"].iloc[test_idx])),
        },
    }
    (models_root / "evaluation_metrics.json").write_text(
        json.dumps(eval_metrics, indent=2), encoding="utf-8"
    )
    return eval_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BestFit facial expression classifier.")
    parser.add_argument("--version", default="bestfit-expression-classifier-v1")
    args = parser.parse_args()
    metrics = train_expression_model(model_version=args.version)
    tm = metrics["test_metrics"]
    print(
        f"[Expression Train] Saved {EXPRESSION_MODEL_PATH.name} ({metrics['winner_family']}, "
        f"calibrated={metrics['calibrated']}). Test Acc={tm['accuracy']:.4f}, Macro-F1={tm['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
