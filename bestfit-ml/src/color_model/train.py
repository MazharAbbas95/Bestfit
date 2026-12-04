"""Phase 5 & 6 — Supervised Shirt Color Classification Training, Calibration & Joblib Serialization."""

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
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from ..common.dataset_utils import stratified_group_train_val_test_split
from .config import (
    CANONICAL_COLOR_META,
    COLOR_METADATA_PATH,
    COLOR_MODEL_PATH,
    CONFIDENCE_REVIEW_THRESHOLD,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)
from .feature_extraction import FEATURE_NAMES

try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def _calibrate_on_validation(pipeline: Pipeline, X_val_raw: np.ndarray, y_val: np.ndarray) -> Pipeline:
    """Calibrate classifier probabilities on validation split without touching test data."""
    try:
        from sklearn.frozen import FrozenEstimator  # type: ignore

        cal = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
    except Exception:
        cal = CalibratedClassifierCV(pipeline, method="sigmoid", cv="prefit")
    cal.fit(X_val_raw, y_val)
    return cal


def _candidate_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {
            "family": "LogisticRegression",
            "candidates": [
                LogisticRegression(C=0.5, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
                LogisticRegression(C=2.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
                LogisticRegression(C=5.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
            ],
            "uses_sample_weight": False,
        },
        {
            "family": "KNN",
            "candidates": [
                KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=2),
                KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=2),
                KNeighborsClassifier(n_neighbors=17, weights="distance", n_jobs=2),
            ],
            "uses_sample_weight": False,
        },
        {
            "family": "SVM_RBF",
            "candidates": [
                SVC(
                    C=1.5,
                    kernel="rbf",
                    gamma="scale",
                    probability=False,
                    cache_size=400,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
                SVC(
                    C=4.0,
                    kernel="rbf",
                    gamma="scale",
                    probability=False,
                    cache_size=400,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ],
            "uses_sample_weight": False,
        },
        {
            "family": "RandomForest",
            "candidates": [
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=24,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_SEED,
                    n_jobs=2,
                ),
                RandomForestClassifier(
                    n_estimators=280,
                    max_depth=None,
                    min_samples_leaf=1,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_SEED,
                    n_jobs=2,
                ),
            ],
            "uses_sample_weight": False,
        },
        {
            "family": "GradientBoosting",
            "candidates": [
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.06,
                    max_leaf_nodes=31,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
                HistGradientBoostingClassifier(
                    max_iter=260,
                    learning_rate=0.08,
                    max_leaf_nodes=63,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ],
            "uses_sample_weight": False,
        },
    ]

    if HAS_XGBOOST:
        specs.append(
            {
                "family": "XGBoost",
                "candidates": [
                    XGBClassifier(
                        n_estimators=220,
                        learning_rate=0.07,
                        max_depth=5,
                        subsample=0.85,
                        colsample_bytree=0.80,
                        objective="multi:softprob",
                        eval_metric="mlogloss",
                        tree_method="hist",
                        random_state=RANDOM_SEED,
                        n_jobs=2,
                    ),
                    XGBClassifier(
                        n_estimators=280,
                        learning_rate=0.08,
                        max_depth=6,
                        subsample=0.85,
                        colsample_bytree=0.80,
                        objective="multi:softprob",
                        eval_metric="mlogloss",
                        tree_method="hist",
                        random_state=RANDOM_SEED,
                        n_jobs=2,
                    ),
                ],
                "uses_sample_weight": True,
            }
        )
    return specs


def _cv_tune_family(
    spec: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> Tuple[Any, float, Dict[str, Any]]:
    cv = StratifiedGroupKFold(n_splits=3)
    best_cand = None
    best_cv_f1 = -1.0
    best_params: Dict[str, Any] = {}

    for cand in spec["candidates"]:
        fold_f1s: List[float] = []
        for tr_i, va_i in cv.split(X_train, y_train, groups_train):
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(cand))])
            if spec["uses_sample_weight"]:
                sw = compute_sample_weight("balanced", y_train[tr_i])
                pipe.fit(X_train[tr_i], y_train[tr_i], clf__sample_weight=sw)
            else:
                pipe.fit(X_train[tr_i], y_train[tr_i])
            preds = pipe.predict(X_train[va_i])
            fold_f1s.append(float(f1_score(y_train[va_i], preds, average="macro", zero_division=0)))

        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_cand = cand
            best_params = cand.get_params()

    return clone(best_cand), round(best_cv_f1, 4), {k: str(v) for k, v in best_params.items()}


def train_color_model(
    features_csv: Optional[Path] = None,
    labels_csv: Optional[Path] = None,
    model_version: str = "bestfit-color-classifier-v1",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train, compare, calibrate, and save bestfit_color_classifier.joblib."""
    features_path = features_csv or (PROCESSED_DIR / "features.csv")
    labels_path = labels_csv or (PROCESSED_DIR / "labels.csv")
    models_root = output_dir or MODELS_DIR
    models_root.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_df = pd.read_csv(features_path, dtype={"id": str})
    lbl_df = pd.read_csv(labels_path, dtype={"id": str, "dup_group_id": str})
    merged = feat_df.merge(lbl_df, on="id", how="inner")

    feature_cols = [c for c in FEATURE_NAMES if c in merged.columns]
    if len(feature_cols) != len(FEATURE_NAMES):
        raise RuntimeError(f"Expected {len(FEATURE_NAMES)} feature columns, got {len(feature_cols)}")

    X = merged[feature_cols].to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    le = LabelEncoder()
    y = le.fit_transform(merged["canonical_color"].astype(str).to_numpy())
    groups = merged["dup_group_id"].astype(str).to_numpy()

    train_idx, val_idx, test_idx = stratified_group_train_val_test_split(y, groups, seed=RANDOM_SEED)

    split_labels = np.empty(len(merged), dtype=object)
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "val"
    split_labels[test_idx] = "test"
    split_df = merged[["id", "canonical_color", "raw_shade", "articleType", "dup_group_id", "image_path"]].copy()
    split_df["split"] = split_labels
    split_df.to_csv(models_root / "split_manifest.csv", index=False)

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    groups_train = groups[train_idx]
    sw_train = compute_sample_weight("balanced", y_train)

    comparison_rows: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for spec in _candidate_specs():
        family = spec["family"]
        t_start = time.perf_counter()
        best_est, cv_macro_f1, best_params = _cv_tune_family(spec, X_train, y_train, groups_train)
        if isinstance(best_est, SVC) and not best_est.probability:
            best_est.set_params(probability=True)

        pipe = Pipeline([("scaler", StandardScaler()), ("clf", best_est)])
        if spec["uses_sample_weight"]:
            pipe.fit(X_train, y_train, clf__sample_weight=sw_train)
        else:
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
            "cv_train_macro_f1": cv_macro_f1,
            "train_accuracy": round(float(accuracy_score(y_train, tr_pred)), 4),
            "val_accuracy": round(float(accuracy_score(y_val, va_pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, va_pred, average="macro", zero_division=0)), 4),
            "val_weighted_f1": round(float(f1_score(y_val, va_pred, average="weighted", zero_division=0)), 4),
            "val_balanced_accuracy": round(float(balanced_accuracy_score(y_val, va_pred)), 4),
            "val_precision_macro": round(float(precision_score(y_val, va_pred, average="macro", zero_division=0)), 4),
            "val_recall_macro": round(float(recall_score(y_val, va_pred, average="macro", zero_division=0)), 4),
            "val_log_loss": round(float(log_loss(y_val, va_prob, labels=list(range(len(le.classes_))))), 4),
            "inference_ms_per_sample": latency_ms,
            "fit_seconds": fit_seconds,
            "selected_params": best_params,
        }
        comparison_rows.append(row)
        trained_pipelines[family] = pipe
        print(
            f"[Color Train] {family:18s} | CV-F1={row['cv_train_macro_f1']:.4f} | "
            f"Val Acc={row['val_accuracy']:.4f} | Macro-F1={row['val_macro_f1']:.4f} | "
            f"BalAcc={row['val_balanced_accuracy']:.4f} | Loss={row['val_log_loss']:.4f}"
        )

    comparison_rows.sort(
        key=lambda r: (r["val_macro_f1"], r["val_balanced_accuracy"], -r["val_log_loss"]),
        reverse=True,
    )
    winner_row = comparison_rows[0]
    winner_family = winner_row["model_family"]
    raw_winner_pipe = trained_pipelines[winner_family]

    calibrated_pipe = _calibrate_on_validation(raw_winner_pipe, X_val, y_val)
    raw_val_loss = float(log_loss(y_val, raw_winner_pipe.predict_proba(X_val), labels=list(range(len(le.classes_)))))
    cal_val_loss = float(log_loss(y_val, calibrated_pipe.predict_proba(X_val), labels=list(range(len(le.classes_)))))
    use_calibrated = cal_val_loss <= raw_val_loss + 0.015
    final_pipeline = calibrated_pipe if use_calibrated else raw_winner_pipe

    t_test = time.perf_counter()
    test_prob = final_pipeline.predict_proba(X_test)
    test_pred = np.argmax(test_prob, axis=1)
    test_latency_ms = round(((time.perf_counter() - t_test) / max(1, len(X_test))) * 1000.0, 4)

    class_names = list(le.classes_)
    test_acc = round(float(accuracy_score(y_test, test_pred)), 4)
    test_top2_acc = round(
        float(top_k_accuracy_score(y_test, test_prob, k=min(2, len(class_names)), labels=list(range(len(class_names))))),
        4,
    )
    test_macro_f1 = round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4)
    test_weighted_f1 = round(float(f1_score(y_test, test_pred, average="weighted", zero_division=0)), 4)
    test_bal_acc = round(float(balanced_accuracy_score(y_test, test_pred)), 4)
    test_prec_macro = round(float(precision_score(y_test, test_pred, average="macro", zero_division=0)), 4)
    test_rec_macro = round(float(recall_score(y_test, test_pred, average="macro", zero_division=0)), 4)
    test_loss = round(float(log_loss(y_test, test_prob, labels=list(range(len(class_names))))), 4)

    per_class_report = classification_report(
        y_test,
        test_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, test_pred, labels=list(range(len(class_names)))).tolist()

    top_features: List[Dict[str, Any]] = []
    winner_clf = raw_winner_pipe.named_steps["clf"]
    if hasattr(winner_clf, "feature_importances_"):
        imps = np.asarray(winner_clf.feature_importances_, dtype=float)
        top_idx = np.argsort(-imps)[:20]
        top_features = [{"feature": feature_cols[i], "importance": round(float(imps[i]), 5)} for i in top_idx]
    elif hasattr(winner_clf, "coef_"):
        imps = np.mean(np.abs(np.asarray(winner_clf.coef_, dtype=float)), axis=0)
        top_idx = np.argsort(-imps)[:20]
        top_features = [{"feature": feature_cols[i], "importance": round(float(imps[i]), 5)} for i in top_idx]

    class_mapping = {
        cls: {
            "hex": CANONICAL_COLOR_META.get(cls, {}).get("hex", "#6E7485"),
            "bestfitName": CANONICAL_COLOR_META.get(cls, {}).get("bestfitName", cls),
        }
        for cls in class_names
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "model_version": model_version,
        "model_family": winner_family,
        "calibrated": use_calibrated,
        "calibration_method": "sigmoid" if use_calibrated else "none",
        "trained_at": trained_at,
        "num_features": len(feature_cols),
        "feature_names": feature_cols,
        "classes": class_names,
        "class_mapping": class_mapping,
        "confidence_review_threshold": CONFIDENCE_REVIEW_THRESHOLD,
        "split_counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "test_metrics": {
            "accuracy": test_acc,
            "top2_accuracy": test_top2_acc,
            "macro_f1": test_macro_f1,
            "weighted_f1": test_weighted_f1,
            "balanced_accuracy": test_bal_acc,
            "precision_macro": test_prec_macro,
            "recall_macro": test_rec_macro,
            "log_loss": test_loss,
            "inference_ms_per_sample": test_latency_ms,
        },
        "training_config": {
            "random_seed": RANDOM_SEED,
            "split_strategy": "stratified_group_70_15_15",
            "group_column": "dup_group_id",
            "preprocessing": "StandardScaler(train_only inside sklearn Pipeline)",
            "class_imbalance_handling": "balanced_class_weights",
            "cv_folds": 3,
            "selection_metric": "val_macro_f1",
            "xgboost_available": HAS_XGBOOST,
        },
    }

    # Save single self-contained joblib bundle AND metadata.json
    artifact_bundle = {
        "pipeline": final_pipeline,
        "label_encoder": le,
        "class_mapping": class_mapping,
        "feature_names": feature_cols,
        "metadata": metadata,
    }
    model_file = models_root / COLOR_MODEL_PATH.name
    meta_file = models_root / COLOR_METADATA_PATH.name
    joblib.dump(artifact_bundle, model_file)
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save test predictions alongside raw_shade for difficult color-pair diagnostics
    test_pred_df = pd.DataFrame(
        {
            "id": merged["id"].iloc[test_idx].values,
            "raw_shade": merged["raw_shade"].iloc[test_idx].values,
            "true_color": le.inverse_transform(y_test),
            "pred_color": le.inverse_transform(test_pred),
            "top_prob": np.max(test_prob, axis=1),
        }
    )
    test_pred_df.to_csv(models_root / "test_predictions.csv", index=False)

    evaluation_metrics = {
        "generated_at": trained_at,
        "model_version": model_version,
        "winner_family": winner_family,
        "calibrated": use_calibrated,
        "validation_log_loss_raw": round(raw_val_loss, 4),
        "validation_log_loss_calibrated": round(cal_val_loss, 4),
        "model_comparison": comparison_rows,
        "test_metrics": metadata["test_metrics"],
        "per_class_test_report": per_class_report,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": cm,
        "top_features": top_features,
        "split_class_counts": {
            "train": dict(Counter(merged["canonical_color"].iloc[train_idx])),
            "val": dict(Counter(merged["canonical_color"].iloc[val_idx])),
            "test": dict(Counter(merged["canonical_color"].iloc[test_idx])),
        },
    }
    (models_root / "evaluation_metrics.json").write_text(
        json.dumps(evaluation_metrics, indent=2), encoding="utf-8"
    )
    return evaluation_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BestFit supervised shirt color classifier.")
    parser.add_argument("--version", default="bestfit-color-classifier-v1")
    args = parser.parse_args()
    metrics = train_color_model(model_version=args.version)
    tm = metrics["test_metrics"]
    print(
        f"[Color Train] Saved {COLOR_MODEL_PATH.name} ({metrics['winner_family']}, calibrated={metrics['calibrated']}). "
        f"Test Acc={tm['accuracy']:.4f}, Top2={tm['top2_accuracy']:.4f}, Macro-F1={tm['macro_f1']:.4f}, "
        f"BalAcc={tm['balanced_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
