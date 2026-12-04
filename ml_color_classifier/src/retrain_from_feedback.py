"""Phase 10 — Controlled Offline Retraining from User-Consented Color Corrections & Rollback."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imagehash
import pandas as pd
from PIL import Image

from .config import (
    CANONICAL_COLORS,
    MAX_ASPECT_RATIO,
    MIN_IMAGE_DIM,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_TO_CANONICAL_COLOR,
    REPORTS_DIR,
    VERSIONS_DIR,
)
from .features import FEATURE_NAMES, extract_features_from_rgb
from .predictor import decode_image_bytes_to_rgb
from .train import train_and_evaluate

DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)$")


def _normalize_feedback_color(raw_color: str) -> Optional[str]:
    clean = " ".join(str(raw_color or "").strip().split())
    if clean in CANONICAL_COLORS:
        return clean
    return RAW_TO_CANONICAL_COLOR.get(clean.lower())


def _load_feedback_records(feedback_json_path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(feedback_json_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("corrections"), list):
        return payload["corrections"]
    raise ValueError("Feedback JSON must be a list or { corrections: [...] }.")


def validate_and_extract_feedback(
    records: List[Dict[str, Any]],
    existing_ids: set[str],
    staging_img_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    staging_img_dir.mkdir(parents=True, exist_ok=True)
    feat_rows: List[Dict[str, Any]] = []
    lbl_rows: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for idx, rec in enumerate(records):
        cid = str(rec.get("id") or f"fb_{idx:05d}")
        if not rec.get("consentForTraining", False):
            rejected.append({"id": cid, "reason": "missing_training_consent"})
            continue

        corrected = _normalize_feedback_color(str(rec.get("correctedColor") or ""))
        if corrected is None:
            rejected.append({"id": cid, "reason": f"invalid_corrected_color:{rec.get('correctedColor')}"})
            continue

        try:
            if rec.get("imagePath") and Path(str(rec["imagePath"])).exists():
                raw_bytes = Path(str(rec["imagePath"])).read_bytes()
            elif isinstance(rec.get("imageDataUrl"), str):
                m = DATA_URL_RE.match(rec["imageDataUrl"].strip())
                if not m:
                    raise ValueError("invalid_data_url")
                raw_bytes = base64.b64decode(m.group(2), validate=True)
            else:
                raise ValueError("missing_image_source")

            md5 = hashlib.md5(raw_bytes).hexdigest()
            if md5 in seen_hashes:
                rejected.append({"id": cid, "reason": "duplicate_feedback_image"})
                continue
            seen_hashes.add(md5)

            rgb = decode_image_bytes_to_rgb(raw_bytes)
            h, w = rgb.shape[:2]
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                raise ValueError(f"dimensions_too_small:{w}x{h}")
            aspect = max(w / max(h, 1), h / max(w, 1))
            if aspect > MAX_ASPECT_RATIO:
                raise ValueError(f"invalid_aspect_ratio:{aspect:.2f}")
            if float(rgb.std()) < 1.5:
                raise ValueError("degenerate_flat_image")

            saved_path = staging_img_dir / f"{cid}.jpg"
            Image.fromarray(rgb).save(saved_path, format="JPEG", quality=92)
            phash_val = str(imagehash.phash(Image.fromarray(rgb)))

            extracted = extract_features_from_rgb(rgb, allow_grabcut=True)
            sample_id = f"fb_{cid}"
            if sample_id in existing_ids:
                sample_id = f"fb_{cid}_{md5[:6]}"

            feat_rows.append({"id": sample_id, **{k: float(v) for k, v in zip(FEATURE_NAMES, extracted.vector)}})
            lbl_rows.append(
                {
                    "id": sample_id,
                    "canonical_color": corrected,
                    "raw_shade": str(rec.get("correctedColor") or corrected),
                    "articleType": str(rec.get("articleType") or "UserCorrection"),
                    "dup_group_id": f"fb_grp_{phash_val[:8]}",
                    "image_path": str(saved_path),
                    "bg_method": extracted.segmentation.bg_method,
                    "fg_ratio": extracted.segmentation.fg_ratio,
                    "segmentation_ok": extracted.segmentation.segmentation_ok,
                }
            )
        except Exception as exc:
            rejected.append({"id": cid, "reason": str(exc)})

    return feat_rows, lbl_rows, rejected


def promote_version(version_name: str, models_dir: Path = MODELS_DIR) -> None:
    src_dir = models_dir / "versions" / version_name
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Model version directory does not exist: {src_dir}")

    required_files = [
        "model.joblib",
        "scaler.joblib",
        "label_encoder.joblib",
        "class_mapping.json",
        "feature_names.json",
        "model_metadata.json",
        "training_config.json",
        "evaluation_metrics.json",
    ]
    for fname in required_files:
        if not (src_dir / fname).exists():
            raise FileNotFoundError(f"Incomplete version bundle ({version_name}): missing {fname}")

    for fname in required_files:
        shutil.copy2(src_dir / fname, models_dir / fname)
    (models_dir / "active_version.txt").write_text(version_name, encoding="utf-8")


def retrain_from_feedback(
    feedback_json_path: Path,
    candidate_version: Optional[str] = None,
    min_macro_f1_delta: float = -0.005,
    min_accuracy_delta: float = -0.005,
    auto_promote: bool = True,
) -> Dict[str, Any]:
    base_feat_path = PROCESSED_DIR / "features.csv"
    base_lbl_path = PROCESSED_DIR / "labels.csv"
    if not (base_feat_path.exists() and base_lbl_path.exists()):
        raise FileNotFoundError("Base processed dataset not found. Run Phase 4+5 first.")

    base_feat_df = pd.read_csv(base_feat_path, dtype={"id": str})
    base_lbl_df = pd.read_csv(base_lbl_path, dtype={"id": str, "dup_group_id": str})
    existing_ids = set(base_feat_df["id"].astype(str))

    records = _load_feedback_records(feedback_json_path)
    staging_dir = PROCESSED_DIR / "feedback_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    fb_feat_rows, fb_lbl_rows, rejected = validate_and_extract_feedback(
        records, existing_ids, staging_dir / "images"
    )

    if len(fb_feat_rows) == 0:
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "skipped_no_valid_feedback",
            "total_feedback_records": len(records),
            "accepted_feedback_records": 0,
            "rejected_feedback_records": len(rejected),
            "rejected_reasons": rejected,
            "promoted": False,
        }
        (REPORTS_DIR / "retrain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    merged_feat = pd.concat([base_feat_df, pd.DataFrame(fb_feat_rows)], ignore_index=True)
    merged_lbl = pd.concat([base_lbl_df, pd.DataFrame(fb_lbl_rows)], ignore_index=True)

    staged_feat_csv = staging_dir / "features_with_feedback.csv"
    staged_lbl_csv = staging_dir / "labels_with_feedback.csv"
    merged_feat.to_csv(staged_feat_csv, index=False)
    merged_lbl.to_csv(staged_lbl_csv, index=False)

    version = candidate_version or f"bestfit-color-classifier-fb-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    candidate_stage_dir = staging_dir / "candidate_model"
    if candidate_stage_dir.exists():
        shutil.rmtree(candidate_stage_dir)
    candidate_stage_dir.mkdir(parents=True, exist_ok=True)

    active_eval_path = MODELS_DIR / "evaluation_metrics.json"
    active_metrics = json.loads(active_eval_path.read_text(encoding="utf-8"))["test_metrics"] if active_eval_path.exists() else None
    active_version = (MODELS_DIR / "active_version.txt").read_text(encoding="utf-8").strip() if (MODELS_DIR / "active_version.txt").exists() else None

    candidate_eval = train_and_evaluate(
        features_csv=staged_feat_csv,
        labels_csv=staged_lbl_csv,
        model_version=version,
        output_dir=candidate_stage_dir,
    )
    cand_tm = candidate_eval["test_metrics"]

    passed_gate = True
    gate_reason = "no_existing_production_model"
    if active_metrics is not None:
        f1_delta = cand_tm["macro_f1"] - active_metrics["macro_f1"]
        acc_delta = cand_tm["accuracy"] - active_metrics["accuracy"]
        passed_gate = (f1_delta >= min_macro_f1_delta) and (acc_delta >= min_accuracy_delta)
        gate_reason = f"macro_f1_delta={f1_delta:+.4f}, accuracy_delta={acc_delta:+.4f}"

    dest_version_dir = VERSIONS_DIR / version
    dest_version_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_version_dir.exists():
        shutil.rmtree(dest_version_dir)
    shutil.copytree(candidate_stage_dir / "versions" / version, dest_version_dir)

    promoted = False
    if passed_gate and auto_promote:
        promote_version(version, MODELS_DIR)
        promoted = True

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "promoted" if promoted else ("validated_not_promoted" if passed_gate else "rejected_by_gate"),
        "candidate_version": version,
        "previous_active_version": active_version,
        "total_feedback_records": len(records),
        "accepted_feedback_records": len(fb_feat_rows),
        "rejected_feedback_records": len(rejected),
        "rejected_reasons": rejected,
        "previous_test_metrics": active_metrics,
        "candidate_test_metrics": cand_tm,
        "passed_validation_gate": passed_gate,
        "gate_reason": gate_reason,
        "promoted": promoted,
    }
    (REPORTS_DIR / "retrain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled retraining & rollback for BestFit custom ML color classifier.")
    parser.add_argument("--feedback-json", type=str, help="Path to exported user-consented color corrections JSON.")
    parser.add_argument("--version", type=str, default=None, help="Candidate model version tag.")
    parser.add_argument("--no-promote", action="store_true", help="Evaluate candidate without promoting to active model.")
    parser.add_argument("--rollback", type=str, default=None, help="Rollback active model to a saved version name.")
    args = parser.parse_args()

    if args.rollback:
        promote_version(args.rollback, MODELS_DIR)
        print(f"[Phase 10] Rolled back active model to version: {args.rollback}")
        return

    if not args.feedback_json:
        parser.error("Provide --feedback-json or --rollback.")

    rep = retrain_from_feedback(
        Path(args.feedback_json),
        candidate_version=args.version,
        auto_promote=not args.no_promote,
    )
    print(f"[Phase 10] Retrain status={rep['status']} | accepted={rep['accepted_feedback_records']} | promoted={rep['promoted']}")


if __name__ == "__main__":
    main()
