# COLOR MODEL AUDIT

## Dataset

- Kaggle: `paramaggarwal/fashion-product-images-small`
- License: MIT
- 44,446 catalog rows
- 44,441 archive images
- 14,950 upper-body rows
- 14,947 present images
- 14,227 cleaned rows
- 723 quarantined rows
- 13 classes
- Split: 5,732 train, 4,324 validation, 4,171 test

## Cleaning

`src/color_model/clean_dataset.py` normalizes labels, rejects missing/multicolor/unmapped labels, validates image files, hashes images, removes exact/near duplicates and creates split manifests.

**VERIFIED:** manifests and cleaned/processed files exist.
**NOT VERIFIED:** independent review of every quarantined image and duplicate pair.

## Feature vector

The fixed vector contains 136 features: RGB moments, circular HSV moments, CIELAB moments/chroma, RGB/HSV/Lab histograms, K-means cluster colors/ratios/distances, multicolor indicators, texture statistics and segmentation ratios.

## Training

XGBoost won among Logistic Regression, KNN, RBF SVM, Random Forest, HistGradientBoosting and XGBoost.

Holdout metrics:

- Accuracy: 73.77%
- Top-2 accuracy: 87.03%
- Macro F1: 66.28%
- Weighted F1: 73.72%
- Macro precision: 66.34%
- Macro recall: 66.36%
- Log loss: 0.9283
- Reported test latency: 0.0772 ms/sample

Per-class weak spots include Beige (43.97%), Brown (41.12%), Maroon (37.50%) and Grey (62.97%). Probabilities are not calibrated.

## Artifact

- `bestfit-ml/models/color/bestfit_color_classifier.joblib`
- Verified load
- Pipeline: sklearn Pipeline
- Classes and feature names match metadata
- Size: 7.904 MB

## Prediction trace

**VERIFIED:** synthetic 160×160 blue shirt with light background:

- Predicted canonical: Blue
- BestFit shade: Denim Blue
- Detected hex: `#234896`
- Confidence: 99.51%
- Segmentation: success, `hybrid_lab_edge`
- Foreground ratio: 82.04%
- Model latency: 72.59 ms
- HTTP wall time: 1.583 seconds

The confidence threshold is 55% but uncertainty is determined from confidence, ambiguity, dark brown ambiguity, segmentation and multicolor review rules.
