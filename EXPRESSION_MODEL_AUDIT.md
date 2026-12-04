# EXPRESSION MODEL AUDIT

## Dataset

- Kaggle: `msambare/fer2013`
- Manifest license: Open Database + database contents
- Raw images: 35,887
- Cleaned images: 33,986
- Quarantine rows: 1,901
- Split: 14,049 train / 9,608 validation / 10,329 test
- 7 classes

Class support is highly imbalanced. Cleaned counts range from 460 Disgust to 8,796 Happy.

## Preprocessing

1. YuNet/OpenCV face detection
2. Optional Haar fallback
3. 48×48 crop
4. CLAHE normalization
5. 800 HOG values
6. 160 spatial uniform-LBP values
7. 15 regional intensity/gradient/symmetry values

## Training

RBF SVM won against Logistic Regression, Random Forest, KNN and HistGradientBoosting. A PCA and StandardScaler are inside the fitted pipeline.

Holdout metrics:

- Accuracy: 50.40%
- Macro F1: 45.74%
- Weighted F1: 49.56%
- Balanced accuracy: 43.78%
- Macro precision: 52.47%
- Macro recall: 43.78%
- Log loss: 1.3115
- Reported latency: 4.6119 ms/sample

Weakest class: Fear F1 29.62%; Happy is strongest at 71.72%.

## Artifact

- `bestfit-ml/models/expression/bestfit_expression_classifier.joblib`
- Verified load
- 975 features
- Size: 20.737 MB
- Not calibrated

## Verification

**VERIFIED:** a uniform blank 180×180 JPEG returned no face, no confidence, uncertain status and warnings in 160.99 ms through Express.

**NOT VERIFIED:** real happy/sad/angry/surprise/fear/disgust/occlusion/head-angle browser tests.

The UI explicitly treats output as visible expression rather than internal emotional state and requires manual mood selection.
