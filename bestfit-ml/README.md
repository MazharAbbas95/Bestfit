# BestFit — Three-System Custom AI & Computer Vision (`bestfit-ml`)

Independent Python machine learning and OpenCV computer vision package integrated into the BestFit Express + React + Firestore application with **zero paid external APIs**.

## Three Independent Systems

1. **System 1 — Custom Shirt Color Classifier (`src/color_model/`)**
   - Dataset: Kaggle `paramaggarwal/fashion-product-images-small` (MIT License, upper-body garments).
   - Pipeline: Acquisition -> SHA-256 + perceptual-hash deduplication & quarantine -> Garment-region segmentation -> 109-feature RGB/HSV/CIELAB/K-means/texture vector -> Group-stratified 70/15/15 split -> Multi-algorithm comparison + probability calibration -> `models/color/bestfit_color_classifier.joblib`.
2. **System 2 — Custom Facial Expression Classifier (`src/expression_model/`)**
   - Dataset: Kaggle `msambare/fer2013` (Open Database, 7 expressions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral).
   - Pipeline: Acquisition -> Validation & deduplication -> OpenCV YuNet (`FaceDetectorYN`) face detection & quality checks -> HOG + Spatial Uniform LBP + regional stats -> PCA + classical ML comparison -> `models/expression/bestfit_expression_classifier.joblib`.
   - Ethics & Privacy: Transient in-memory processing only; raw user face images are never saved or logged, and expression output never overrides manual mood selection.
3. **System 3 — OpenCV Garment Image Intelligence (`src/opencv_engine/`)**
   - Shared across live camera capture, file upload, and existing wardrobe image reprocessing.
   - Performs EXIF orientation correction, image quality analysis, hybrid CIELAB border + edge saliency + GrabCut background separation, manual crop override, contour/geometry measurement, and dominant/secondary HEX color-region extraction.

## Training & Reproducibility Commands

Run from `bestfit-ml/`:

```bash
# System 1: Color Classifier
python -m src.color_model.kaggle_download
python -m src.color_model.clean_dataset
python -m src.color_model.feature_extraction
python -m src.color_model.train
python -m src.color_model.evaluate

# System 2: Facial Expression Classifier
python -m src.expression_model.kaggle_download
python -m src.expression_model.clean_dataset
python -m src.expression_model.feature_extraction
python -m src.expression_model.train
python -m src.expression_model.evaluate

# Local garment category fallback and shoe detector
python -m src.api.category_fallback
```

The local fallback trains an independent Shoes-vs-other detector with balanced, shoe-type-stratified examples. At inference it checks the uploaded image, segmented crop, and soft-masked crop; a Shoes override is allowed only at confidence 0.60 or higher, and the detector is enabled only when its held-out precision is at least 0.95 and recall at least 0.90. These validation metrics do not guarantee accuracy on every real-world photo.

## FastAPI Inference Service

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8001 --workers 1
```

Endpoints (proxied securely through BestFit's Express server):
- `POST /api/ml/image/process`
- `POST /api/ml/color/predict`
- `POST /api/ml/expression/predict`
- `GET /api/ml/health`
- `GET /api/ml/models/status`

## Automated Tests

```bash
python -m pytest -v tests
```
