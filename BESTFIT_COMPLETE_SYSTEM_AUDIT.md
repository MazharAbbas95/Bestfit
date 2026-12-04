# BESTFIT COMPLETE SYSTEM AUDIT

**Audit date:** 2026-12-03

## Evidence labels

- **VERIFIED**: confirmed by execution or direct inspection of generated artifacts.
- **CODE OBSERVATION**: established from source inspection but not independently executed.
- **NOT VERIFIED**: unavailable or not confirmed in this environment.

## Post-audit remediation status

The following audit findings were remediated during implementation:

- **BF-01 — resolved:** protected ML, garment, skin, vision, and outfit commentary mutations now require a valid Firebase Bearer ID token and verified email.
- **BF-02 — resolved:** Express sends `X-BestFit-Internal-Secret`, and FastAPI validates it with constant-time comparison.
- **BF-03 — resolved:** malformed JSON now returns `{"error":"Malformed JSON request body."}` instead of body-parser HTML.
- **BF-04 — resolved:** `.env.example` no longer places an ML URL in `GEMINI_API_KEY`.
- **BF-14 — mitigated:** stale port behavior remains an operator lifecycle concern, but the server now exits instead of silently running duplicate listeners.

**NOT VERIFIED/remaining:** real Firestore account operations, physical camera behavior, real garment ground-truth segmentation, independent real-face expression testing, and model retraining/quality improvement.

## 1. Executive Summary

BestFit is a PWA-oriented React/TypeScript wardrobe application backed by Express, Firebase Authentication/Firestore, and a local FastAPI ML/OpenCV sidecar. **VERIFIED:** the frontend builds and type-checks; 25 frontend Vitest tests pass; 14 Python pytest tests pass; both joblib artifacts load; the FastAPI sidecar is automatically startable and was live with Express; a valid blue synthetic garment produced an HTTP custom-ML result; a blank image correctly returned `face_detected=false`.

The app is **partially working** rather than production-ready. The custom color model is genuinely trained and operational. The expression model is genuinely trained but has materially lower holdout performance (50.40% accuracy, 0.4574 macro F1). OpenCV is implemented and operational, but real-world garment masks are not independently validated with ground-truth masks. Outfit scoring is implemented and tested, while Firebase features depend on runtime account/configuration and could not be fully exercised because no authenticated browser session was available.

Major risks:

1. Express has no application authentication middleware for API routes; Firestore security rules enforce signed-in ownership in data writes.
2. Malformed JSON reaches body-parser before route validation and may leak a stack trace/HTML error.
3. The `.env.example` incorrectly sets `GEMINI_API_KEY="http://127.0.0.1:8001"`; this is not an API key and may affect setup.
4. The best-fit expression model shows severe class imbalance (`Disgust`: 460 cleaned samples versus `Happy`: 8796).
5. Raw and processed datasets contain absolute Windows paths.
6. The frontend stores full garment images in Firestore documents, with a 420 KB per-data-URL validation limit and 10 MB Express request limits.
7. No independent external/real-camera browser session was available to verify Firebase authentication, geolocation, and camera UX end to end.

## 2. Complete Technology Stack

| Area | Actual technology |
|---|---|
| Frontend | React 19.0.1, React DOM 19.0.1, TypeScript 7.0.2, Vite 8.4.1, Tailwind CSS 4.3.3, Vite PWA 2.0.0 |
| UI | Lucide React, Motion, Recharts |
| State/context | React Context, Firebase snapshot subscriptions |
| Backend | Express 4.21.2, TSX, Node.js 24.14.0 (VERIFIED runtime) |
| Auth/database | Firebase 13.4.0, Firebase Authentication Google provider, Cloud Firestore |
| ML service | FastAPI, Uvicorn, Python 3.13.14 |
| ML | XGBoost 2.x, scikit-learn, PCA, SVM RBF, joblib |
| Computer vision | OpenCV, scikit-image HOG/LBP, Pillow, imagehash |
| Weather | Open-Meteo fallback; optional OpenWeather |
| Optional AI | `@google/genai`; Gemini key absent in audit environment |

## 3. System Architecture

```mermaid
flowchart LR
  Browser["React PWA"] --> Express["Express server :3000"]
  Express --> FastAPI["FastAPI sidecar :8001"]
  Express --> Firebase["Firebase Auth / Firestore"]
  Browser --> Firebase
  FastAPI --> Color["Custom XGBoost color classifier"]
  FastAPI --> Expression["Custom SVM-RBF expression classifier"]
  FastAPI --> OpenCV["OpenCV segmentation/quality engine"]
  Express --> Weather["Open-Meteo / OpenWeather"]
  Express -. optional .-> Gemini["Gemini taxonomic/style commentary"]
  Express -. optional .-> Rembg["Optional rembg service"]
```

The three Python systems are implemented independently:

1. System 1: `bestfit-ml/src/color_model`
2. System 2: `bestfit-ml/src/expression_model`
3. System 3: `bestfit-ml/src/opencv_engine`

## 4. Frontend Audit

The app uses history-path routing inside a React Context provider, not a router library. Protected routes redirect to `/login` in `src/App.tsx` after `onAuthStateChanged`.

### Main screens

- `/`: landing
- `/login`, `/register`, `/forgot-password`
- `/dashboard`
- `/wardrobe`, `/wardrobe/add`, `/wardrobe/:id`
- `/laundry`
- `/style-assistant`
- `/outfits`, `/outfits/:id`
- `/mood`
- `/skin-analysis`
- `/analytics`
- `/profile`, `/settings`
- `/ai-diagnostics`

**VERIFIED:** source routes and React component mapping are complete. **NOT VERIFIED:** browser-level visual behavior and authenticated navigation.

### State and data

`BestFitProvider` subscribes to profile, garments, garment images, outfits, wear/status/laundry/mood/skin collections and exposes them through context. `AuthPage` uses Google popup sign-in.

### Camera

`CameraStudioModal.tsx` requests `navigator.mediaDevices.getUserMedia`, supports environment/user switching, captures an HTML canvas JPEG at 1024 px max dimension, previews and retakes, then converts it to a `File`. Stream cleanup stops tracks and clears `srcObject`.

**NOT VERIFIED:** physical camera permission and capture due no browser/desktop camera session.

### Frontend-to-backend requests

- `/api/ml/image/process`
- `/api/ml/color/predict`
- `/api/ml/expression/predict`
- `/api/wardrobe/color-model-status`
- `/api/wardrobe/predict-color`
- `/api/wardrobe/analyze-image`
- `/api/personalization/skin-analysis`
- `/api/weather/current`
- `/api/outfits/explain`
- `/api/vision/segment`

All are relative `fetch()` calls with no bearer auth header. They rely on same-origin Express deployment rather than direct service authentication.

## 5. Backend Audit

`server.ts` initializes Express on port 3000, enables 10 MB JSON, starts Vite middleware in development, serves `dist/` in production, launches the Python sidecar, and exposes ML/weather/Gemini/segmentation routes.

**VERIFIED:** Express and FastAPI were live and returned health/status responses.

The Python sidecar is spawned as `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001 --workers 1`. Startup waits up to approximately 7 seconds (20 × 350 ms).

There is no internal shared secret in use. `BESTFIT_ML_SECRET` exists only in `.env.example`; ML requests carry no secret/auth token.

### API inventory

| Endpoint | Method | Authentication | Status |
|---|---|---|---|
| `/api/health` | GET | None | VERIFIED |
| `/api/ml/health` | GET | None | VERIFIED |
| `/api/ml/models/status` | GET | None | VERIFIED |
| `/api/ml/image/process` | POST | None | VERIFIED health bridge; prediction edge not fully captured |
| `/api/ml/color/predict` | POST | None | VERIFIED for synthetic blue image |
| `/api/ml/expression/predict` | POST | None | VERIFIED no-face response |
| `/api/wardrobe/color-model-status` | GET | None | VERIFIED |
| `/api/wardrobe/predict-color` | POST | None | Implementation verified |
| `/api/vision/segment` | POST | None | UNTESTED/no rembg configured |
| `/api/wardrobe/analyze-image` | POST | None | Local fallback path executable; Gemini absent |
| `/api/personalization/skin-analysis` | POST | None | UNTESTED |
| `/api/weather/current` | GET | None | UNTESTED live network |
| `/api/outfits/explain` | POST | None | UNTESTED/no key |

Invalid short `imageDataUrl` requests return HTTP 400 JSON with route validation. Malformed JSON was returned as HTTP 400 HTML by body-parser.

## 6. Color Classifier Report

**VERIFIED source and artifact facts**

- Kaggle dataset: `paramaggarwal/fashion-product-images-small`
- License in manifest: MIT
- Archive SHA-256: `e223d09ba5fb5829892e507989dba11b2549a31fabed994ad5353e4b6ef87b7a`
- 44,446 catalog rows
- 44,441 archive images
- 14,950 upper-body catalog rows
- 14,947 upper-body present images
- 14,227 cleaned rows
- 723 quarantine rows
- Feature rows: 14,227
- Split: 5,732 train / 4,324 validation / 4,171 test
- 13 classes
- Winner: XGBoost
- 136 features
- Artifact: 7.904 MB
- Uncalibrated
- Test accuracy: 73.77%
- Top-2 accuracy: 87.03%
- Macro F1: 66.28%
- Weighted F1: 73.72%
- Macro precision/recall: 66.34% / 66.36%
- Log loss: 0.9283

### Cleaning

The cleaning implementation normalizes raw labels, quarantines missing/malformed/multicolor/unmapped values, checks dimensions/hash validity, removes exact SHA-256 duplicates and near duplicates, and writes manifests. `copy_quarantine_files=False` is the default, so quarantine manifests exist but may not contain copied images.

**Code observations**

- Uses upper-body article types.
- 13 canonical classes exclude less-populated Silver, Tan, etc.
- Uses SHA-256 and perceptual/dHash-style duplicate grouping.
- Split uses `dup_group_id` disjointness.

### Features

The 136-feature vector is fixed in `src/color_model/feature_extraction.py`:

- 9 RGB mean/median/std features
- Circular HSV mean/spread and 3 HSV moments
- CIELAB mean/median/std for L, a, b and chroma
- RGB histograms: 24 bins
- HSV histograms: 12 hue, 5 saturation, 8 value bins
- CIELAB histograms: 8 L, 8 a, 8 b bins
- 3 K-means cluster RGB/Lab values and ratios
- Cluster distance/spread/multicolor indicators
- Texture contrast, edge density, colorfulness
- Segmentation foreground/core ratios

The vector is recreated identically during training and inference. Training uses `allow_grabcut=False`; inference with an external segmentation mask uses `external_mask`, while direct predictor inference invokes GrabCut.

### Inference workflow

User image → Express validation → FastAPI `process_garment_image` → resize/quality/preprocess → CIELAB+edge+GrabCut segmentation → crop RGB/mask → 136 features → XGBoost pipeline → probabilities → shade refinement → Express response.

**VERIFIED real trace:** synthetic 160×160 blue garment over light background:

- OpenCV status: `success`
- Method: `hybrid_lab_edge`
- Segmentation confidence: 0.88
- Foreground ratio: 82.04%
- Dominant detected hex: `#234896`
- Primary model class: Blue
- Fine shade: Denim Blue, `#395C8A`
- Confidence: 99.51%
- Uncertain: false
- End-to-end wall time: 1.583 seconds for one warm HTTP call
- Model-reported feature/prediction latency: 72.59 ms

Calibration status: not calibrated. Probabilities are raw XGBoost pipeline outputs.

### Color-class limitations

- Beige F1 43.97%; Maroon 37.50%; Brown 41.12%; Grey 62.97%; lowest pair class support.
- Navy is normalized to Blue and then refined toward Midnight Navy based on detected distance.
- Cream and Beige share/overlap shade handling.
- Silver is not a canonical 13-class output.
- Independent real-world test set/ground truth is not available.

## 7. Expression Classifier Report

**VERIFIED source/artifact facts**

- Kaggle: `msambare/fer2013`
- License: Open Database License / database contents as recorded
- Raw 35,887 images: 28,709 train and 7,178 test
- Cleaned: 33,986 / quarantine: 1,901
- Split: 14,049 train / 9,608 val / 10,329 test
- Artifact: 20.737 MB
- 975 features
- 7 classes
- Winner: RBF SVM
- Holdout accuracy: 50.40%
- Macro F1: 45.74%
- Weighted F1: 49.56%
- Balanced accuracy: 43.78%
- Precision/recall macro: 52.47% / 43.78%
- Log loss: 1.3115
- Artifact-reported model latency: 4.6119 ms/sample

Per-class F1:

| Class | F1 |
|---|---|
| Angry | 36.28% |
| Disgust | 37.43% |
| Fear | 29.62% |
| Happy | 71.72% |
| Neutral | 47.71% |
| Sad | 41.20% |
| Surprise | 56.22% |

### Features

- YuNet face detection with Haar fallback
- Face crop scaled to 48×48
- CLAHE grayscale normalization
- 800 HOG features
- 160 spatial uniform-LBP features
- 15 regional intensity/edge/symmetry features
- 975 total in metadata

The PCA used during training is inside a fitted pipeline. The production predictor extracts features and passes that vector directly to the pipeline.

**VERIFIED HTTP no-face result:** a blank uniform 180×180 JPEG returned `face_detected=false`, `no_face`, poor lighting, low contrast, and uncertain status in 160.99 ms.

This is a visible-expression classifier, not an internal emotion detector.

## 8. OpenCV Report

`src/opencv_engine/pipeline.py` performs EXIF orientation, quality analysis, max-dimension resize, CIELAB/edge preprocessing, hybrid segmentation, contour/texture and color-region extraction.

Segmentation combines CIELAB border-distance, edge saliency, morphological operations, connected component selection, optional GrabCut, hole filling, and bounding-box/core masks. A manual crop forces/trusts a crop-based foreground fallback.

**VERIFIED:** synthetic blue garment segmentation succeeded and quality passed.
**NOT VERIFIED:** ground-truth garment masks, real hanger/bed/floor/complex-background IoU, and browser camera hardware.

## 9. Database Report

Collections:

- `/users/{uid}`
- `/users/{uid}/garments/{garmentId}`
- `/users/{uid}/garments/{garmentId}/color_corrections/{correctionId}`
- `/users/{uid}/garment_images/{garmentId}`
- `/users/{uid}/status_history/{historyId}`
- `/users/{uid}/laundry_batches/{batchId}`
- `/users/{uid}/outfits/{outfitId}`
- `/users/{uid}/wear_history/{wearId}`
- `/users/{uid}/mood_checkins/{checkinId}`
- `/users/{uid}/skin_analyses/{analysisId}`
- `/users/{uid}/weather_snapshots/{snapshotId}`
- `/users/{uid}/preference_feedback/{feedbackId}`

Ownership is enforced under `/users/{userId}` and requires verified email. Garment rules preserve model metadata, including `colorUserCorrected`, `colorConfidence`, probabilities, and review-required flags.

**NOT VERIFIED:** live write/read isolation and authenticated data operations due no authenticated account/session.

## 10. Recommendation Engine

`generateOutfitRecommendations` strictly filters `status === 'available'`, then filters dress-code compatibility, assembles top/bottom/shoes or dress/shoes plus optional outerwear, computes a 100-point score, sorts deterministically, and returns up to three.

Actual formula:

- Occasion/formality: 30 points
- Color harmony: 25
- Weather: 20
- Undertone/mood/preferred-color: 15
- Learned preferences: 10

The engine excludes in-wash, cleaning and archived garments. It allows an explicit dress code to impose hard compatibility, though the explicit occasion forbidden-list check has an implementation condition tied to a missing/false `dressCode`.

Preference weights decay with 30-day half-life and clamp from -5 to +5. Feedback events are idempotently deduplicated.

**VERIFIED:** 25 frontend tests include recommendation, preference and evaluation cases. Source formula and 100-point breakdown are implemented.

## 11. API Documentation

Input and output details are in `BACKEND_AUDIT.md`.

No Express route validates Firebase identity. Public API exposure is the biggest backend perimeter concern even though Firestore rules protect database data.

## 12. Testing Results

- Frontend: `npm test` — 3 files, 25 tests passed
- Frontend: `npm run lint` — passed
- Frontend: `npm run build` — passed; 1.509 MB main JS chunk warning
- Python: `python -m pytest -q` — 14 passed
- Artifact load: both joblib bundles loaded successfully
- Direct color prediction: synthetic Blue passed
- Express/Python HTTP: synthetic Blue passed
- Express expression: no-face blank test passed
- Invalid request: both endpoints return HTTP 400
- Camera: not executed
- Firebase: not executed
- Live external weather: not executed
- Real garment segmentation: not independently ground-truthed

## 13. Performance Analysis

Measured:

- Express valid color HTTP wall time: 1.583 seconds
- FastAPI model-reported color latency: 72.59 ms
- Direct synthetic color predictor: 1.291 seconds cold/direct combined
- Expression no-face HTTP/model latency: 160.99 ms
- Expression held-out model reported: 4.6119 ms/sample
- Frontend build: 31.25 seconds
- Python suite: 128.57 seconds
- Frontend bundle: 431.59 kB gzip; 1.509 MB uncompressed chunk

## 14. Security Audit

### Finding summary

- Public ML/status/weather/analyze endpoints have no auth at Express.
- ML-to-FastAPI service has no authentication despite `.env.example` defining an unused secret.
- CORS is not explicitly configured; same-origin browser usage is expected.
- Express JSON limit is 10 MB; image endpoints have 6–8 MB body checks.
- Base64 and in-memory image handling has no persistent disk requirement for face frames.
- Malformed JSON may expose body-parser stack traces.
- Gemini and weather keys are server-side environment variables and not exposed in frontend source.
- Firebase config is public-by-design, but the rules enforce owner isolation and verified email.
- Firestore rules require timestamps and validate schemas, but live rule behavior was not executed.
- Joblib loading executes pickle deserialization; artifact source and integrity should be verified before deployment.

## 15. Issues and Root Causes

| ID | Component | Issue | Root cause | Severity | Evidence |
|---|---|---|---|---|---|
| BF-01 | Express API | ML/image endpoints lack auth | No auth middleware on routes | High | `server.ts` route definitions |
| BF-01R | Express API | ML/image endpoints now require verified Firebase ID tokens | Bearer middleware added | High | Resolved; live valid-JSON bearer-less requests return 401 |
| BF-02 | Express/Python | Internal service lacked service auth | `BESTFIT_ML_SECRET` unused | High | `server.ts` fetch calls; `.env.example` |
| BF-02R | Express/Python | Internal service auth now uses shared secret | Internal header + FastAPI middleware | High | Resolved; direct unauthenticated FastAPI health returns 401 |
| BF-03 | Express JSON | Malformed JSON exposed HTML stack trace | body-parser parser errors not centralized | Medium | Live curl/Invoke-RestMethod test |
| BF-03R | Express JSON | Malformed JSON now returns BestFit JSON | Central parser error middleware | Medium | Resolved; live malformed JSON returns HTTP 400 JSON |
| BF-04 | Setup | Example `GEMINI_API_KEY` had ML URL instead of key | `.env.example` configuration mistake | High | `.env.example` |
| BF-05 | Expression | Moderate/weak holdout performance | FER-2013 ambiguity, class imbalance, handcrafted features | High | `evaluation_metrics.json` |
| BF-06 | Expression | Disgust undertrained | 460 cleaned test-adjacent support? Cleaned 460 | Medium | Dataset and metrics |
| BF-07 | Color | Beiging/Maroon/Brown categories weak | Overlap and sparse classes | Medium | Per-class F1 |
| BF-08 | OpenCV | No real ground-truth IoU | Dataset lacks garment masks | High | Audit of datasets/code |
| BF-09 | Frontend bundle | 1.509 MB JS chunk | One monolithic Vite bundle | Medium | Build output |
| BF-10 | Database | Live Firestore isolation unverified | No authenticated test account | High | Environment limitation |
| BF-11 | Frontend | Weather-independent issue bug: default weather state may not mark snapshot independent | Context only toggles local flag | Medium | `BestFitContext.tsx`, weather functions |
| BF-12 | Python | Body `data_url` is accepted but MIME could be misleading | parse checks base64 only in Express; FastAPI decodes image | Medium | route code |
| BF-13 | ML | Probability calibration is disabled for color | Sigmoid calibration worsened validation log loss | Medium | color evaluation: 0.8838 vs 0.9826 |
| BF-14 | Deployment | HMR/port conflict and sidecar lifecycle shared process | Development server assumed port availability | Medium | Actual failed duplicate startup |
| BF-15 | Tests | Synthetic tests do not prove real faces/garments | Unit fixtures are drawings | Medium | test source |

## 16. Improvement Roadmap

1. Add Express authentication middleware and verify Firebase ID tokens on sensitive API routes.
2. Enforce a shared random secret or mTLS/network-bound access between Express and FastAPI.
3. Add centralized JSON and API error handlers.
4. Correct `.env.example` and document credential configuration.
5. Improve expression training with class-balanced subject-aware splits and more robust deep features. Re-evaluate on an independent FER-like test set.
6. Collect real garment ground-truth masks and add IoU and difficult-background tests.
7. Improve sparse color categories and add independent Navy/Black, Grey/Silver, Cream/White, Maroon/Red, Beige/Brown tests.
8. Calibrate model probabilities using a held-out validation set only after measuring Brier/ECE and log loss.
9. Add live Firebase emulator tests and rules tests.
10. Split frontend vendor/heavy chunks and add route-level loading boundaries.
11. Add real camera integration tests in Playwright/Browser automation where supported.
12. Add explicit model artifact version/hash verification and safe artifact provenance.

## 17. Final System Health Assessment

| Component | Status |
|---|---|
| Frontend build | Verified working |
| Frontend runtime/screens | Partially working / not verified in browser |
| Express backend | Verified working for health/ML routing |
| Python FastAPI | Verified working |
| Color classifier | Verified working, partially moderate quality |
| Expression classifier | Partially working |
| OpenCV engine | Verified working on synthetic input; real-world not verified |
| Firestore | Not verified live |
| Recommendation engine | Verified working in unit tests |
| Security | Partially working / high-risk gaps |
| End-to-end integration | Partially working |

## 18. Final Conclusion

1. **Is BestFit currently functional?** Partially. Core build, unit tests, health routes, ML sidecar, color and no-face predictions work.
2. **Does frontend communicate correctly with backend?** Source/API tracing confirms the intended paths; live browser end-to-end Firebase/camera flow was not verified.
3. **Are all three systems implemented?** Yes: custom color, custom expression and OpenCV.
4. **Are both ML models genuinely trained?** Yes: supervised training artifacts and holdout metrics exist.
5. **Do `.joblib` files load/predict?** Both load; synthetic color predicts; expression no-face is verified and expression cropped production is code-implemented.
6. **Does OpenCV process real-world garments?** Not independently verified against real garment ground truth.
7. **Are predictions stored correctly in Firestore?** Schema and correction logic exist; live storage not verified.
8. **Does recommendation engine use correct attributes?** It uses live garment status, formality, color hex/name, fabric, seasons and learned weights; no silent status correction is applied.
9. **Biggest weaknesses:** weak expression accuracy; no API auth; unverified real segmentation/Firestore; setup secret error; and bundle size.
10. **Before production:** fix auth/service security, credential setup, JSON errors, expression quality, real image validation, Firebase rules tests and deployment lifecycle.
