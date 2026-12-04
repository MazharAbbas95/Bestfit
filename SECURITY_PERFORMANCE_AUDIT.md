# SECURITY AND PERFORMANCE AUDIT

## Security observations

1. Express API routes do not require authenticated Firebase sessions.
2. Python ML service has no route authentication; `BESTFIT_ML_SECRET` is unused.
3. Image and ML endpoints are same-origin/loopback by deployment choice, but remain public if deployed exposed.
4. 10 MB Express JSON limit and 6–8 MB route limits mitigate payload abuse only partially.
5. Gemini and weather keys are server-side environment variables.
6. Public Firebase config is paired with owner-scoped, verified-email Firestore rules.
7. Malformed JSON reaches body-parser and returns HTML stack details.
8. Face images are transient by API design, but the frontend has garment image persistence behavior for wardrobe images.
9. Joblib loading uses serialization/deserialization and requires trusted artifact provenance.

**NOT VERIFIED:** live Firebase rules and deployed network perimeter.

## Measured performance

- Frontend build: 31.25 seconds
- Frontend bundle: 431.59 kB gzip / 1.509 MB uncompressed main chunk
- Python tests: 128.57 seconds
- Synthetic Express color request: 1.583 seconds wall time
- Color model latency: 72.59 ms
- No-face expression latency: 160.99 ms
- Expression holdout per-sample latency: 4.6119 ms

## Bottlenecks

- Cold sidecar startup and model loading
- Full base64 image payload over Express/FastAPI
- Optional two-stage garment processing
- Large frontend bundle
- XGBoost/predictive feature extraction and segmentation
