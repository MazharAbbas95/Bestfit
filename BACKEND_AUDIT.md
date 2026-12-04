# BACKEND AUDIT

## Server

`server.ts` creates Express on port 3000, reads environment with `dotenv`, provides Vite middleware in development and static `dist/` in production, starts/monitors a FastAPI sidecar, and exposes ML and external integration routes.

**VERIFIED:** server and ML sidecar launched and health endpoints responded.

## Endpoint inventory

| Endpoint | Method | Purpose | Auth | Status |
|---|---|---|---|---|
| `/api/health` | GET | Aggregate health and model verification | None | Verified |
| `/api/ml/health` | GET | FastAPI ML health | None | Verified |
| `/api/ml/models/status` | GET | Model/artifact status | None | Verified |
| `/api/ml/image/process` | POST | OpenCV processing | None | Implemented |
| `/api/ml/color/predict` | POST | Custom color prediction | None | Verified synthetic |
| `/api/ml/expression/predict` | POST | Expression prediction | None | Verified no-face |
| `/api/wardrobe/color-model-status` | GET | Color model status/metrics | None | Verified |
| `/api/wardrobe/predict-color` | POST | Custom color API | None | Implemented |
| `/api/vision/segment` | POST | Optional rembg segmentation | None | Not configured |
| `/api/wardrobe/analyze-image` | POST | Color + taxonomy attributes | None | Gemini absent; local fallback available |
| `/api/personalization/skin-analysis` | POST | Skin/undertone analysis | None | Implemented |
| `/api/weather/current` | GET | OpenWeather/Open-Meteo | None | Not live-tested |
| `/api/outfits/explain` | POST | Optional Gemini commentary | None | Not live-tested |

## ML integration

FastAPI URL defaults to `http://127.0.0.1:8001`. Express probes `/api/ml/health`, starts local Uvicorn if absent, waits for readiness, and forwards JSON. Timeouts are 1.2–10 seconds depending on route.

**VERIFIED:** valid synthetic blue HTTP call through Express reached FastAPI and returned custom ML fields.
**VERIFIED:** no-face expression request returned a structured no-face response.

## Security findings

- No Express auth middleware.
- No FastAPI shared-secret/header enforcement.
- No explicit CORS policy.
- 10 MB JSON limit plus route-specific size checks.
- Malformed JSON produces body-parser HTML stack output rather than a BestFit JSON error.

## Invalid requests

Short `imageDataUrl` values return HTTP 400. Malformed JSON returned HTTP 400 with HTML stack details.
