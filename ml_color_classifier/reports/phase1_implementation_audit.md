# Phase 1 — Existing BestFit Implementation Audit

## 1. Audited Components in Existing Codebase

1. **Current Garment Upload Workflow (`/src/pages/AddGarmentPage.tsx`)**:
   - Supports drag-and-drop, file upload, and environment camera capture (`handleFiles`, max 8 queued files).
   - Calls `processGarmentImageFile(file)` from `/src/lib/imageProcessing.ts`, then sends `processedDataUrl` + local CIELAB color hints (`detectedPrimaryName`, `detectedPrimaryHex`, `detectedSecondaryNames`) to `analyzeGarmentImageApi()` in `/src/services/apiClient.ts`.
   - Presents editable review form (`name`, `category`, `subcategory`, `primaryColor`, `primaryColorHex`, `pattern`, `fabricType`, `fabricWeight`, `formality`, `seasons`, `washAfterWears`, `description`) before calling `createGarment()` in `/src/services/bestfitStore.ts`.

2. **Existing Canvas Image Processing (`/src/lib/imageProcessing.ts`, `/src/lib/colorScience.ts`)**:
   - `decodeWithOrientation()` handles EXIF orientation via `createImageBitmap(file, { imageOrientation: 'from-image' })`.
   - `assessImageQuality()` measures resolution, mean luminance, luminance std dev, Sobel-like edge contrast, and highlight/shadow clipping.
   - Resizes preview to `maxDim = 640`, preserves `originalDataUrl` alongside `processedDataUrl`.

3. **Existing Flood-Fill Segmentation (`/src/lib/imageProcessing.ts`)**:
   - `segmentGarmentPixels()` samples 2px perimeter ring in CIELAB, checks `borderVariance` and `centerContrast`, runs adaptive-threshold edge-barrier flood fill, and flags `'failed'` or `'low_contrast_warning'` on low-contrast (`white-on-white`, `black-on-dark`), cluttered (`borderVariance > 26`), or boundary-touching images.

4. **Existing Color Extraction & 18-Color Reference Palette (`/src/lib/colorScience.ts`)**:
   - `extractDominantColorsFromPixels()` performs `k=4` CIELAB k-means clustering on unmasked foreground pixels and maps centroids to `NAMED_PALETTE_18` (`Black`, `Charcoal`, `Slate Grey`, `White`, `Cream`, `Beige`, `Camel`, `Brown`, `Midnight Navy`, `Denim Blue`, `Sky Blue`, `Olive`, `Forest Green`, `Burgundy`, `Terracotta`, `Lavender`, `Blush Pink`, `Mustard`) via `ciede2000`.

5. **Current Garment Database Fields & Storage (`/src/types/bestfit.ts`, `/src/services/bestfitStore.ts`, `/firebase-blueprint.json`, `/firestore.rules`)**:
   - `Garment` stores `primaryColor`, `primaryColorHex`, `secondaryColors`, `aiConfidence`, `aiSource`, plus `status`, `wearCount`, `wearsSinceWash`, `washAfterWears`, etc.
   - `GarmentImageDoc` (`users/{uid}/garment_images/{garmentId}`) stores compressed `originalDataUrl`, `processedDataUrl`, and `bgRemovalApplied`.

6. **Existing Express API Routes (`/server.ts`)**:
   - `GET /api/health`
   - `POST /api/vision/segment` (optional `REMBG_API_URL`)
   - `POST /api/wardrobe/analyze-image` (currently sends image to Gemini Vision for garment attributes; color prediction will be stripped from LLM responsibility and served by custom ML / deterministic fallback)
   - `POST /api/personalization/skin-analysis` (Gemini Vision skin undertone — **unchanged**)
   - `GET /api/weather/current` (OpenWeather / Open-Meteo — **unchanged**)
   - `POST /api/outfits/explain` (Gemini styling prose — **unchanged**)

7. **Existing Outfit Recommendation & Laundry Features (`/src/lib/colorHarmony.ts`, `/src/services/*`, `/src/pages/*`)**:
   - `evaluateColorHarmony()`, `computeOutfitScore()`, `generateOutfitRecommendations()`, laundry batches, wear history, mood check-ins, and analytics — **preserved intact**.

---

## 2. Replacement, Reuse, and Integration Architecture

| Component | Decision | Action |
|---|---|---|
| **Garment Color Prediction** | **Replace Gemini/LLMs** | Remove LLM color prediction responsibility from shirt/garment color pipeline; call Express `POST /api/wardrobe/predict-color` -> Python FastAPI `POST /predict/color` backed by trained classical ML model (`bestfit-color-classifier-v1`). |
| **Unrelated Gemini Tasks** | **Reuse / Preserve** | Keep Gemini for non-color garment attributes (`category`, `formality`, `pattern`, `seasons`, `description`), skin undertone, and outfit styling explanations. Express overrides/protects color fields with custom ML predictions + Canvas deterministic fallback. |
| **Canvas Flood-Fill & Quality Assessment** | **Reuse as Deterministic Fallback** | Keep `assessImageQuality()`, `segmentGarmentPixels()`, and `extractDominantColorsFromPixels()` in `/src/lib/imageProcessing.ts` as offline/low-confidence deterministic fallback when FastAPI ML service is offline. |
| **18-Color Palette & Garment Schema** | **Extend Compatibly** | Map controlled ML color taxonomy (`Black`, `Blue`, `White`, `Grey`, `Beige`, `Brown`, `Green`, `Red`, `Pink`, `Purple`, `Yellow`, `Orange` + shade mapping to BestFit's existing palette) while adding backward-compatible optional fields on `Garment`: `colorModelVersion`, `colorMethod`, `colorConfidence`, `colorUserCorrected`, `colorPredictedAt`, `secondaryColorDetails`, `classProbabilities`, `colorReviewRequired`. |
| **User Color Correction Feedback** | **New Subcollection** | Add `users/{uid}/color_corrections/{correctionId}` (consent-flagged `consentForTraining: boolean`) in Firestore + `firebase-blueprint.json` + hardened `firestore.rules` so offline retraining can export verified user corrections safely. |
| **Express <-> Python FastAPI Bridge** | **Server-to-Server Only** | Frontend talks only to Express `/api/wardrobe/predict-color`, `/api/wardrobe/color-model-status`, and `/api/wardrobe/analyze-image`. Express validates inputs, proxies to `ML_COLOR_API_URL` (`http://127.0.0.1:8001` default), validates the response schema, and returns structured predictions to React. |
