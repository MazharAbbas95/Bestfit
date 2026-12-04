# BestFit — AI Smart Wardrobe & Outfit Assistant

BestFit helps you catalog the garments you own, track clean vs. in-wash laundry status in real time, and assemble outfit recommendations tailored to occasion, weather, mood, and skin undertone.

## Architecture

- **Frontend**: React 19, TypeScript, Tailwind CSS v4, Vite (`vite-plugin-pwa` for installable PWA & offline app-shell caching).
- **Backend Server**: Express (`server.ts` on port `3000`) serving Vite middleware in development, static `dist/` in production, and server-side API routes:
  - `POST /api/wardrobe/analyze-image`: Uses server-side `@google/genai` vision analysis to classify garment category, color, fabric, formality, and wash cycle defaults.
  - `POST /api/personalization/skin-analysis`: Estimates cosmetic skin undertone & contrast from transient in-memory camera/selfie captures (raw selfie images are never stored).
  - `GET /api/weather/current`: Live current weather and forecast via OpenWeather (when `OPENWEATHER_API_KEY` is configured) or Open-Meteo geocoding & weather APIs.
  - `POST /api/outfits/recommend`: Authenticated Gemini outfit selection and ranking over available wardrobe items; returned IDs and outfit structure are validated, transient provider errors are retried up to three times, and no deterministic recommendation fallback is used.
  - `POST /api/outfits/explain`: Optional stylist explanation refinement.
- **Database & Auth**: Firebase Authentication (Google Sign-In) + Cloud Firestore (`firebase-applet-config.json` & hardened `firestore.rules` scoping all collections under `/users/{userId}`).
- **Client-Side Image Studio**: HTML5 Canvas background removal and dominant foreground color extraction before compressed upload.

## Environment Variables

Copy `.env.example` to `.env` for local development, then set `GEMINI_API_KEY` to a valid server-side Google AI Studio key. `.env` is ignored by git; never commit or paste the key into source files. Restart the server after changing environment values. Deployed AI Studio instances can use their runtime secrets.

- `GEMINI_API_KEY`: Server-side Gemini API key (never exposed to browser code).
- `APP_URL`: Deployed service URL.
- `OPENWEATHER_API_KEY` *(optional)*: Enables OpenWeatherMap API; falls back cleanly to live Open-Meteo weather when unset.
- `AI_PROVIDER_MODEL` *(optional)*: Override Gemini model identifier if desired.

## Local Development

```bash
npm install
npm run dev
```

Runs Express + Vite on `http://localhost:3000`. Model-based outfit recommendations return a configuration error until the server has a valid `GEMINI_API_KEY`.

## Testing, Type Checking & Production Build

```bash
npm test
npm run lint
npm run build
npm start
```

- `npm test`: Runs Vitest unit tests covering color harmony, model-generated outfit response validation, strictly Available-only filtering, missing-garment notices, weather scoring, and item swapping.
- `npm run lint`: Runs `tsc --noEmit`.
- `npx eslint firestore.rules`: Validates Firestore security rules against `@firebase/eslint-plugin-security-rules`.

## Deployment (Vercel + Render)

The frontend is a Vite static build on Vercel. The Express API and its Python ML sidecar run together in the Docker-based Render web service defined in `render.yaml`, configured for Render's Free plan. Keep the model artifacts under `bestfit-ml/models`; the Docker build excludes training datasets and local credentials.

1. Push the repository to GitHub without `.env` or other credentials.
2. In Render, create a Blueprint from the repository and apply `render.yaml`. Set `GEMINI_API_KEY` and `FIREBASE_PROJECT_ID` when prompted. Render generates `BESTFIT_ML_SECRET`; keep it private. The Free plan sleeps after inactivity and has limited memory; the first request after sleep can take about a minute, and the combined Node/Python service may exceed its memory limit during image analysis. Monitor Render logs and the health endpoint.
3. The Vercel rewrite in `vercel.json` sends `/api/*` requests to the deployed Render API hostname. If Render gives the service a different hostname, update that destination and push the change.
4. Import the repository into Vercel from its root directory. Use `npm ci` for installation, `npm run build` for the build command, and `dist` as the output directory.
5. Deploy Firestore rules with `npx firebase-tools login` followed by `npx firebase-tools deploy --only firestore:rules --project YOUR_FIREBASE_PROJECT_ID`. Enable Google sign-in and add the Vercel production domain to Firebase Authentication's authorized domains. Confirm `firebase-applet-config.json` and `FIREBASE_PROJECT_ID` refer to the same Firebase project.
6. Verify `https://YOUR-RENDER-SERVICE.onrender.com/api/health`, then test sign-in, garment saving, image analysis, and outfit recommendations through the Vercel site.

Server secrets belong in Render's environment settings, not Vercel's frontend environment variables. `OPENWEATHER_API_KEY` is optional; the weather endpoint has an Open-Meteo fallback.
