# FRONTEND AUDIT

## Evidence labels

- **VERIFIED:** observed by build/test or HTTP execution.
- **CODE OBSERVATION:** established only from source.
- **NOT VERIFIED:** not executable in this environment.

## Architecture

- React 19.0.1/React DOM 19.0.1
- TypeScript 7.0.2
- Vite 8.4.1
- Tailwind CSS 4.3.3
- PWA plugin 2.0.0
- React Context state provider
- Firebase client SDK 13.4.0

## Routing

`src/App.tsx` implements history-path routing. Public routes are landing/auth. Auth-ready protected routes redirect unauthenticated users to `/login`.

**VERIFIED:** `npm run build` and `npm run lint` pass.
**VERIFIED:** 25 frontend Vitest tests pass.

## Screens

The app includes dashboard, wardrobe CRUD/detail, garment upload, laundry, style assistant, outfits/detail, mood, skin analysis, analytics, profile/settings and AI diagnostics. Main interactions and Firestore subscriptions are implemented in `src/pages`, `src/context/BestFitContext.tsx` and `src/services/bestfitStore.ts`.

## Camera

`src/components/CameraStudioModal.tsx` requests `navigator.mediaDevices.getUserMedia`, supports front/rear-facing mode, canvas capture, preview, retake and stream cleanup.

**NOT VERIFIED:** browser camera, OS permission, and physical preview because no browser-camera session was available.

## API connectivity

`src/services/apiClient.ts` sends relative requests to Express for:

- ML status/predictions
- OpenCV processing
- garment taxonomy
- skin analysis
- weather
- outfit commentary

**VERIFIED:** Express health and ML status routes respond.
**NOT VERIFIED:** complete authenticated browser data flow.

## Issues

- Monolithic 1.509 MB JS build chunk.
- API client silently returns null on most network failures.
- No bearer auth header; same-origin assumption.
- No browser-authenticated Firestore test session.
- Calendar/time and weather behavior depend on client runtime.
