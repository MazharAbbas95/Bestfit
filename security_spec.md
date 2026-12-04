# BestFit Security Specification & Invariants

## 1. Data Invariants
1. **Strict User Isolation**: Every document inside `/users/{userId}` and its subcollections (`garments`, `garment_images`, `color_corrections`, `status_history`, `laundry_batches`, `outfits`, `wear_history`, `mood_checkins`, `skin_analyses`, `weather_snapshots`) is exclusively readable and writable by `request.auth.uid == userId` with verified email (`request.auth.token.email_verified == true`).
2. **Identity Integrity**: Every document's `userId` (or `uid` on the root profile) must equal `request.auth.uid` on creation and remain immutable on update.
3. **Bounded Payloads**: All strings and arrays have explicit `.size()` upper bounds, and document IDs match `^[a-zA-Z0-9_\-]+$` (`<= 128` chars) to block oversized payloads and ID poisoning.
4. **Temporal Integrity**: `createdAt` must equal `request.time` on create and remain immutable on update; `updatedAt` must equal `request.time` on create and update.
5. **No Shadow Fields**: Both `create` (`keys().hasAll(...) && keys().hasOnly(...)`) and `update` (`affectedKeys().hasOnly(...)`) allowlist exact schema fields.
6. **Training Feedback Consent Gate**: `color_corrections` documents are immutable after creation and may only include `imageDataUrl` when `consentForTraining == true`.

## 2. The "Dirty Dozen" Adversarial Payloads
1. **Cross-User Read/Write**: User B attempts `get`/`list`/`create` under `/users/userA/garments/*` -> `PERMISSION_DENIED`.
2. **Unverified Email Spoofing**: Request with `email_verified: false` attempts write to `/users/userA` -> `PERMISSION_DENIED`.
3. **UID Spoofing on Create**: User A writes `/users/userA/garments/g1` with `userId: "userB"` -> `PERMISSION_DENIED`.
4. **Ghost/Shadow Field Injection**: User A creates garment with extra `isAdmin: true` field -> `PERMISSION_DENIED`.
5. **Immutable Field Tampering**: User A updates garment `userId` or `createdAt` -> `PERMISSION_DENIED`.
6. **ID Poisoning**: User A attempts write to `/users/userA/garments/bad..id/../../x` or 200-char ID -> `PERMISSION_DENIED`.
7. **Oversized String / Denial-of-Wallet**: User A sends 10,000-char `name` or >420KB image payload -> `PERMISSION_DENIED`.
8. **Invalid Enum Status**: User A sets garment `status: "stolen"` -> `PERMISSION_DENIED`.
9. **Client Timestamp Forgery**: User A sets `createdAt` to past/future timestamp instead of `request.time` -> `PERMISSION_DENIED`.
10. **Array Overflow**: User A pushes 25 items into `seasons` or `secondaryColors` -> `PERMISSION_DENIED`.
11. **Type Confusion on Update**: User A updates `wearCount` to string `"99"` instead of integer -> `PERMISSION_DENIED`.
12. **Blanket List Scraping**: User B attempts `list` on `/users` or `/users/userA/outfits` -> `PERMISSION_DENIED`.
