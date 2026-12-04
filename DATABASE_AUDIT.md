# DATABASE AUDIT

## Collections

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

## Garment data

Garment writes preserve:

- name/category/subcategory
- Model-specific garment labels are normalized to a canonical category while recognized item types (for example, blazer or shorts) are retained in `subcategory`.
- Wardrobe category filtering uses the subscribed garment documents, so existing and newly recognized category labels remain filterable without a category-specific Firestore query.
- primary/secondary colors and HEX values
- pattern/fabric/formality/seasons
- status/wear/wash counters, including `washAfterWears: 0` for non-washable items
- Firestore rules allow only the canonical garment categories, including `Shoes` and `Accessories`.
- image references
- color model version, method, confidence and correction state
- class probabilities and review-required flag

## Security

`firestore.rules`:

- Default denies all documents
- Requires verified email authentication
- Requires document `uid == request.auth.uid`
- Validates IDs, strings, maps, timestamps, status values and color metadata
- Prevents updates/deletes for immutable history/batch/correction collections where intended

**NOT VERIFIED:** live rules in Firebase Emulator or production because no authenticated test account was available. Deploy the checked-in `firestore.rules` to the active Firebase project for these validations to take effect.
