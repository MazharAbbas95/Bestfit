# RECOMMENDATION ENGINE AUDIT

## Implementation

`src/lib/colorHarmony.ts` filters available garments, applies dress-code/occasion compatibility, assembles complete top/bottom/shoe or dress/shoe outfits and ranks up to three candidates.

## Scoring

Total maximum: 100.

- Occasion/formality: 30
- Color harmony: 25
- Weather suitability: 20
- Undertone/preferences/mood: 15
- Learned preference history: 10

The weather score handles cold, warm, wind, humidity, rain and season tags. Personalization matches undertone, preferred colors and mood. Learned weights decay at a 30-day half-life and are clamped to [-5, +5].

## Eligibility

- Strictly `available`
- In-wash, cleaning and archived excluded
- Hard formal/business/athletic restrictions
- Top/bottom plus shoes or dress plus shoes required
- Candidate duplicate garment IDs and duplicate signatures rejected

## Verification

**VERIFIED:** 25 frontend tests pass, including recommendation, preference and evaluation selectors.
**NOT VERIFIED:** live recommendations using real Firestore wardrobe and weather data.
