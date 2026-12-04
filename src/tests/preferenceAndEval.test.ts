import fs from 'fs';
import path from 'path';
import { describe, expect, it } from 'vitest';
import {
  computeClassificationMetrics,
  computeCompatibilityMetrics,
  computeMeanDeltaE00,
  computePrecisionAt3,
  computeSegmentationIoU,
  runFullEvaluationSuite,
} from '../lib/evaluation';
import { computeUpdatedPreferenceWeights } from '../lib/preferenceLearning';
import { OutfitItemSnapshot, UserProfile } from '../types/bestfit';

const baseProfile: UserProfile = {
  uid: 'u1',
  email: 'u1@example.com',
  displayName: 'User',
  genderNeutralMode: true,
  stylePreferences: ['Minimalist'],
  preferredColors: ['Midnight Navy'],
  undertone: 'cool',
  contrastLevel: 'medium',
  undertoneConfidence: 0.85,
  undertoneOverridden: false,
  recommendedColorFamilies: ['Midnight Navy'],
  washRules: {},
  learnedColorWeights: {},
  learnedFormalityWeights: {},
  learnedCategoryWeights: {},
  preferenceUpdatedAtMs: 1_700_000_000_000,
};

const sampleItems: OutfitItemSnapshot[] = [
  {
    garmentId: 'g1',
    role: 'top',
    name: 'Navy Shirt',
    category: 'Shirts',
    primaryColor: 'Midnight Navy',
    primaryColorHex: '#182040',
    formality: 'Business',
    imageRef: '',
  },
  {
    garmentId: 'g2',
    role: 'bottom',
    name: 'Navy Trousers',
    category: 'Trousers',
    primaryColor: 'Midnight Navy',
    primaryColorHex: '#182040',
    formality: 'Business',
    imageRef: '',
  },
];

describe('Preference Learning: Decay, Clamping & Idempotency', () => {
  it('prevents double-counting when the same eventKey is submitted repeatedly', () => {
    const first = computeUpdatedPreferenceWeights({
      profile: baseProfile,
      items: sampleItems,
      eventKey: 'status:saved',
      delta: 0.6,
      processedEvents: [],
      nowMs: 1_700_000_000_000,
    });

    expect(first.applied).toBe(true);
    // Two Midnight Navy / Business pieces inside one outfit only update once per event
    expect(first.nextColorWeights['midnight navy']).toBe(0.6);
    expect(first.nextFormalityWeights['Business']).toBe(0.6);
    expect(first.nextCategoryWeights['Shirts']).toBe(0.36);

    const duplicate = computeUpdatedPreferenceWeights({
      profile: {
        ...baseProfile,
        learnedColorWeights: first.nextColorWeights,
        learnedFormalityWeights: first.nextFormalityWeights,
        learnedCategoryWeights: first.nextCategoryWeights,
      },
      items: sampleItems,
      eventKey: 'status:saved',
      delta: 0.6,
      processedEvents: first.nextProcessedEvents,
      nowMs: 1_700_000_001_000,
    });

    expect(duplicate.applied).toBe(false);
    expect(duplicate.nextColorWeights['midnight navy']).toBe(0.6);
  });

  it('clamps learned weights strictly within [-5, +5] and applies 30-day half-life decay', () => {
    const maxed = computeUpdatedPreferenceWeights({
      profile: {
        ...baseProfile,
        learnedColorWeights: { 'midnight navy': 4.8 },
        learnedFormalityWeights: { Business: -4.9 },
      },
      items: sampleItems,
      eventKey: 'worn:2026-11-28',
      delta: 1.0,
      nowMs: 1_700_000_000_000,
    });

    expect(maxed.nextColorWeights['midnight navy']).toBe(5);
    expect(maxed.nextFormalityWeights['Business']).toBe(-3.9);

    // 30 days later (1 half-life), a 4.0 weight decays to ~2.0 before applying small delta
    const thirtyDaysMs = 30 * 24 * 60 * 60 * 1000;
    const decayed = computeUpdatedPreferenceWeights({
      profile: {
        ...baseProfile,
        learnedColorWeights: { 'midnight navy': 4.0 },
        preferenceUpdatedAtMs: 1_700_000_000_000,
      },
      items: [sampleItems[0]],
      eventKey: 'rating:3',
      delta: 0,
      nowMs: 1_700_000_000_000 + thirtyDaysMs,
    });

    expect(decayed.nextColorWeights['midnight navy']).toBeCloseTo(2.0, 1);
  });
});

describe('Evaluation Metrics & Full Benchmark Suite', () => {
  it('computes classification metrics, ΔE00, IoU, Precision@3, and Compatibility MAE/r accurately', () => {
    const cls = computeClassificationMetrics(['a', 'a', 'b', 'c'], ['a', 'b', 'b', 'c']);
    expect(cls.accuracy).toBe(0.75);
    expect(cls.macroF1).toBeGreaterThan(0.7);

    expect(
      computeMeanDeltaE00([{ expectedHex: '#182040', predictedHex: '#182040' }]).meanDeltaE00
    ).toBe(0);

    const m1 = new Uint8Array([1, 1, 0, 0]);
    const m2 = new Uint8Array([1, 0, 0, 0]);
    expect(computeSegmentationIoU(m1, m2)).toBeCloseTo(0.667, 2);

    const p3 = computePrecisionAt3([{ predictedTopIds: ['x', 'y', 'z'], relevantIds: ['x', 'z'] }]);
    expect(p3.precisionAt3).toBeCloseTo(0.667, 2);
    expect(p3.recallAt3).toBe(1);

    const compat = computeCompatibilityMetrics([
      { expectedScore: 90, predictedScore: 88 },
      { expectedScore: 50, predictedScore: 52 },
    ]);
    expect(compat.mae).toBe(2);
    expect(compat.pearsonR).toBe(1);
  });

  it('runs the full isolated evaluation suite with zero hard-constraint violations after optimization', () => {
    const report = runFullEvaluationSuite();
    expect(report.garmentVision.rows.length).toBeGreaterThanOrEqual(7);
    expect(report.garmentVision.afterMeanDeltaE00).toBeLessThanOrEqual(
      report.garmentVision.beforeMeanDeltaE00
    );
    expect(report.schemaValidation.malformedRejectionRate).toBe(1);
    expect(report.schemaValidation.hallucinatedFabricRate).toBe(0);
    expect(report.skinUndertone.lightingCastFlagged).toBe(true);
    expect(report.outfitRecommendation.afterHardConstraintViolations).toBe(0);
  });

  it('keeps firestore.rules, firebase-blueprint.json, and UserProfile/Outfit preference fields aligned', () => {
    const rules = fs.readFileSync(path.resolve(process.cwd(), 'firestore.rules'), 'utf8');
    const blueprint = fs.readFileSync(path.resolve(process.cwd(), 'firebase-blueprint.json'), 'utf8');
    expect(rules).toContain('learnedCategoryWeights');
    expect(rules).toContain('preferenceUpdatedAtMs');
    expect(rules).toContain('processedFeedbackEvents');
    expect(rules).toContain('color_corrections');
    expect(rules).toContain('colorModelVersion');
    expect(rules).toContain('consentForTraining');
    expect(blueprint).toContain('learnedCategoryWeights');
    expect(blueprint).toContain('processedFeedbackEvents');
    expect(blueprint).toContain('color_corrections');
    expect(blueprint).toContain('colorModelVersion');
    expect(blueprint).toContain('consentForTraining');
  });
});
