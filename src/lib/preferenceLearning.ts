import {
  applyTimeDecay,
  clampPreferenceWeight,
} from '../lib/colorHarmony';
import {
  OutfitItemSnapshot,
  UserProfile,
} from '../types/bestfit';

export interface PreferenceUpdateResult {
  applied: boolean;
  reason?: string;
  nextColorWeights: Record<string, number>;
  nextFormalityWeights: Record<string, number>;
  nextCategoryWeights: Record<string, number>;
  nextProcessedEvents: string[];
  nextPreferenceUpdatedAtMs: number;
}

/**
 * Pure, testable preference weight updater supporting:
 * - Exponential half-life time decay (30 days)
 * - Bounded weight clamping [-5, +5]
 * - Separate color, formality, and category preference maps
 * - Duplicate feedback event deduplication (idempotency)
 */
export function computeUpdatedPreferenceWeights(params: {
  profile: Pick<
    UserProfile,
    'learnedColorWeights' | 'learnedFormalityWeights' | 'learnedCategoryWeights' | 'preferenceUpdatedAtMs'
  >;
  items: OutfitItemSnapshot[];
  eventKey: string;
  delta: number;
  processedEvents?: string[];
  nowMs?: number;
}): PreferenceUpdateResult {
  const nowMs = params.nowMs ?? Date.now();
  const existingEvents = params.processedEvents ?? [];
  const baseColors = params.profile.learnedColorWeights ?? {};
  const baseFormalities = params.profile.learnedFormalityWeights ?? {};
  const baseCategories = params.profile.learnedCategoryWeights ?? {};

  if (existingEvents.includes(params.eventKey)) {
    return {
      applied: false,
      reason: `Duplicate event "${params.eventKey}" already processed.`,
      nextColorWeights: { ...baseColors },
      nextFormalityWeights: { ...baseFormalities },
      nextCategoryWeights: { ...baseCategories },
      nextProcessedEvents: existingEvents,
      nextPreferenceUpdatedAtMs: params.profile.preferenceUpdatedAtMs ?? nowMs,
    };
  }

  const prevMs = params.profile.preferenceUpdatedAtMs ?? nowMs;
  const ageDays = nowMs > prevMs ? (nowMs - prevMs) / (1000 * 60 * 60 * 24) : 0;

  const decayMap = (src: Record<string, number>): Record<string, number> => {
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(src)) {
      const decayed = clampPreferenceWeight(applyTimeDecay(v, ageDays));
      if (Math.abs(decayed) >= 0.01) {
        out[k] = decayed;
      }
    }
    return out;
  };

  const nextColorWeights = decayMap(baseColors);
  const nextFormalityWeights = decayMap(baseFormalities);
  const nextCategoryWeights = decayMap(baseCategories);

  // Deduplicate identical attributes within a single outfit so 2 navy pieces count once per event
  const seenColors = new Set<string>();
  const seenFormalities = new Set<string>();
  const seenCategories = new Set<string>();

  for (const item of params.items) {
    const ck = item.primaryColor.toLowerCase();
    if (!seenColors.has(ck)) {
      seenColors.add(ck);
      nextColorWeights[ck] = clampPreferenceWeight((nextColorWeights[ck] ?? 0) + params.delta);
    }

    if (!seenFormalities.has(item.formality)) {
      seenFormalities.add(item.formality);
      nextFormalityWeights[item.formality] = clampPreferenceWeight(
        (nextFormalityWeights[item.formality] ?? 0) + params.delta
      );
    }

    if (!seenCategories.has(item.category)) {
      seenCategories.add(item.category);
      nextCategoryWeights[item.category] = clampPreferenceWeight(
        (nextCategoryWeights[item.category] ?? 0) + params.delta * 0.6
      );
    }
  }

  const nextProcessedEvents = [...existingEvents, params.eventKey].slice(-20);

  return {
    applied: true,
    nextColorWeights,
    nextFormalityWeights,
    nextCategoryWeights,
    nextProcessedEvents,
    nextPreferenceUpdatedAtMs: nowMs,
  };
}
