import { getOutfitRole } from './colorHarmony';
import type { Garment, OutfitScoreBreakdown } from '../types/bestfit';

export type ModelRecommendationGarment = Pick<
  Garment,
  | 'id'
  | 'name'
  | 'category'
  | 'subcategory'
  | 'primaryColor'
  | 'pattern'
  | 'fabricType'
  | 'fabricWeight'
  | 'formality'
  | 'seasons'
  | 'status'
  | 'wearCount'
>;

export interface ModelOutfitRequest {
  occasion: string;
  dressCode: string;
  mood: string;
  weatherSummary: string;
  preferredColors: string[];
  preferences: {
    stylePreferences: string[];
    preferredColors: string[];
    learnedColorPreferences: string[];
    learnedFormalityPreferences: string[];
    learnedCategoryPreferences: string[];
    undertone: string;
    contrastLevel: string;
  };
  garments: ModelRecommendationGarment[];
  excludeOutfitSignatures: string[];
}

export interface ModelOutfitRecommendation {
  title: string;
  garmentIds: string[];
  score: number;
  scoreBreakdown: OutfitScoreBreakdown;
  colorHarmonyType: string;
  colorHarmonyExplanation: string;
  weatherExplanation: string;
  stylingExplanation: string;
}

export interface ModelOutfitSelection {
  recommendations: ModelOutfitRecommendation[];
  missingRoles: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function requiredText(value: unknown, field: string, maxLength: number): string {
  if (typeof value !== 'string' || value.trim().length === 0 || value.length > maxLength) {
    throw new Error(`The outfit model returned an invalid ${field}.`);
  }
  return value.trim();
}

function boundedScore(value: unknown, field: string, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > max) {
    throw new Error(`The outfit model returned an invalid ${field} score; expected 0-${max}.`);
  }
  return Number(value.toFixed(1));
}

function validateComposition(items: Array<Pick<Garment, 'category'>>): void {
  const counts = new Map<string, number>();
  for (const item of items) {
    const role = getOutfitRole(item.category);
    counts.set(role, (counts.get(role) ?? 0) + 1);
  }

  const count = (role: string) => counts.get(role) ?? 0;
  const hasDress = count('dress') === 1 && count('top') === 0 && count('bottom') === 0;
  const hasSeparatePieces =
    count('dress') === 0 && count('top') === 1 && count('bottom') === 1;
  if ((!hasDress && !hasSeparatePieces) || count('shoes') !== 1) {
    throw new Error('The outfit model returned an incomplete outfit.');
  }
  if (count('outerwear') > 1 || count('accessory') > 2 || items.length > 6) {
    throw new Error('The outfit model returned too many items for an outfit.');
  }
}

export function validateModelOutfitSelection(
  payload: unknown,
  availableGarments: readonly Pick<Garment, 'id' | 'category' | 'status'>[],
  excludedSignatures: readonly string[] = []
): ModelOutfitSelection {
  if (!isRecord(payload) || !Array.isArray(payload.recommendations)) {
    throw new Error('The outfit model response is missing recommendations.');
  }
  if (payload.recommendations.length > 3) {
    throw new Error('The outfit model returned more than three recommendations.');
  }
  if (!Array.isArray(payload.missingRoles) || payload.missingRoles.some((role) => typeof role !== 'string')) {
    throw new Error('The outfit model returned invalid missing-role guidance.');
  }

  const availableById = new Map(
    availableGarments
      .filter((garment) => garment.status === 'available')
      .map((garment) => [garment.id, garment] as const)
  );
  const excluded = new Set(excludedSignatures);
  const selectedSignatures = new Set<string>();
  const recommendations: ModelOutfitRecommendation[] = [];

  for (const candidate of payload.recommendations) {
    if (!isRecord(candidate) || !Array.isArray(candidate.garmentIds)) {
      throw new Error('The outfit model returned an invalid recommendation.');
    }

    const garmentIds = candidate.garmentIds;
    const ids = garmentIds.filter((id): id is string => typeof id === 'string');
    if (
      garmentIds.length < 2 ||
      garmentIds.length > 6 ||
      ids.length !== garmentIds.length ||
      new Set(ids).size !== ids.length
    ) {
      throw new Error('The outfit model returned invalid garment IDs.');
    }

    const items = ids.map((id) => {
      const garment = availableById.get(id);
      if (!garment) {
        throw new Error('The outfit model selected a garment that is not available.');
      }
      return garment;
    });
    validateComposition(items);

    const signature = [...ids].sort().join('|');
    if (excluded.has(signature) || selectedSignatures.has(signature)) continue;
    selectedSignatures.add(signature);

    if (!isRecord(candidate.scoreBreakdown)) {
      throw new Error('The outfit model returned an invalid score breakdown.');
    }
    const breakdown = candidate.scoreBreakdown;
    recommendations.push({
      title: requiredText(candidate.title, 'title', 140),
      garmentIds: ids,
      score: boundedScore(candidate.score, 'overall', 100),
      scoreBreakdown: {
        occasionFormality: boundedScore(breakdown.occasionFormality, 'occasion and formality', 30),
        colorHarmony: boundedScore(breakdown.colorHarmony, 'color harmony', 25),
        weatherSuitability: boundedScore(breakdown.weatherSuitability, 'weather suitability', 20),
        personalizationAndMood: boundedScore(
          breakdown.personalizationAndMood,
          'personalization and mood',
          15
        ),
        preferenceHistory: boundedScore(breakdown.preferenceHistory, 'preference history', 10),
      },
      colorHarmonyType: requiredText(candidate.colorHarmonyType, 'color harmony type', 60),
      colorHarmonyExplanation: requiredText(
        candidate.colorHarmonyExplanation,
        'color harmony explanation',
        400
      ),
      weatherExplanation: requiredText(candidate.weatherExplanation, 'weather explanation', 400),
      stylingExplanation: requiredText(candidate.stylingExplanation, 'styling explanation', 600),
    });
  }

  return {
    recommendations,
    missingRoles: payload.missingRoles
      .filter((role): role is string => typeof role === 'string')
      .map((role) => role.trim().slice(0, 100))
      .filter(Boolean)
      .slice(0, 6),
  };
}
