import { describe, expect, it } from 'vitest';
import {
  computeOutfitScore,
  evaluateColorHarmony,
  generateOutfitRecommendations,
  hexToHsl,
  swapOutfitGarment,
} from '../lib/colorHarmony';
import { validateModelOutfitSelection } from '../lib/modelOutfitRecommendations';
import { Garment, Outfit, UserProfile, WeatherData } from '../types/bestfit';

function makeGarment(overrides: Partial<Garment>): Garment {
  return {
    id: overrides.id ?? 'g-1',
    userId: 'user-1',
    name: overrides.name ?? 'Oxford Shirt',
    category: overrides.category ?? 'Shirts',
    subcategory: overrides.subcategory ?? 'Button-down',
    primaryColor: overrides.primaryColor ?? 'Sky Blue',
    primaryColorHex: overrides.primaryColorHex ?? '#8AB4F8',
    secondaryColors: overrides.secondaryColors ?? [],
    pattern: overrides.pattern ?? 'Solid',
    fabricType: overrides.fabricType ?? 'Cotton',
    fabricWeight: overrides.fabricWeight ?? 'light',
    formality: overrides.formality ?? 'Smart Casual',
    seasons: overrides.seasons ?? ['All-Season'],
    description: overrides.description ?? 'Crisp cotton shirt',
    aiConfidence: 0.9,
    aiSource: 'gemini-vision',
    status: overrides.status ?? 'available',
    wearCount: overrides.wearCount ?? 0,
    wearsSinceWash: overrides.wearsSinceWash ?? 0,
    washAfterWears: overrides.washAfterWears ?? 1,
    donationFlag: false,
    imageRef: '/assets/sample.jpg',
  };
}

const baseProfile: UserProfile = {
  uid: 'user-1',
  email: 'alex@example.com',
  displayName: 'Alex',
  genderNeutralMode: true,
  stylePreferences: ['Minimal'],
  preferredColors: ['Navy', 'Sky Blue'],
  undertone: 'cool',
  contrastLevel: 'medium',
  undertoneConfidence: 0.85,
  undertoneOverridden: false,
  recommendedColorFamilies: ['Navy', 'Lavender', 'White'],
  washRules: { Shirts: 1, Trousers: 2, Shoes: 20, Jackets: 6 },
  learnedColorWeights: { 'sky blue': 2, navy: 1 },
  learnedFormalityWeights: { 'Smart Casual': 2 },
};

const coolWeather: WeatherData = {
  locationName: 'Seattle',
  temperatureC: 11,
  feelsLikeC: 9,
  humidity: 72,
  rainProbability: 65,
  condition: 'Light Rain',
  windKph: 14,
  source: 'open-meteo',
  updatedAtIso: new Date().toISOString(),
};

describe('BestFit Color Harmony & Recommendation Engine', () => {
  it('converts hex colors to HSL accurately', () => {
    const black = hexToHsl('#000000');
    const white = hexToHsl('#FFFFFF');
    const lavender = hexToHsl('#C89BE8');

    expect(black.l).toBe(0);
    expect(white.l).toBe(100);
    expect(lavender.h).toBeGreaterThan(250);
    expect(lavender.h).toBeLessThan(290);
  });

  describe('Model outfit recommendation validation', () => {
    const modelRecommendation = (garmentIds: string[], score: number, title: string) => ({
      title,
      garmentIds,
      score,
      scoreBreakdown: {
        occasionFormality: 25,
        colorHarmony: 20,
        weatherSuitability: 16,
        personalizationAndMood: 12,
        preferenceHistory: 8,
      },
      colorHarmonyType: 'Neutral + Accent',
      colorHarmonyExplanation: 'The tones complement each other.',
      weatherExplanation: 'The layers suit the forecast.',
      stylingExplanation: 'A balanced look for the occasion.',
    });

    it('preserves the model ranking and selected accessories without local rescoring', () => {
      const garments = [
        makeGarment({ id: 'top', category: 'Shirts' }),
        makeGarment({ id: 'bottom', category: 'Trousers' }),
        makeGarment({ id: 'shoe', category: 'Shoes' }),
        makeGarment({ id: 'accessory', category: 'Accessories' }),
        makeGarment({ id: 'dress', category: 'Dresses' }),
        makeGarment({ id: 'shoe-2', category: 'Shoes' }),
      ];
      const result = validateModelOutfitSelection(
        {
          recommendations: [
            modelRecommendation(['top', 'bottom', 'shoe', 'accessory'], 78, 'First choice'),
            modelRecommendation(['dress', 'shoe-2'], 96, 'Second choice'),
          ],
          missingRoles: [],
        },
        garments
      );

      expect(result.recommendations.map(({ title }) => title)).toEqual([
        'First choice',
        'Second choice',
      ]);
      expect(result.recommendations[0].garmentIds).toContain('accessory');
      expect(result.recommendations[0].score).toBe(78);
    });

    it('rejects invented or unavailable garment IDs', () => {
      const garments = [
        makeGarment({ id: 'top', category: 'Shirts' }),
        makeGarment({ id: 'bottom', category: 'Trousers' }),
        makeGarment({ id: 'shoe', category: 'Shoes' }),
        makeGarment({ id: 'archived', category: 'Accessories', status: 'archived' }),
      ];

      expect(() =>
        validateModelOutfitSelection(
          {
            recommendations: [modelRecommendation(['top', 'bottom', 'shoe', 'invented'], 80, 'Invalid')],
            missingRoles: [],
          },
          garments
        )
      ).toThrow('not available');
      expect(() =>
        validateModelOutfitSelection(
          {
            recommendations: [modelRecommendation(['top', 'bottom', 'shoe', 'archived'], 80, 'Invalid')],
            missingRoles: [],
          },
          garments
        )
      ).toThrow('not available');
    });

    it('filters excluded combinations and rejects out-of-range model scores', () => {
      const garments = [
        makeGarment({ id: 'top', category: 'Shirts' }),
        makeGarment({ id: 'bottom', category: 'Trousers' }),
        makeGarment({ id: 'shoe', category: 'Shoes' }),
      ];
      const excluded = validateModelOutfitSelection(
        {
          recommendations: [modelRecommendation(['top', 'bottom', 'shoe'], 80, 'Repeated')],
          missingRoles: [],
        },
        garments,
        ['bottom|shoe|top']
      );
      expect(excluded.recommendations).toEqual([]);

      expect(() =>
        validateModelOutfitSelection(
          {
            recommendations: [
              modelRecommendation(['top', 'bottom', 'shoe'], 101, 'Bad score'),
            ],
            missingRoles: [],
          },
          garments
        )
      ).toThrow('overall score');

      const invalidBreakdown = modelRecommendation(
        ['top', 'bottom', 'shoe'],
        80,
        'Bad breakdown'
      );
      invalidBreakdown.scoreBreakdown.occasionFormality = 31;
      expect(() =>
        validateModelOutfitSelection(
          { recommendations: [invalidBreakdown], missingRoles: [] },
          garments
        )
      ).toThrow('occasion and formality score; expected 0-30');
    });
  });

  it('recognizes neutral + accent harmony and monochromatic harmony', () => {
    const neutralAccent = evaluateColorHarmony(['#FFFFFF', '#171A32', '#C89BE8']);
    expect(neutralAccent.type).toBe('Neutral + Accent');
    expect(neutralAccent.score).toBeGreaterThanOrEqual(22);

    const mono = evaluateColorHarmony(['#1F3A8A', '#60A5FA']);
    expect(mono.type).toBe('Monochromatic');
    expect(mono.score).toBeGreaterThanOrEqual(20);
  });

  it('strictly excludes in_wash, in_cleaning, and archived garments from recommendations', () => {
    const garments: Garment[] = [
      makeGarment({ id: 'top-wash', name: 'Dirty Shirt', category: 'Shirts', status: 'in_wash' }),
      makeGarment({ id: 'top-clean', name: 'Dryclean Shirt', category: 'Shirts', status: 'in_cleaning' }),
      makeGarment({ id: 'top-arch', name: 'Archived Shirt', category: 'Shirts', status: 'archived' }),
      makeGarment({ id: 'top-ok', name: 'Clean Shirt', category: 'Shirts', status: 'available' }),
      makeGarment({
        id: 'bot-ok',
        name: 'Navy Trousers',
        category: 'Trousers',
        primaryColor: 'Navy',
        primaryColorHex: '#171A32',
        status: 'available',
      }),
      makeGarment({
        id: 'shoe-ok',
        name: 'White Sneakers',
        category: 'Shoes',
        primaryColor: 'White',
        primaryColorHex: '#F5F4F7',
        status: 'available',
      }),
    ];

    const result = generateOutfitRecommendations({
      garments,
      occasion: 'Office Day',
      dressCode: 'Smart Casual',
      mood: 'Professional',
      weather: coolWeather,
      profile: baseProfile,
    });

    expect(result.outfits.length).toBeGreaterThan(0);
    for (const outfit of result.outfits) {
      expect(outfit.garmentIds).not.toContain('top-wash');
      expect(outfit.garmentIds).not.toContain('top-clean');
      expect(outfit.garmentIds).not.toContain('top-arch');
      expect(outfit.garmentIds).toContain('top-ok');
    }
  });

  it('never fabricates outfits when available roles are missing and returns clear guidance', () => {
    const garments: Garment[] = [
      makeGarment({ id: 'top-only', category: 'Shirts', status: 'available' }),
      makeGarment({ id: 'bot-wash', category: 'Trousers', status: 'in_wash' }),
    ];

    const result = generateOutfitRecommendations({
      garments,
      occasion: 'Casual Hangout',
      dressCode: 'Casual',
      mood: 'Relaxed',
      weather: null,
      profile: baseProfile,
    });

    expect(result.outfits).toEqual([]);
    expect(result.missingRoles.length).toBeGreaterThan(0);
    expect(result.missingNotice).toContain('Insufficient available wardrobe items');
    expect(result.missingNotice).toContain('in laundry or archived');
  });

  it('rewards outerwear in cold/rainy weather during deterministic scoring', () => {
    const shirt = makeGarment({ id: 's1', category: 'Shirts', formality: 'Smart Casual' });
    const trousers = makeGarment({
      id: 'b1',
      category: 'Trousers',
      primaryColor: 'Charcoal',
      primaryColorHex: '#333648',
      formality: 'Business',
    });
    const shoes = makeGarment({
      id: 'sh1',
      category: 'Shoes',
      primaryColor: 'Black',
      primaryColorHex: '#101329',
      formality: 'Smart Casual',
    });
    const jacket = makeGarment({
      id: 'j1',
      name: 'Wool Trench',
      category: 'Jackets',
      primaryColor: 'Navy',
      primaryColorHex: '#171A32',
      fabricWeight: 'heavy',
      formality: 'Business',
    });

    const withoutLayer = computeOutfitScore([shirt, trousers, shoes], {
      occasion: 'Office Day',
      dressCode: 'Business',
      mood: 'Professional',
      weather: coolWeather,
      profile: baseProfile,
    });

    const withLayer = computeOutfitScore([shirt, trousers, jacket, shoes], {
      occasion: 'Office Day',
      dressCode: 'Business',
      mood: 'Professional',
      weather: coolWeather,
      profile: baseProfile,
    });

    expect(withLayer.breakdown.weatherSuitability).toBeGreaterThan(
      withoutLayer.breakdown.weatherSuitability
    );
  });

  it('swaps a single garment role while keeping remaining pieces and updating score', () => {
    const top1 = makeGarment({ id: 't1', name: 'White Tee', category: 'T-shirts', primaryColor: 'White', primaryColorHex: '#FFFFFF' });
    const top2 = makeGarment({ id: 't2', name: 'Lavender Shirt', category: 'Shirts', primaryColor: 'Lavender', primaryColorHex: '#C89BE8' });
    const bottom = makeGarment({ id: 'b1', name: 'Navy Chinos', category: 'Trousers', primaryColor: 'Navy', primaryColorHex: '#171A32' });
    const shoes = makeGarment({ id: 's1', name: 'Loafers', category: 'Shoes', primaryColor: 'Black', primaryColorHex: '#101329' });

    const garments = [top1, top2, bottom, shoes];
    const generated = generateOutfitRecommendations({
      garments,
      occasion: 'Date',
      dressCode: 'Smart Casual',
      mood: 'Confident & Bold',
      weather: null,
      profile: baseProfile,
    });

    const firstOutfit: Outfit = {
      ...generated.outfits[0],
      id: 'out-1',
      userId: 'user-1',
    };

    const originalTopId = firstOutfit.itemsSnapshot.find((i) => i.role === 'top')?.garmentId;
    const replacementId = originalTopId === 't1' ? 't2' : 't1';

    const swapped = swapOutfitGarment({
      outfit: firstOutfit,
      roleToSwap: 'top',
      newGarmentId: replacementId,
      garments,
      weather: null,
      profile: baseProfile,
    });

    expect('error' in swapped).toBe(false);
    if (!('error' in swapped)) {
      expect(swapped.updatedOutfit.garmentIds).toContain(replacementId);
      expect(swapped.updatedOutfit.garmentIds).toContain('b1');
      expect(swapped.updatedOutfit.garmentIds).toContain('s1');
      expect(swapped.updatedOutfit.garmentIds).not.toContain(originalTopId);
    }
  });

  it('hard-excludes Athletic & Casual items on Formal Wedding dress code and avoids duplicate garment IDs', () => {
    const garments: Garment[] = [
      makeGarment({ id: 'gym-top', name: 'Gym Tank', category: 'T-shirts', formality: 'Athletic' }),
      makeGarment({ id: 'formal-top', name: 'Silk Shirt', category: 'Shirts', primaryColor: 'White', primaryColorHex: '#F7F7FA', formality: 'Formal' }),
      makeGarment({ id: 'formal-bot', name: 'Wool Trousers', category: 'Trousers', primaryColor: 'Black', primaryColorHex: '#141418', formality: 'Formal' }),
      makeGarment({ id: 'formal-shoe', name: 'Oxfords', category: 'Shoes', primaryColor: 'Black', primaryColorHex: '#141418', formality: 'Formal' }),
    ];

    const res = generateOutfitRecommendations({
      garments,
      occasion: 'Formal Wedding',
      dressCode: 'Formal',
      mood: 'Professional',
      weather: null,
      profile: baseProfile,
    });

    expect(res.outfits.length).toBeGreaterThan(0);
    for (const o of res.outfits) {
      expect(o.garmentIds).not.toContain('gym-top');
      expect(new Set(o.garmentIds).size).toBe(o.garmentIds.length);
    }
  });

  it('penalizes competing loud patterns and rewards breezy linen over wool in hot humid weather', () => {
    const cleanPair = evaluateColorHarmony(['#182040', '#F7F7FA'], {
      patterns: ['Solid', 'Solid'],
    });
    const doubleLoud = evaluateColorHarmony(['#182040', '#F7F7FA'], {
      patterns: ['Striped', 'Floral'],
    });
    expect(doubleLoud.score).toBeLessThan(cleanPair.score);

    const hotHumid: WeatherData = {
      locationName: 'Miami',
      temperatureC: 31,
      feelsLikeC: 35,
      humidity: 84,
      rainProbability: 10,
      condition: 'Humid Sun',
      windKph: 10,
      source: 'open-meteo',
      updatedAtIso: '',
    };

    const linenSet = [
      makeGarment({ id: 'lt', category: 'Shirts', fabricType: 'Linen', fabricWeight: 'light' }),
      makeGarment({ id: 'lb', category: 'Trousers', fabricType: 'Cotton', fabricWeight: 'light' }),
      makeGarment({ id: 'ls', category: 'Shoes', fabricWeight: 'light' }),
    ];
    const woolSet = [
      makeGarment({ id: 'wt', category: 'Sweaters', fabricType: 'Wool', fabricWeight: 'heavy' }),
      makeGarment({ id: 'wb', category: 'Trousers', fabricType: 'Wool', fabricWeight: 'heavy' }),
      makeGarment({ id: 'wj', category: 'Jackets', fabricType: 'Wool', fabricWeight: 'heavy' }),
      makeGarment({ id: 'ws', category: 'Shoes', fabricWeight: 'medium' }),
    ];

    const sLinen = computeOutfitScore(linenSet, {
      occasion: 'Casual Hangout',
      dressCode: 'Casual',
      mood: 'Relaxed',
      weather: hotHumid,
      profile: baseProfile,
    });
    const sWool = computeOutfitScore(woolSet, {
      occasion: 'Casual Hangout',
      dressCode: 'Casual',
      mood: 'Relaxed',
      weather: hotHumid,
      profile: baseProfile,
    });

    expect(sLinen.breakdown.weatherSuitability).toBeGreaterThan(
      sWool.breakdown.weatherSuitability
    );
  });

  it('produces identical deterministic outfit rankings across repeated runs', () => {
    const garments = [
      makeGarment({ id: 't1', category: 'Shirts', primaryColor: 'White', primaryColorHex: '#F7F7FA' }),
      makeGarment({ id: 't2', category: 'Shirts', primaryColor: 'Sky Blue', primaryColorHex: '#88B4E3' }),
      makeGarment({ id: 'b1', category: 'Trousers', primaryColor: 'Midnight Navy', primaryColorHex: '#182040' }),
      makeGarment({ id: 's1', category: 'Shoes', primaryColor: 'Black', primaryColorHex: '#141418' }),
    ];
    const input = {
      garments,
      occasion: 'Office Day',
      dressCode: 'Smart Casual',
      mood: 'Professional',
      weather: coolWeather,
      profile: baseProfile,
      referenceTimeMs: 1_700_000_000_000,
    };

    const r1 = generateOutfitRecommendations(input);
    const r2 = generateOutfitRecommendations(input);
    expect(r1.outfits.map((o) => ({ ids: o.garmentIds, score: o.score }))).toEqual(
      r2.outfits.map((o) => ({ ids: o.garmentIds, score: o.score }))
    );
  });
});

