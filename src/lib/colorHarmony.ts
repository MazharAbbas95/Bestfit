import {
  FormalityLevel,
  Garment,
  Outfit,
  OutfitItemSnapshot,
  OutfitScoreBreakdown,
  UserProfile,
  WeatherData,
} from '../types/bestfit';

interface HSL {
  h: number;
  s: number;
  l: number;
}

export const WEATHER_SCORING_CONFIG = {
  coldThresholdC: 14,
  coolThresholdC: 19,
  warmThresholdC: 25,
  highHumidityPct: 75,
  highWindKph: 24,
  rainThresholdPct: 45,
};

export const PREFERENCE_HALF_LIFE_DAYS = 30;
export const PREFERENCE_WEIGHT_MIN = -5;
export const PREFERENCE_WEIGHT_MAX = 5;

export function hexToHsl(hex: string): HSL {
  const clean = hex.replace('#', '').trim();
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean.padEnd(6, '0').slice(0, 6);
  const r = parseInt(full.slice(0, 2), 16) / 255 || 0;
  const g = parseInt(full.slice(2, 4), 16) / 255 || 0;
  const b = parseInt(full.slice(4, 6), 16) / 255 || 0;

  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  let h = 0;
  let s = 0;
  const l = (max + min) / 2;

  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    switch (max) {
      case r:
        h = (g - b) / d + (g < b ? 6 : 0);
        break;
      case g:
        h = (b - r) / d + 2;
        break;
      case b:
        h = (r - g) / d + 4;
        break;
    }
    h /= 6;
  }

  return { h: Math.round(h * 360), s: Math.round(s * 100), l: Math.round(l * 100) };
}

export function isNeutralHsl(hsl: HSL): boolean {
  return hsl.s <= 18 || hsl.l <= 14 || hsl.l >= 92;
}

function isLoudPattern(pattern: string | undefined): boolean {
  if (!pattern) return false;
  const p = pattern.toLowerCase();
  return (
    p.includes('stripe') ||
    p.includes('check') ||
    p.includes('plaid') ||
    p.includes('floral') ||
    p.includes('graphic') ||
    p.includes('print') ||
    p.includes('dot') ||
    p.includes('colorblock')
  );
}

export function evaluateColorHarmony(
  hexes: string[],
  options?: { patterns?: string[]; weights?: number[] }
): {
  type: string;
  score: number; // 0 - 25
  explanation: string;
} {
  if (hexes.length < 2) {
    return {
      type: 'Single Anchor',
      score: 18,
      explanation: 'Single primary tone creates a clean baseline silhouette.',
    };
  }

  const hsls = hexes.map(hexToHsl);
  const lightnesses = hsls.map((c) => c.l);
  const lSpread = Math.max(...lightnesses) - Math.min(...lightnesses);
  const chromatic = hsls
    .map((c, idx) => ({ hsl: c, weight: options?.weights?.[idx] ?? 1 }))
    .filter((entry) => !isNeutralHsl(entry.hsl))
    .sort((a, b) => b.weight - a.weight);

  const patterns = options?.patterns ?? [];
  const loudPatternCount = patterns.filter(isLoudPattern).length;
  const patternDelta = loudPatternCount >= 2 ? -4 : loudPatternCount === 1 ? 1 : 0;
  const patternNote =
    loudPatternCount >= 2
      ? ' Multiple bold patterns compete visually; pairing one print with solids improves balance.'
      : loudPatternCount === 1
      ? ' Single patterned statement is cleanly grounded.'
      : '';

  if (chromatic.length === 0) {
    if (lSpread >= 25) {
      return {
        type: 'Neutral Contrast',
        score: Math.max(0, Math.min(25, 24 + patternDelta)),
        explanation: `High-contrast neutral tones pair effortlessly with crisp tonal separation.${patternNote}`,
      };
    }
    if (lSpread < 10) {
      return {
        type: 'Low-Contrast Neutral',
        score: Math.max(0, Math.min(25, 19 + patternDelta)),
        explanation: `Close tonal neutrals read minimal; adding slight value contrast sharpens structure.${patternNote}`,
      };
    }
    return {
      type: 'Tonal Neutral',
      score: Math.max(0, Math.min(25, 21 + patternDelta)),
      explanation: `Softly layered neutral tones deliver understated architectural balance.${patternNote}`,
    };
  }

  if (chromatic.length === 1) {
    const accentBonus = lSpread >= 18 ? 24 : 22;
    return {
      type: 'Neutral + Accent',
      score: Math.max(0, Math.min(25, accentBonus + patternDelta)),
      explanation: `One chromatic accent anchored by timeless neutrals prevents visual clutter.${patternNote}`,
    };
  }

  const h1 = chromatic[0].hsl.h;
  const h2 = chromatic[1].hsl.h;
  const rawDiff = Math.abs(h1 - h2);
  const hueDiff = Math.min(rawDiff, 360 - rawDiff);

  // Saturation compatibility: two ultra-vivid hues (>68% saturation) clash unless carefully balanced
  const satDiff = Math.abs(chromatic[0].hsl.s - chromatic[1].hsl.s);
  const bothHyperSaturated = chromatic[0].hsl.s > 68 && chromatic[1].hsl.s > 68;
  const saturationAdj = bothHyperSaturated ? -3 : satDiff <= 35 ? 1 : 0;
  const lightnessAdj = lSpread >= 18 ? 1 : lSpread < 8 ? -2 : 0;

  let baseType = 'Contrasting Mix';
  let baseScore = 15;
  let baseText = 'Distinct hues create a bold pairing; neutral footwear helps ground the look.';

  if (hueDiff <= 18) {
    baseType = 'Monochromatic';
    baseScore = 23;
    baseText = 'Closely aligned hues create a cohesive, elongating monochromatic palette.';
  } else if (hueDiff <= 50) {
    baseType = 'Analogous';
    baseScore = 22;
    baseText = 'Adjacent color-wheel hues blend smoothly with natural visual rhythm.';
  } else if (hueDiff >= 150 && hueDiff <= 180) {
    baseType = 'Complementary';
    baseScore = 23;
    baseText = 'Opposite color-wheel tones provide balanced, intentional contrast.';
  } else if (hueDiff >= 105 && hueDiff < 150) {
    baseType = 'Triadic Balance';
    baseScore = 19;
    baseText = 'Structured multi-hue spacing offers expressive contrast when tempered by neutrals.';
  }

  const finalScore = Math.max(
    0,
    Math.min(25, baseScore + saturationAdj + lightnessAdj + patternDelta)
  );
  const satNote = bothHyperSaturated
    ? ' High saturation across multiple pieces increases visual intensity.'
    : '';

  return {
    type: baseType,
    score: finalScore,
    explanation: `${baseText}${satNote}${patternNote}`,
  };
}

export const OCCASION_COMPATIBILITY_MATRIX: Record<
  string,
  {
    primary: FormalityLevel;
    acceptable: FormalityLevel[];
    forbidden: FormalityLevel[];
  }
> = {
  'Casual Hangout': {
    primary: 'Casual',
    acceptable: ['Casual', 'Smart Casual', 'Athletic'],
    forbidden: ['Formal'],
  },
  'Office Day': {
    primary: 'Business',
    acceptable: ['Business', 'Smart Casual', 'Formal'],
    forbidden: ['Athletic'],
  },
  'Job Interview': {
    primary: 'Formal',
    acceptable: ['Formal', 'Business'],
    forbidden: ['Athletic', 'Casual'],
  },
  'Formal Wedding': {
    primary: 'Formal',
    acceptable: ['Formal', 'Business'],
    forbidden: ['Athletic', 'Casual'],
  },
  'Business Meeting': {
    primary: 'Business',
    acceptable: ['Business', 'Formal', 'Smart Casual'],
    forbidden: ['Athletic'],
  },
  University: {
    primary: 'Casual',
    acceptable: ['Casual', 'Smart Casual', 'Athletic'],
    forbidden: ['Formal'],
  },
  Gym: {
    primary: 'Athletic',
    acceptable: ['Athletic', 'Casual'],
    forbidden: ['Formal', 'Business'],
  },
  Party: {
    primary: 'Smart Casual',
    acceptable: ['Smart Casual', 'Casual', 'Formal'],
    forbidden: ['Athletic'],
  },
  Travel: {
    primary: 'Casual',
    acceptable: ['Casual', 'Athletic', 'Smart Casual'],
    forbidden: ['Formal'],
  },
  Date: {
    primary: 'Smart Casual',
    acceptable: ['Smart Casual', 'Business', 'Casual'],
    forbidden: ['Athletic'],
  },
  'Religious or Cultural Event': {
    primary: 'Formal',
    acceptable: ['Formal', 'Business', 'Smart Casual'],
    forbidden: ['Athletic'],
  },
  'Custom Occasion': {
    primary: 'Smart Casual',
    acceptable: ['Smart Casual', 'Casual', 'Business', 'Formal'],
    forbidden: [],
  },
};

const FORMALITY_RANK: Record<FormalityLevel, number> = {
  Athletic: 0,
  Casual: 1,
  'Smart Casual': 2,
  Business: 3,
  Formal: 4,
};

export function getOutfitRole(
  category: string
): 'top' | 'bottom' | 'outerwear' | 'shoes' | 'dress' | 'accessory' {
  switch (category) {
    case 'Shirts':
    case 'T-shirts':
    case 'Sweaters':
      return 'top';
    case 'Trousers':
    case 'Jeans':
      return 'bottom';
    case 'Jackets':
    case 'Hoodies':
      return 'outerwear';
    case 'Shoes':
      return 'shoes';
    case 'Dresses':
      return 'dress';
    default:
      return 'accessory';
  }
}

export function isDressCodeCompatible(
  garment: Garment,
  occasion: string,
  dressCode: string
): boolean {
  const matrix = OCCASION_COMPATIBILITY_MATRIX[occasion];
  const activeCode =
    dressCode && FORMALITY_RANK[dressCode as FormalityLevel] !== undefined
      ? (dressCode as FormalityLevel)
      : matrix?.primary ?? 'Smart Casual';

  // Hard dress-code restrictions
  if (activeCode === 'Formal' && (garment.formality === 'Athletic' || garment.formality === 'Casual')) {
    return false;
  }
  if (activeCode === 'Business' && garment.formality === 'Athletic') {
    return false;
  }
  if (activeCode === 'Athletic' && (garment.formality === 'Formal' || garment.formality === 'Business')) {
    return false;
  }

  // Respect explicit occasion forbidden list unless user overrode with an explicit matching dressCode
  if (matrix && !dressCode && matrix.forbidden.includes(garment.formality)) {
    return false;
  }
  return true;
}

function scoreOccasionFormality(
  items: Garment[],
  occasion: string,
  dressCode: string
): { score: number; reason: string } {
  const matrix = OCCASION_COMPATIBILITY_MATRIX[occasion] ?? OCCASION_COMPATIBILITY_MATRIX['Custom Occasion'];
  const primaryFormality =
    dressCode && FORMALITY_RANK[dressCode as FormalityLevel] !== undefined
      ? (dressCode as FormalityLevel)
      : matrix.primary;
  const acceptable = [primaryFormality, ...matrix.acceptable];

  let totalPoints = 0;
  for (const item of items) {
    if (item.formality === primaryFormality) {
      totalPoints += 30;
    } else if (acceptable.includes(item.formality)) {
      totalPoints += 24;
    } else {
      const diff = Math.abs(FORMALITY_RANK[item.formality] - FORMALITY_RANK[primaryFormality]);
      totalPoints += Math.max(4, 24 - diff * 8);
    }
  }

  const avg = Math.round(totalPoints / Math.max(1, items.length));
  return {
    score: Math.max(0, Math.min(30, avg)),
    reason: `Aligned for ${occasion} (${dressCode || primaryFormality} dress code).`,
  };
}

function currentMonthSeasonTag(): string {
  const m = new Date().getMonth(); // 0..11
  if (m >= 2 && m <= 4) return 'Spring';
  if (m >= 5 && m <= 7) return 'Summer';
  if (m >= 8 && m <= 10) return 'Autumn';
  return 'Winter';
}

function scoreWeather(
  items: Garment[],
  weather: WeatherData | null
): { score: number; explanation: string } {
  if (!weather || weather.weatherIndependent) {
    return {
      score: 16,
      explanation: 'Weather-independent mode selected — versatile layering prioritized.',
    };
  }

  const baseTemp = Number.isFinite(weather.feelsLikeC) ? weather.feelsLikeC : weather.temperatureC;
  const windPenalty = weather.windKph >= WEATHER_SCORING_CONFIG.highWindKph ? -2 : 0;
  const humidHeatBoost =
    baseTemp >= 22 && weather.humidity >= WEATHER_SCORING_CONFIG.highHumidityPct ? 2 : 0;
  const effectiveTemp = baseTemp + windPenalty + humidHeatBoost;

  const rain = weather.rainProbability;
  const hasOuterwear = items.some((i) => getOutfitRole(i.category) === 'outerwear');
  const hasHeavy = items.some(
    (i) =>
      i.fabricWeight === 'heavy' ||
      /wool|cashmere|fleece|down|tweed/i.test(i.fabricType) ||
      i.category === 'Sweaters'
  );
  const hasBreathableLight = items.some(
    (i) =>
      i.fabricWeight === 'light' ||
      /linen|cotton|mesh|seersucker|chambray/i.test(i.fabricType) ||
      i.category === 'T-shirts'
  );

  let score = 13;
  const notes: string[] = [];

  if (effectiveTemp <= WEATHER_SCORING_CONFIG.coldThresholdC) {
    if (hasOuterwear && hasHeavy) {
      score += 7;
      notes.push(`Insulating layer & weight suited for feels-like ${Math.round(effectiveTemp)}°C.`);
    } else if (hasOuterwear || hasHeavy) {
      score += 5;
      notes.push(`Layering included for cool ${Math.round(effectiveTemp)}°C weather.`);
    } else {
      score -= 6;
      notes.push(`Cool at feels-like ${Math.round(effectiveTemp)}°C; adding a jacket or knit helps.`);
    }
  } else if (effectiveTemp >= WEATHER_SCORING_CONFIG.warmThresholdC) {
    if (!hasOuterwear && hasBreathableLight && !hasHeavy) {
      score += 7;
      notes.push(`Breathable, light pieces suit ${Math.round(effectiveTemp)}°C warmth.`);
    } else if (hasOuterwear || hasHeavy) {
      score -= 6;
      notes.push(`Warm at ${Math.round(effectiveTemp)}°C; heavy fabrics or outerwear may overheat.`);
    } else {
      score += 3;
      notes.push(`Moderate weight for ${Math.round(effectiveTemp)}°C.`);
    }
  } else {
    score += 5;
    notes.push(`Balanced for mild ${Math.round(effectiveTemp)}°C conditions.`);
  }

  if (weather.windKph >= WEATHER_SCORING_CONFIG.highWindKph && !hasOuterwear) {
    score -= 2;
    notes.push(`Breezy (${weather.windKph} km/h wind) — outer layer recommended.`);
  }

  if (weather.humidity >= WEATHER_SCORING_CONFIG.highHumidityPct && baseTemp >= 22 && hasHeavy) {
    score -= 2;
    notes.push(`High humidity (${weather.humidity}%) favors lighter weaves.`);
  }

  if (rain >= WEATHER_SCORING_CONFIG.rainThresholdPct) {
    if (hasOuterwear) {
      score += 2;
      notes.push(`Outer layer handles ${rain}% rain probability.`);
    } else {
      score -= 3;
      notes.push(`${rain}% rain chance — consider carrying an outer layer.`);
    }
  }

  // Subtle seasonal tag match bonus (up to +1)
  const seasonNow = currentMonthSeasonTag();
  const seasonFit = items.every(
    (i) => i.seasons.includes('All-Season') || i.seasons.includes(seasonNow) || i.seasons.length === 0
  );
  if (seasonFit) score += 1;

  return {
    score: Math.max(0, Math.min(20, score)),
    explanation: notes.join(' '),
  };
}

function scorePersonalizationAndMood(
  items: Garment[],
  profile: UserProfile | null,
  mood: string,
  preferredColorsInput: string[]
): number {
  let pts = 6; // baseline

  // Bounded undertone match (max +3)
  const undertone = profile?.undertone ?? 'unset';
  if (undertone !== 'unset') {
    const warmKeywords = ['cream', 'beige', 'olive', 'camel', 'brown', 'terracotta', 'mustard'];
    const coolKeywords = ['navy', 'sky', 'blue', 'charcoal', 'grey', 'lavender', 'forest green', 'white', 'black'];
    const matchesUndertone = items.some((item) => {
      const c = item.primaryColor.toLowerCase();
      if (undertone === 'warm') return warmKeywords.some((k) => c.includes(k));
      if (undertone === 'cool') return coolKeywords.some((k) => c.includes(k));
      return true;
    });
    if (matchesUndertone) pts += 3;
  }

  // Bounded preferred color match (max +3)
  const targetColors = [
    ...preferredColorsInput,
    ...(profile?.preferredColors ?? []),
  ].map((c) => c.toLowerCase());

  if (targetColors.length > 0) {
    const hit = items.some((i) =>
      targetColors.some((tc) => i.primaryColor.toLowerCase().includes(tc))
    );
    if (hit) pts += 3;
  }

  // Bounded mood alignment (max +3)
  if (mood === 'Confident & Bold' || mood === 'Creative') {
    const hasContrast = items.some((i) => !isNeutralHsl(hexToHsl(i.primaryColorHex)));
    if (hasContrast) pts += 3;
  } else if (mood === 'Minimal' || mood === 'Relaxed' || mood === 'Low-Energy') {
    const neutralCount = items.filter((i) => isNeutralHsl(hexToHsl(i.primaryColorHex))).length;
    if (neutralCount >= 2) pts += 3;
  } else if (mood === 'Professional') {
    const structured = items.some((i) => i.formality === 'Business' || i.formality === 'Formal');
    if (structured) pts += 3;
  } else if (mood === 'Energetic') {
    const lightOrAthletic = items.some(
      (i) => i.formality === 'Athletic' || i.formality === 'Casual' || i.fabricWeight === 'light'
    );
    if (lightOrAthletic) pts += 3;
  }

  return Math.max(0, Math.min(15, pts));
}

export function applyTimeDecay(weight: number, ageDays: number): number {
  if (!Number.isFinite(weight) || weight === 0) return 0;
  const safeDays = Math.max(0, ageDays);
  const decayFactor = Math.pow(0.5, safeDays / PREFERENCE_HALF_LIFE_DAYS);
  return weight * decayFactor;
}

export function clampPreferenceWeight(w: number): number {
  return Number(
    Math.max(PREFERENCE_WEIGHT_MIN, Math.min(PREFERENCE_WEIGHT_MAX, w)).toFixed(2)
  );
}

function scorePreferenceHistory(
  items: Garment[],
  profile: UserProfile | null,
  referenceTimeMs?: number
): number {
  if (!profile) return 5;
  let pts = 5;
  const colorWeights = profile.learnedColorWeights ?? {};
  const formalityWeights = profile.learnedFormalityWeights ?? {};
  const categoryWeights = profile.learnedCategoryWeights ?? {};

  const nowMs = referenceTimeMs ?? profile.preferenceUpdatedAtMs ?? 0;
  const ageDays =
    profile.preferenceUpdatedAtMs && nowMs > profile.preferenceUpdatedAtMs
      ? (nowMs - profile.preferenceUpdatedAtMs) / (1000 * 60 * 60 * 24)
      : 0;

  let itemDeltaSum = 0;
  for (const item of items) {
    const cw = applyTimeDecay(clampPreferenceWeight(colorWeights[item.primaryColor.toLowerCase()] ?? 0), ageDays);
    const fw = applyTimeDecay(clampPreferenceWeight(formalityWeights[item.formality] ?? 0), ageDays);
    const catW = applyTimeDecay(clampPreferenceWeight(categoryWeights[item.category] ?? 0), ageDays);

    itemDeltaSum += cw * 0.4 + fw * 0.4 + catW * 0.25;
  }

  // Average across items and cap so preference history stays bounded within 0..10
  const avgDelta = itemDeltaSum / Math.max(1, items.length);
  pts += Math.max(-5, Math.min(5, avgDelta));
  return Math.max(0, Math.min(10, Math.round(pts)));
}

export function computeOutfitScore(
  items: Garment[],
  params: {
    occasion: string;
    dressCode: string;
    mood: string;
    weather: WeatherData | null;
    profile: UserProfile | null;
    preferredColors?: string[];
    referenceTimeMs?: number;
  }
): {
  total: number;
  breakdown: OutfitScoreBreakdown;
  colorHarmonyType: string;
  colorHarmonyExplanation: string;
  weatherExplanation: string;
  stylingExplanation: string;
} {
  const occ = scoreOccasionFormality(items, params.occasion, params.dressCode);
  const harmony = evaluateColorHarmony(
    items.map((i) => i.primaryColorHex),
    {
      patterns: items.map((i) => i.pattern),
      weights: items.map((i) => {
        const role = getOutfitRole(i.category);
        return role === 'dress' || role === 'top' || role === 'bottom' ? 2 : 1;
      }),
    }
  );
  const weatherRes = scoreWeather(items, params.weather);
  const persPts = scorePersonalizationAndMood(
    items,
    params.profile,
    params.mood,
    params.preferredColors ?? []
  );
  const histPts = scorePreferenceHistory(items, params.profile, params.referenceTimeMs);

  const total = Math.max(
    0,
    Math.min(100, Math.round(occ.score + harmony.score + weatherRes.score + persPts + histPts))
  );

  const itemSummary = items.map((i) => `${i.primaryColor} ${i.name}`).join(' + ');
  const stylingExplanation = `Built around ${itemSummary} for a ${params.mood.toLowerCase()} ${params.occasion.toLowerCase()} look. ${harmony.explanation}`;

  return {
    total,
    breakdown: {
      occasionFormality: occ.score,
      colorHarmony: harmony.score,
      weatherSuitability: weatherRes.score,
      personalizationAndMood: persPts,
      preferenceHistory: histPts,
    },
    colorHarmonyType: harmony.type,
    colorHarmonyExplanation: harmony.explanation,
    weatherExplanation: weatherRes.explanation,
    stylingExplanation,
  };
}

export function toSnapshot(garment: Garment): OutfitItemSnapshot {
  return {
    garmentId: garment.id,
    role: getOutfitRole(garment.category),
    name: garment.name,
    category: garment.category,
    primaryColor: garment.primaryColor,
    primaryColorHex: garment.primaryColorHex,
    formality: garment.formality,
    imageRef: garment.imageRef,
  };
}

export interface GenerateOutfitsResult {
  outfits: Array<Omit<Outfit, 'id' | 'userId' | 'createdAt' | 'updatedAt'>>;
  missingNotice?: string;
  missingRoles: string[];
}

export function generateOutfitRecommendations(params: {
  garments: Garment[];
  occasion: string;
  dressCode: string;
  mood: string;
  weather: WeatherData | null;
  profile: UserProfile | null;
  preferredColors?: string[];
  excludeOutfitSignatures?: string[];
  referenceTimeMs?: number;
}): GenerateOutfitsResult {
  // CRITICAL HARD CONSTRAINT 1: Strictly filter to Available garments only
  const available = params.garments.filter((g) => g.status === 'available');

  // CRITICAL HARD CONSTRAINT 2: Dress-code & occasion compatibility filter
  const compatible = available.filter((g) =>
    isDressCodeCompatible(g, params.occasion, params.dressCode)
  );

  const tops = compatible.filter((g) => getOutfitRole(g.category) === 'top');
  const bottoms = compatible.filter((g) => getOutfitRole(g.category) === 'bottom');
  const dresses = compatible.filter((g) => getOutfitRole(g.category) === 'dress');
  const outerwear = compatible.filter((g) => getOutfitRole(g.category) === 'outerwear');
  const shoes = compatible.filter((g) => getOutfitRole(g.category) === 'shoes');

  const missingRoles: string[] = [];
  const hasTwoPiece = tops.length > 0 && bottoms.length > 0;
  const hasDress = dresses.length > 0;

  if (!hasTwoPiece && !hasDress) {
    if (tops.length === 0) missingRoles.push('Available Top (Shirt, T-shirt, or Sweater)');
    if (bottoms.length === 0) missingRoles.push('Available Bottom (Trousers or Jeans)');
  }
  if (shoes.length === 0) {
    missingRoles.push('Available Shoes');
  }

  if ((!hasTwoPiece && !hasDress) || shoes.length === 0) {
    const unavailableCount = params.garments.filter((g) => g.status !== 'available').length;
    const dressCodeExcluded = available.length - compatible.length;
    const hints: string[] = [];
    if (unavailableCount > 0) {
      hints.push(`You currently have ${unavailableCount} item(s) in laundry or archived.`);
    }
    if (dressCodeExcluded > 0) {
      hints.push(
        `${dressCodeExcluded} available item(s) were excluded because they conflict with the ${params.dressCode || params.occasion} dress code.`
      );
    }
    return {
      outfits: [],
      missingRoles,
      missingNotice: `Insufficient available wardrobe items to assemble a complete outfit: missing ${missingRoles.join(' and ')}.${hints.length ? ' ' + hints.join(' ') : ''} Add compatible items or mark laundry items as Available.`,
    };
  }

  const candidates: Array<{
    items: Garment[];
    signature: string;
    scored: ReturnType<typeof computeOutfitScore>;
  }> = [];

  const needLayer =
    params.weather &&
    !params.weather.weatherIndependent &&
    (params.weather.feelsLikeC ?? params.weather.temperatureC) <= WEATHER_SCORING_CONFIG.coolThresholdC;
  const layerOptions: Array<Garment | null> =
    outerwear.length > 0 ? (needLayer ? [...outerwear, null] : [null, ...outerwear]) : [null];

  if (hasTwoPiece) {
    for (const top of tops.slice(0, 12)) {
      for (const bottom of bottoms.slice(0, 10)) {
        if (top.id === bottom.id) continue;
        for (const shoe of shoes.slice(0, 8)) {
          if (shoe.id === top.id || shoe.id === bottom.id) continue;
          for (const layer of layerOptions.slice(0, 3)) {
            if (layer && (layer.id === top.id || layer.id === bottom.id || layer.id === shoe.id)) {
              continue;
            }
            const items = layer ? [top, bottom, layer, shoe] : [top, bottom, shoe];
            const signature = items
              .map((i) => i.id)
              .sort()
              .join('|');
            if (params.excludeOutfitSignatures?.includes(signature)) continue;
            const scored = computeOutfitScore(items, params);
            candidates.push({ items, signature, scored });
          }
        }
      }
    }
  }

  if (hasDress) {
    for (const dress of dresses.slice(0, 8)) {
      for (const shoe of shoes.slice(0, 8)) {
        if (shoe.id === dress.id) continue;
        for (const layer of layerOptions.slice(0, 2)) {
          if (layer && (layer.id === dress.id || layer.id === shoe.id)) continue;
          const items = layer ? [dress, layer, shoe] : [dress, shoe];
          const signature = items
            .map((i) => i.id)
            .sort()
            .join('|');
          if (params.excludeOutfitSignatures?.includes(signature)) continue;
          const scored = computeOutfitScore(items, params);
          candidates.push({ items, signature, scored });
        }
      }
    }
  }

  // Deterministic tie-breaking by score descending, then signature ascending
  candidates.sort((a, b) => {
    if (b.scored.total !== a.scored.total) return b.scored.total - a.scored.total;
    return a.signature.localeCompare(b.signature);
  });

  const selected: typeof candidates = [];
  const usedSignatures = new Set<string>();
  const topUsageCount = new Map<string, number>();

  for (const cand of candidates) {
    if (usedSignatures.has(cand.signature)) continue;
    const primaryId = cand.items[0].id;
    const count = topUsageCount.get(primaryId) ?? 0;
    if (selected.length < 3 && (count === 0 || candidates.length <= 6)) {
      selected.push(cand);
      usedSignatures.add(cand.signature);
      topUsageCount.set(primaryId, count + 1);
    }
    if (selected.length === 3) break;
  }

  if (selected.length < 3) {
    for (const cand of candidates) {
      if (usedSignatures.has(cand.signature)) continue;
      selected.push(cand);
      usedSignatures.add(cand.signature);
      if (selected.length === 3) break;
    }
  }

  const weatherSummary =
    params.weather && !params.weather.weatherIndependent
      ? `${params.weather.locationName} · ${Math.round(params.weather.temperatureC)}°C (feels ${Math.round(params.weather.feelsLikeC ?? params.weather.temperatureC)}°C) · ${params.weather.condition}`
      : 'Weather-independent styling';

  const outfits = selected.map((c, idx) => ({
    title: `${params.occasion} Edit #${idx + 1}`,
    occasion: params.occasion,
    dressCode: params.dressCode,
    mood: params.mood,
    garmentIds: c.items.map((i) => i.id),
    itemsSnapshot: c.items.map(toSnapshot),
    score: c.scored.total,
    scoreBreakdown: c.scored.breakdown,
    colorHarmonyType: c.scored.colorHarmonyType,
    colorHarmonyExplanation: c.scored.colorHarmonyExplanation,
    weatherExplanation: c.scored.weatherExplanation,
    stylingExplanation: c.scored.stylingExplanation,
    weatherSummary,
    status: 'recommended' as const,
    rating: 0,
    feedbackNote: '',
    wornConfirmedDates: [],
    processedFeedbackEvents: [],
  }));

  return {
    outfits,
    missingRoles: [],
  };
}

export function swapOutfitGarment(params: {
  outfit: Outfit;
  roleToSwap: OutfitItemSnapshot['role'];
  newGarmentId?: string;
  garments: Garment[];
  weather: WeatherData | null;
  profile: UserProfile | null;
}): { updatedOutfit: Outfit; swappedName: string } | { error: string } {
  const available = params.garments.filter((g) => g.status === 'available');
  const currentGarments = params.outfit.garmentIds
    .map((id) => available.find((g) => g.id === id) ?? params.garments.find((g) => g.id === id))
    .filter((g): g is Garment => Boolean(g));

  const targetIdx = currentGarments.findIndex((g) => getOutfitRole(g.category) === params.roleToSwap);
  if (targetIdx === -1) {
    return { error: `No ${params.roleToSwap} item in this outfit to swap.` };
  }

  const currentItem = currentGarments[targetIdx];
  const replacements = available.filter(
    (g) =>
      getOutfitRole(g.category) === params.roleToSwap &&
      g.id !== currentItem.id &&
      !currentGarments.some((existing) => existing.id === g.id)
  );

  if (replacements.length === 0) {
    return { error: `No other available ${params.roleToSwap} items in your wardrobe.` };
  }

  let chosen: Garment;
  if (params.newGarmentId) {
    const found = replacements.find((r) => r.id === params.newGarmentId);
    if (!found) return { error: 'Selected replacement garment is not available.' };
    chosen = found;
  } else {
    let best = replacements[0];
    let bestScore = -1;
    for (const candidate of replacements) {
      const nextItems = [...currentGarments];
      nextItems[targetIdx] = candidate;
      const scored = computeOutfitScore(nextItems, {
        occasion: params.outfit.occasion,
        dressCode: params.outfit.dressCode,
        mood: params.outfit.mood,
        weather: params.weather,
        profile: params.profile,
      });
      if (scored.total > bestScore) {
        bestScore = scored.total;
        best = candidate;
      }
    }
    chosen = best;
  }

  const nextItems = [...currentGarments];
  nextItems[targetIdx] = chosen;
  const scored = computeOutfitScore(nextItems, {
    occasion: params.outfit.occasion,
    dressCode: params.outfit.dressCode,
    mood: params.outfit.mood,
    weather: params.weather,
    profile: params.profile,
  });

  const updatedOutfit: Outfit = {
    ...params.outfit,
    garmentIds: nextItems.map((i) => i.id),
    itemsSnapshot: nextItems.map(toSnapshot),
    score: scored.total,
    scoreBreakdown: scored.breakdown,
    colorHarmonyType: scored.colorHarmonyType,
    colorHarmonyExplanation: scored.colorHarmonyExplanation,
    weatherExplanation: scored.weatherExplanation,
    stylingExplanation: scored.stylingExplanation,
  };

  return { updatedOutfit, swappedName: chosen.name };
}
