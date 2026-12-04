import { ciede2000Hex, NAMED_PALETTE_18 } from './colorScience';
import {
  AnalyzedGarmentAttributes,
  AttributeConfidenceMap,
  ColorPredictionMethod,
  DEFAULT_WASH_RULES,
  FabricWeight,
  FORMALITY_LEVELS,
  FormalityLevel,
  GARMENT_CATEGORIES,
  GARMENT_PATTERNS,
  GarmentCategory,
  SEASONS,
  SeasonTag,
  SecondaryColorDetail,
  ValidationStatus,
} from '../types/bestfit';

const ALLOWED_HEX_RE = /^#[0-9A-Fa-f]{6}$/;

const CATEGORY_ALIASES: Record<string, { category: GarmentCategory; subcategory: string }> = {
  shirt: { category: 'Shirts', subcategory: 'Shirt' },
  blouse: { category: 'Shirts', subcategory: 'Blouse' },
  kurta: { category: 'Shirts', subcategory: 'Kurta' },
  kurtas: { category: 'Shirts', subcategory: 'Kurta' },
  'button down': { category: 'Shirts', subcategory: 'Button-Down Shirt' },
  'button up': { category: 'Shirts', subcategory: 'Button-Up Shirt' },
  'polo shirt': { category: 'Shirts', subcategory: 'Polo Shirt' },
  top: { category: 'T-shirts', subcategory: 'Top' },
  tops: { category: 'T-shirts', subcategory: 'Top' },
  tunic: { category: 'T-shirts', subcategory: 'Tunic' },
  tunics: { category: 'T-shirts', subcategory: 'Tunic' },
  tee: { category: 'T-shirts', subcategory: 'T-Shirt' },
  't shirt': { category: 'T-shirts', subcategory: 'T-Shirt' },
  tshirt: { category: 'T-shirts', subcategory: 'T-Shirt' },
  tshirts: { category: 'T-shirts', subcategory: 'T-Shirt' },
  'tank top': { category: 'T-shirts', subcategory: 'Tank Top' },
  'crop top': { category: 'T-shirts', subcategory: 'Crop Top' },
  pants: { category: 'Trousers', subcategory: 'Pants' },
  shorts: { category: 'Trousers', subcategory: 'Shorts' },
  chinos: { category: 'Trousers', subcategory: 'Chinos' },
  leggings: { category: 'Trousers', subcategory: 'Leggings' },
  joggers: { category: 'Trousers', subcategory: 'Joggers' },
  jean: { category: 'Jeans', subcategory: 'Jeans' },
  dress: { category: 'Dresses', subcategory: 'Dress' },
  jumpsuit: { category: 'Dresses', subcategory: 'Jumpsuit' },
  romper: { category: 'Dresses', subcategory: 'Romper' },
  blazer: { category: 'Jackets', subcategory: 'Blazer' },
  blazers: { category: 'Jackets', subcategory: 'Blazer' },
  coat: { category: 'Jackets', subcategory: 'Coat' },
  overcoat: { category: 'Jackets', subcategory: 'Overcoat' },
  windbreaker: { category: 'Jackets', subcategory: 'Windbreaker' },
  parka: { category: 'Jackets', subcategory: 'Parka' },
  hoodie: { category: 'Hoodies', subcategory: 'Hoodie' },
  sweatshirt: { category: 'Hoodies', subcategory: 'Sweatshirt' },
  sweatshirts: { category: 'Hoodies', subcategory: 'Sweatshirt' },
  sweater: { category: 'Sweaters', subcategory: 'Sweater' },
  jumper: { category: 'Sweaters', subcategory: 'Jumper' },
  cardigan: { category: 'Sweaters', subcategory: 'Cardigan' },
  shoe: { category: 'Shoes', subcategory: 'Shoes' },
  'casual shoes': { category: 'Shoes', subcategory: 'Casual Shoes' },
  'formal shoes': { category: 'Shoes', subcategory: 'Formal Shoes' },
  'sports shoes': { category: 'Shoes', subcategory: 'Sports Shoes' },
  sneaker: { category: 'Shoes', subcategory: 'Sneakers' },
  sneakers: { category: 'Shoes', subcategory: 'Sneakers' },
  boots: { category: 'Shoes', subcategory: 'Boots' },
  sandals: { category: 'Shoes', subcategory: 'Sandals' },
  heels: { category: 'Shoes', subcategory: 'Heels' },
  flats: { category: 'Shoes', subcategory: 'Flats' },
  'flip flops': { category: 'Shoes', subcategory: 'Flip Flops' },
  bag: { category: 'Accessories', subcategory: 'Bag' },
  handbag: { category: 'Accessories', subcategory: 'Handbag' },
  handbags: { category: 'Accessories', subcategory: 'Handbag' },
  backpack: { category: 'Accessories', subcategory: 'Backpack' },
  backpacks: { category: 'Accessories', subcategory: 'Backpack' },
  watch: { category: 'Accessories', subcategory: 'Watch' },
  watches: { category: 'Accessories', subcategory: 'Watch' },
  belt: { category: 'Accessories', subcategory: 'Belt' },
  belts: { category: 'Accessories', subcategory: 'Belt' },
  sunglasses: { category: 'Accessories', subcategory: 'Sunglasses' },
  jewelry: { category: 'Accessories', subcategory: 'Jewelry' },
  wallet: { category: 'Accessories', subcategory: 'Wallet' },
  wallets: { category: 'Accessories', subcategory: 'Wallet' },
};

const COLOR_SYNONYMS: Record<string, string> = {
  navy: 'Midnight Navy',
  'dark blue': 'Midnight Navy',
  'midnight blue': 'Midnight Navy',
  'light blue': 'Sky Blue',
  'baby blue': 'Sky Blue',
  blue: 'Denim Blue',
  cobalt: 'Denim Blue',
  'off white': 'Cream',
  'off-white': 'Cream',
  ivory: 'Cream',
  ecru: 'Cream',
  tan: 'Beige',
  sand: 'Beige',
  khaki: 'Beige',
  oatmeal: 'Beige',
  cognac: 'Camel',
  caramel: 'Camel',
  grey: 'Slate Grey',
  gray: 'Slate Grey',
  'light grey': 'Slate Grey',
  'dark grey': 'Charcoal',
  'dark gray': 'Charcoal',
  maroon: 'Burgundy',
  wine: 'Burgundy',
  crimson: 'Burgundy',
  rust: 'Terracotta',
  ochre: 'Mustard',
  yellow: 'Mustard',
  gold: 'Mustard',
  pink: 'Blush Pink',
  rose: 'Blush Pink',
  lilac: 'Lavender',
  purple: 'Lavender',
  green: 'Forest Green',
  'dark green': 'Forest Green',
  sage: 'Olive',
  'army green': 'Olive',
};

export function mapToControlledColor(
  rawColor: unknown,
  rawHex: unknown
): { name: string; hex: string; corrected: boolean } {
  const cleanedName = typeof rawColor === 'string' ? rawColor.trim() : '';
  const exact = NAMED_PALETTE_18.find(
    (p) => p.name.toLowerCase() === cleanedName.toLowerCase()
  );
  if (exact) {
    const hexValid = typeof rawHex === 'string' && ALLOWED_HEX_RE.test(rawHex.trim());
    return {
      name: exact.name,
      hex: hexValid ? rawHex.trim().toUpperCase() : exact.hex,
      corrected: !hexValid,
    };
  }

  const synonymTarget = COLOR_SYNONYMS[cleanedName.toLowerCase()];
  if (synonymTarget) {
    const matched = NAMED_PALETTE_18.find((p) => p.name === synonymTarget)!;
    return { name: matched.name, hex: matched.hex, corrected: true };
  }

  if (typeof rawHex === 'string' && ALLOWED_HEX_RE.test(rawHex.trim())) {
    let best = NAMED_PALETTE_18[0];
    let bestDist = Infinity;
    for (const p of NAMED_PALETTE_18) {
      const d = ciede2000Hex(rawHex.trim(), p.hex);
      if (d < bestDist) {
        bestDist = d;
        best = p;
      }
    }
    return { name: best.name, hex: rawHex.trim().toUpperCase(), corrected: true };
  }

  return { name: 'Slate Grey', hex: '#6E7485', corrected: true };
}

function clamp01(val: unknown, fallback: number): number {
  if (typeof val !== 'number' || Number.isNaN(val)) return fallback;
  return Number(Math.max(0, Math.min(1, val)).toFixed(2));
}

export interface GarmentValidationResult {
  valid: boolean;
  validationStatus: ValidationStatus;
  correctionsApplied: string[];
  errors: string[];
  attributes?: AnalyzedGarmentAttributes;
}

export function validateGarmentPrediction(
  raw: unknown,
  fallbackHints?: { detectedColorName?: string; detectedColorHex?: string; source?: string }
): GarmentValidationResult {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {
      valid: false,
      validationStatus: 'rejected',
      correctionsApplied: [],
      errors: ['Prediction payload must be a JSON object.'],
    };
  }

  const d = raw as Record<string, unknown>;
  const errors: string[] = [];
  const correctionsApplied: string[] = [];

  if (typeof d.name !== 'string' || d.name.trim().length < 2) {
    errors.push('Missing or invalid garment name.');
  }

  const rawCat = typeof d.category === 'string' ? d.category.trim() : '';
  const normalizedRawCategory = rawCat.toLowerCase().replace(/[-_]+/g, ' ').replace(/\s+/g, ' ');
  const matchedCat = GARMENT_CATEGORIES.find(
    (c) => c.toLowerCase() === rawCat.toLowerCase()
  );
  const categoryAlias = CATEGORY_ALIASES[normalizedRawCategory];
  if (!matchedCat && categoryAlias) {
    correctionsApplied.push(
      `Mapped category "${rawCat}" to "${categoryAlias.category}" and kept its specific type.`
    );
  } else if (!matchedCat) {
    if (!rawCat) {
      errors.push('Missing category field.');
    } else {
      correctionsApplied.push(`Mapped unknown category "${rawCat}" to "Other".`);
    }
  }
  const category: GarmentCategory = matchedCat ?? categoryAlias?.category ?? 'Other';

  if (errors.length > 0) {
    return {
      valid: false,
      validationStatus: 'rejected',
      correctionsApplied,
      errors,
    };
  }

  // Primary Color & Hex validation
  const colorRes = mapToControlledColor(
    d.primaryColor ?? fallbackHints?.detectedColorName,
    d.primaryColorHex ?? fallbackHints?.detectedColorHex
  );
  if (colorRes.corrected) {
    correctionsApplied.push(
      `Normalized primaryColor "${String(d.primaryColor ?? '')}" to "${colorRes.name}".`
    );
  }

  // Pattern normalization against controlled vocabulary
  const rawPattern = typeof d.pattern === 'string' ? d.pattern.trim() : '';
  const normalizedRawPattern = rawPattern.toLowerCase().replace(/[-_]+/g, ' ').replace(/\s+/g, ' ');
  const matchedPattern = GARMENT_PATTERNS.find(
    (p) => p.toLowerCase() === rawPattern.toLowerCase()
  );
  let pattern: string = matchedPattern ?? 'Unknown';
  if (!matchedPattern && rawPattern) {
    if (normalizedRawPattern.includes('stripe')) pattern = 'Striped';
    else if (normalizedRawPattern.includes('plaid') || normalizedRawPattern.includes('check'))
      pattern = 'Checked / Plaid';
    else if (normalizedRawPattern.includes('floral')) pattern = 'Floral';
    else if (normalizedRawPattern.includes('knit') || normalizedRawPattern.includes('rib'))
      pattern = 'Textured / Knit';
    else if (normalizedRawPattern.includes('print') || normalizedRawPattern.includes('graphic'))
      pattern = 'Graphic / Print';
    else if (normalizedRawPattern.includes('dot')) pattern = 'Polka Dot';
    else if (normalizedRawPattern.includes('plain') || normalizedRawPattern.includes('solid'))
      pattern = 'Solid';
    correctionsApplied.push(`Mapped pattern "${rawPattern}" to controlled label "${pattern}".`);
  }

  // Formality normalization
  const rawFormality = typeof d.formality === 'string' ? d.formality.trim() : '';
  const matchedFormality = FORMALITY_LEVELS.find(
    (f) => f.toLowerCase() === rawFormality.toLowerCase()
  );
  const formality: FormalityLevel = matchedFormality ?? 'Smart Casual';
  if (!matchedFormality) {
    correctionsApplied.push(`Normalized formality "${rawFormality}" to "${formality}".`);
  }

  // Fabric Weight — strictly preserve 'unknown' when visually unverifiable
  const rawWeight = typeof d.fabricWeight === 'string' ? d.fabricWeight.trim().toLowerCase() : '';
  const validWeights: FabricWeight[] = ['light', 'medium', 'heavy', 'unknown'];
  const fabricWeight: FabricWeight = validWeights.includes(rawWeight as FabricWeight)
    ? (rawWeight as FabricWeight)
    : 'unknown';
  if (rawWeight && !validWeights.includes(rawWeight as FabricWeight)) {
    correctionsApplied.push(`Coerced invalid fabricWeight "${rawWeight}" to "unknown".`);
  }

  // Fabric Type — never fabricate if absent or empty
  const rawFabric = typeof d.fabricType === 'string' ? d.fabricType.trim() : '';
  const fabricType = rawFabric.length > 0 ? rawFabric.slice(0, 80) : 'Unknown';
  if (!rawFabric) {
    correctionsApplied.push('Missing fabricType set to "Unknown".');
  }

  // Seasons
  const rawSeasons = Array.isArray(d.seasons) ? d.seasons : [];
  const seasons: SeasonTag[] = rawSeasons
    .map((s) => SEASONS.find((valid) => valid.toLowerCase() === String(s).toLowerCase()))
    .filter((s): s is SeasonTag => Boolean(s));
  if (seasons.length === 0) {
    seasons.push('All-Season');
    correctionsApplied.push('Defaulted empty/invalid seasons to ["All-Season"].');
  }

  // Secondary colors
  const secondaryColors = Array.isArray(d.secondaryColors)
    ? d.secondaryColors
        .map((c) => String(c).trim())
        .filter((c) => c.length > 0 && c.toLowerCase() !== colorRes.name.toLowerCase())
        .slice(0, 4)
    : [];

  // Confidence & attribute-level confidence
  const overallConf = clamp01(d.confidence, 0.72);
  const rawAttrConf =
    d.attributeConfidence && typeof d.attributeConfidence === 'object'
      ? (d.attributeConfidence as Record<string, unknown>)
      : {};
  const attributeConfidence: AttributeConfidenceMap = {
    category: clamp01(rawAttrConf.category, overallConf),
    primaryColor: clamp01(rawAttrConf.primaryColor, overallConf),
    pattern: clamp01(rawAttrConf.pattern, overallConf),
    fabricType: clamp01(
      rawAttrConf.fabricType,
      fabricType.toLowerCase() === 'unknown' ? 0.25 : Math.min(0.8, overallConf)
    ),
    fabricWeight: clamp01(
      rawAttrConf.fabricWeight,
      fabricWeight === 'unknown' ? 0.25 : Math.min(0.8, overallConf)
    ),
    formality: clamp01(rawAttrConf.formality, overallConf),
    seasons: clamp01(rawAttrConf.seasons, Math.min(0.85, overallConf)),
  };

  const rawObs =
    d.visualObservations && typeof d.visualObservations === 'object'
      ? (d.visualObservations as Record<string, unknown>)
      : {};
  const rawInf =
    d.inferredProperties && typeof d.inferredProperties === 'object'
      ? (d.inferredProperties as Record<string, unknown>)
      : {};

  const washAfterWears =
    typeof d.washAfterWears === 'number' &&
    Number.isFinite(d.washAfterWears) &&
    d.washAfterWears >= 0 &&
    d.washAfterWears <= 30
      ? category === 'Shoes' || category === 'Accessories'
        ? 0
        : Math.round(d.washAfterWears)
      : DEFAULT_WASH_RULES[category] ?? 1;

  const validColorMethods: ColorPredictionMethod[] = [
    'custom_ml',
    'canvas_deterministic_fallback',
    'user_manual',
  ];
  const colorMethod: ColorPredictionMethod | undefined = validColorMethods.includes(
    d.colorMethod as ColorPredictionMethod
  )
    ? (d.colorMethod as ColorPredictionMethod)
    : undefined;

  const secondaryColorDetails: SecondaryColorDetail[] | undefined = Array.isArray(
    d.secondaryColorDetails
  )
    ? (d.secondaryColorDetails as Array<Record<string, unknown>>)
        .filter((item) => item && typeof item === 'object' && typeof item.name === 'string')
        .slice(0, 4)
        .map((item) => ({
          name: String(item.name).slice(0, 40),
          bestfitName:
            typeof item.bestfitName === 'string' ? item.bestfitName.slice(0, 40) : undefined,
          hex:
            typeof item.hex === 'string' && ALLOWED_HEX_RE.test(item.hex.trim())
              ? item.hex.trim().toUpperCase()
              : '#6E7485',
          detectedHex:
            typeof item.detectedHex === 'string' && ALLOWED_HEX_RE.test(item.detectedHex.trim())
              ? item.detectedHex.trim().toUpperCase()
              : undefined,
          percentage:
            typeof item.percentage === 'number' && Number.isFinite(item.percentage)
              ? Number(Math.max(0, Math.min(100, item.percentage)).toFixed(1))
              : 0,
        }))
    : undefined;

  let classProbabilities: Record<string, number> | undefined;
  if (d.classProbabilities && typeof d.classProbabilities === 'object' && !Array.isArray(d.classProbabilities)) {
    const cleanProbs: Record<string, number> = {};
    for (const [k, v] of Object.entries(d.classProbabilities as Record<string, unknown>).slice(0, 20)) {
      if (typeof v === 'number' && Number.isFinite(v)) {
        cleanProbs[String(k).slice(0, 40)] = Number(Math.max(0, Math.min(1, v)).toFixed(4));
      }
    }
    if (Object.keys(cleanProbs).length > 0) {
      classProbabilities = cleanProbs;
    }
  }

  const attributes: AnalyzedGarmentAttributes = {
    name: String(d.name).trim().slice(0, 120),
    category,
    subcategory:
      (typeof d.subcategory === 'string' ? d.subcategory.trim() : '') ||
      (!matchedCat ? categoryAlias?.subcategory : undefined) ||
      '',
    primaryColor: colorRes.name,
    primaryColorHex: colorRes.hex,
    secondaryColors,
    pattern,
    fabricType,
    fabricWeight,
    formality,
    seasons,
    description: typeof d.description === 'string' ? d.description.trim().slice(0, 500) : '',
    confidence: overallConf,
    attributeConfidence,
    visualObservations: {
      silhouette:
        typeof rawObs.silhouette === 'string'
          ? rawObs.silhouette.slice(0, 160)
          : `${category} silhouette observed in frame.`,
      visibleDetails: Array.isArray(rawObs.visibleDetails)
        ? rawObs.visibleDetails.map((x) => String(x).slice(0, 80)).slice(0, 6)
        : [],
      colorConfidenceNote:
        typeof rawObs.colorConfidenceNote === 'string'
          ? rawObs.colorConfidenceNote.slice(0, 200)
          : '',
    },
    inferredProperties: {
      formalityReasoning:
        typeof rawInf.formalityReasoning === 'string'
          ? rawInf.formalityReasoning.slice(0, 220)
          : '',
      seasonReasoning:
        typeof rawInf.seasonReasoning === 'string'
          ? rawInf.seasonReasoning.slice(0, 220)
          : '',
      fabricAssumed:
        typeof rawInf.fabricAssumed === 'boolean'
          ? rawInf.fabricAssumed
          : fabricType.toLowerCase() !== 'unknown',
    },
    validationStatus: correctionsApplied.length > 0 ? 'corrected' : 'accepted',
    correctionsApplied,
    source: fallbackHints?.source || String(d.source || 'Cloudflare Workers AI'),
    washAfterWears,
    ...(typeof d.colorModelVersion === 'string'
      ? { colorModelVersion: d.colorModelVersion.slice(0, 80) }
      : {}),
    ...(colorMethod ? { colorMethod } : {}),
    ...(typeof d.colorConfidence === 'number' && Number.isFinite(d.colorConfidence)
      ? { colorConfidence: clamp01(d.colorConfidence, attributeConfidence.primaryColor) }
      : {}),
    ...(typeof d.colorPredictedAt === 'string'
      ? { colorPredictedAt: d.colorPredictedAt.slice(0, 64) }
      : {}),
    ...(typeof d.colorReviewRequired === 'boolean'
      ? { colorReviewRequired: d.colorReviewRequired }
      : {}),
    ...(d.colorReviewReason !== undefined
      ? {
          colorReviewReason:
            typeof d.colorReviewReason === 'string' ? d.colorReviewReason.slice(0, 200) : null,
        }
      : {}),
    ...(secondaryColorDetails ? { secondaryColorDetails } : {}),
    ...(classProbabilities ? { classProbabilities } : {}),
    ...(typeof d.predictedCanonicalColor === 'string'
      ? { predictedCanonicalColor: d.predictedCanonicalColor.slice(0, 40) }
      : {}),
  };

  return {
    valid: true,
    validationStatus: correctionsApplied.length > 0 ? 'corrected' : 'accepted',
    correctionsApplied,
    errors: [],
    attributes,
  };
}

export interface SkinValidationResult {
  valid: boolean;
  validationStatus: ValidationStatus;
  correctionsApplied: string[];
  errors: string[];
  data?: {
    undertone: 'warm' | 'cool' | 'neutral';
    contrastLevel: 'high' | 'medium' | 'low';
    confidence: number;
    recommendedColors: string[];
    avoidColors: string[];
    notes: string;
    uncertaintyReasons: string[];
  };
}

export function validateSkinPrediction(raw: unknown): SkinValidationResult {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {
      valid: false,
      validationStatus: 'rejected',
      correctionsApplied: [],
      errors: ['Skin prediction payload must be an object.'],
    };
  }
  const d = raw as Record<string, unknown>;
  const correctionsApplied: string[] = [];

  const rawTone = typeof d.undertone === 'string' ? d.undertone.trim().toLowerCase() : '';
  const validTones = ['warm', 'cool', 'neutral'] as const;
  if (!validTones.includes(rawTone as (typeof validTones)[number])) {
    return {
      valid: false,
      validationStatus: 'rejected',
      correctionsApplied,
      errors: [`Invalid undertone "${rawTone}". Expected warm, cool, or neutral.`],
    };
  }

  const rawContrast =
    typeof d.contrastLevel === 'string' ? d.contrastLevel.trim().toLowerCase() : '';
  const validContrasts = ['high', 'medium', 'low'] as const;
  const contrastLevel = validContrasts.includes(rawContrast as (typeof validContrasts)[number])
    ? (rawContrast as 'high' | 'medium' | 'low')
    : 'medium';
  if (!validContrasts.includes(rawContrast as (typeof validContrasts)[number])) {
    correctionsApplied.push(`Coerced contrastLevel "${rawContrast}" to "medium".`);
  }

  // Cap AI confidence realistically at 0.90 because ambient white balance introduces uncertainty
  const rawConf = typeof d.confidence === 'number' ? d.confidence : 0.65;
  const confidence = Number(Math.max(0.35, Math.min(0.9, rawConf)).toFixed(2));
  if (rawConf > 0.9) {
    correctionsApplied.push('Capped undertone confidence at 0.90 to reflect lighting uncertainty.');
  }

  const recommendedColors = Array.isArray(d.recommendedColors)
    ? d.recommendedColors.map((x) => String(x).trim()).filter(Boolean).slice(0, 10)
    : [];
  const avoidColors = Array.isArray(d.avoidColors)
    ? d.avoidColors.map((x) => String(x).trim()).filter(Boolean).slice(0, 6)
    : [];
  const uncertaintyReasons = Array.isArray(d.uncertaintyReasons)
    ? d.uncertaintyReasons.map((x) => String(x).trim()).filter(Boolean).slice(0, 5)
    : [];

  return {
    valid: true,
    validationStatus: correctionsApplied.length > 0 ? 'corrected' : 'accepted',
    correctionsApplied,
    errors: [],
    data: {
      undertone: rawTone as 'warm' | 'cool' | 'neutral',
      contrastLevel,
      confidence,
      recommendedColors,
      avoidColors,
      notes: typeof d.notes === 'string' ? d.notes.trim().slice(0, 380) : '',
      uncertaintyReasons,
    },
  };
}
