export type GarmentStatus = 'available' | 'in_wash' | 'in_cleaning' | 'archived';

export type FormalityLevel = 'Casual' | 'Smart Casual' | 'Business' | 'Formal' | 'Athletic';

export type FabricWeight = 'light' | 'medium' | 'heavy' | 'unknown';

export type SeasonTag = 'Spring' | 'Summer' | 'Autumn' | 'Winter' | 'All-Season';

export type GarmentCategory =
  | 'Shirts'
  | 'T-shirts'
  | 'Trousers'
  | 'Jeans'
  | 'Dresses'
  | 'Jackets'
  | 'Hoodies'
  | 'Sweaters'
  | 'Shoes'
  | 'Accessories'
  | 'Other';

export type PatternType =
  | 'Solid'
  | 'Striped'
  | 'Checked / Plaid'
  | 'Floral'
  | 'Graphic / Print'
  | 'Textured / Knit'
  | 'Polka Dot'
  | 'Colorblock'
  | 'Unknown';

export type OccasionType =
  | 'Casual Hangout'
  | 'Office Day'
  | 'Job Interview'
  | 'Formal Wedding'
  | 'Business Meeting'
  | 'University'
  | 'Gym'
  | 'Party'
  | 'Travel'
  | 'Date'
  | 'Religious or Cultural Event'
  | 'Custom Occasion';

export type MoodType =
  | 'Confident & Bold'
  | 'Relaxed'
  | 'Low-Energy'
  | 'Creative'
  | 'Professional'
  | 'Energetic'
  | 'Minimal'
  | 'Custom';

export type UndertoneType = 'warm' | 'cool' | 'neutral' | 'unset';
export type ContrastLevel = 'high' | 'medium' | 'low' | 'unset';

export type ValidationStatus = 'accepted' | 'corrected' | 'rejected' | 'fallback';
export type SegmentationStatus = 'success' | 'low_contrast_warning' | 'failed';
export type SegmentationProvider = 'opencv_hybrid' | 'rembg' | 'canvas_lab_edge' | 'none';
export type ColorPredictionMethod = 'custom_ml' | 'canvas_deterministic_fallback' | 'user_manual';

export interface CropBoxNormalized {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface OpenCvImageProcessResult {
  source_type: string;
  orientation: {
    format: string;
    original_width: number;
    original_height: number;
    exif_orientation: number;
    orientation_corrected: boolean;
    mime_type: string;
    oriented_width: number;
    oriented_height: number;
  };
  manual_crop_applied: boolean;
  manual_crop_box_px: CropBoxNormalized | null;
  image_quality: {
    width: number;
    height: number;
    mean_luminance: number;
    luminance_std: number;
    sharpness_laplacian: number;
    edge_contrast: number;
    clipped_white_ratio: number;
    clipped_black_ratio: number;
    border_clutter_mad: number;
    quality_score: number;
    quality_ok: boolean;
    warnings: string[];
  };
  segmentation: {
    status: 'success' | 'low_confidence' | 'failed';
    method: string;
    confidence: number;
    foreground_ratio: number;
    border_bleed_risk: number;
    fg_bg_contrast_lab: number;
    manual_crop_recommended: boolean;
    multiple_objects_detected: boolean;
    warnings: string[];
  };
  geometry: {
    contour_count: number;
    bounding_box_processed: CropBoxNormalized;
    bounding_box_original: CropBoxNormalized;
    garment_dimensions_px: { width: number; height: number };
    area_px: number;
    perimeter_px: number;
    aspect_ratio: number;
    solidity: number;
    extent: number;
    compactness: number;
    symmetry_score: number;
    pattern_statistics: {
      edge_density: number;
      horizontal_edge_share: number;
      texture_energy_laplacian: number;
      luminance_std: number;
    };
  };
  color_regions: {
    dominant_hex: string;
    secondary_hexes: string[];
    color_regions: Array<{
      hex: string;
      proportion: number;
      percentage: number;
      delta_e_to_primary?: number;
    }>;
    is_multicolor_region: boolean;
  };
  garment_crop_data_url: string;
  garment_cutout_png_data_url: string;
  latency_ms: number;
}

export interface ExpressionPredictionResult {
  detected_expression: string | null;
  suggested_mood: string | null;
  class_probabilities: Record<string, number>;
  confidence: number;
  face_detected: boolean;
  num_faces: number;
  face_box: CropBoxNormalized | null;
  face_detection_quality: 'good' | 'fair' | 'ambiguous_multiple' | 'no_face';
  image_quality_status: string;
  warnings: string[];
  uncertain: boolean;
  model_version: string;
  model_family: string;
  method: string;
  disclaimer: string;
  latency_ms: number;
}

export interface SecondaryColorDetail {
  name: string;
  bestfitName?: string;
  hex: string;
  detectedHex?: string;
  percentage: number;
}

export interface CustomMlColorPrediction {
  primaryColor: {
    name: string;
    bestfitName: string;
    hex: string;
    detectedHex?: string;
    confidence: number;
  };
  secondaryColors: SecondaryColorDetail[];
  classProbabilities: Record<string, number>;
  model: string;
  modelFamily: string;
  method: 'custom_ml' | 'canvas_deterministic_fallback';
  uncertain: boolean;
  reviewReason: string | null;
  segmentationQuality?: {
    ok: boolean;
    bgMethod: string;
    fgRatio: number;
    borderBleedRisk: number;
    warnings: string[];
  };
  latencyMs?: number;
}

export const GARMENT_CATEGORIES: GarmentCategory[] = [
  'Shirts',
  'T-shirts',
  'Trousers',
  'Jeans',
  'Dresses',
  'Jackets',
  'Hoodies',
  'Sweaters',
  'Shoes',
  'Accessories',
  'Other',
];

export const GARMENT_PATTERNS: PatternType[] = [
  'Solid',
  'Striped',
  'Checked / Plaid',
  'Floral',
  'Graphic / Print',
  'Textured / Knit',
  'Polka Dot',
  'Colorblock',
  'Unknown',
];

export const FORMALITY_LEVELS: FormalityLevel[] = [
  'Casual',
  'Smart Casual',
  'Business',
  'Formal',
  'Athletic',
];

export const SEASONS: SeasonTag[] = ['Spring', 'Summer', 'Autumn', 'Winter', 'All-Season'];

export const OCCASIONS: OccasionType[] = [
  'Casual Hangout',
  'Office Day',
  'Job Interview',
  'Formal Wedding',
  'Business Meeting',
  'University',
  'Gym',
  'Party',
  'Travel',
  'Date',
  'Religious or Cultural Event',
  'Custom Occasion',
];

export const MOODS: MoodType[] = [
  'Confident & Bold',
  'Relaxed',
  'Low-Energy',
  'Creative',
  'Professional',
  'Energetic',
  'Minimal',
  'Custom',
];

export const NON_WASHABLE_CATEGORIES = new Set<string>(['Shoes', 'Accessories']);

export function isNonWashableGarment(category: string, washAfterWears?: number): boolean {
  if (typeof washAfterWears === 'number' && washAfterWears <= 0) return true;
  return NON_WASHABLE_CATEGORIES.has(category);
}

export const DEFAULT_WASH_RULES: Record<string, number> = {
  Shirts: 1,
  'T-shirts': 1,
  Trousers: 2,
  Jeans: 4,
  Dresses: 1,
  Jackets: 6,
  Hoodies: 3,
  Sweaters: 3,
  Shoes: 0,
  Accessories: 0,
  Other: 2,
};

export function resolveCategoryWashThreshold(
  category: string,
  userRules?: Record<string, number>
): number {
  const defaultVal = DEFAULT_WASH_RULES[category] ?? 1;
  const userVal = userRules?.[category];
  if (typeof userVal !== 'number') return defaultVal;
  // Treat legacy seeded defaults (Shoes=20, Accessories=15) on non-washable categories as 0 (not washable)
  if (
    NON_WASHABLE_CATEGORIES.has(category) &&
    ((category === 'Shoes' && userVal === 20) || (category === 'Accessories' && userVal === 15))
  ) {
    return 0;
  }
  return userVal;
}

export interface UserProfile {
  uid: string;
  email: string;
  displayName: string;
  photoUrl?: string;
  preferredLocation?: string;
  genderNeutralMode: boolean;
  preferredTopSize?: string;
  preferredBottomSize?: string;
  preferredShoeSize?: string;
  stylePreferences: string[];
  preferredColors: string[];
  undertone: UndertoneType;
  contrastLevel: ContrastLevel;
  undertoneConfidence: number;
  undertoneOverridden: boolean;
  recommendedColorFamilies: string[];
  washRules: Record<string, number>;
  learnedColorWeights: Record<string, number>;
  learnedFormalityWeights: Record<string, number>;
  learnedCategoryWeights?: Record<string, number>;
  preferenceUpdatedAtMs?: number;
  createdAt?: unknown;
  updatedAt?: unknown;
}

export interface Garment {
  id: string;
  userId: string;
  name: string;
  category: GarmentCategory | string;
  subcategory: string;
  primaryColor: string;
  primaryColorHex: string;
  secondaryColors: string[];
  pattern: string;
  fabricType: string;
  fabricWeight: FabricWeight;
  formality: FormalityLevel;
  seasons: string[];
  description: string;
  aiConfidence: number;
  aiSource: string;
  status: GarmentStatus;
  wearCount: number;
  wearsSinceWash: number;
  washAfterWears: number;
  lastWornAt?: string;
  donationFlag: boolean;
  imageRef: string;
  colorModelVersion?: string;
  colorMethod?: ColorPredictionMethod;
  colorConfidence?: number;
  colorUserCorrected?: boolean;
  colorPredictedAt?: string;
  secondaryColorDetails?: SecondaryColorDetail[];
  classProbabilities?: Record<string, number>;
  colorReviewRequired?: boolean;
  createdAt?: unknown;
  updatedAt?: unknown;
}

export interface ColorCorrectionRecord {
  id: string;
  userId: string;
  garmentId: string;
  predictedColor: string;
  predictedHex: string;
  correctedColor: string;
  correctedHex: string;
  modelVersion: string;
  confidence: number;
  consentForTraining: boolean;
  imageDataUrl?: string;
  createdAt?: unknown;
}

export interface GarmentImageDoc {
  userId: string;
  garmentId: string;
  originalDataUrl: string;
  processedDataUrl: string;
  bgRemovalApplied: boolean;
  createdAt?: unknown;
  updatedAt?: unknown;
}

export interface StatusHistoryRecord {
  id: string;
  userId: string;
  garmentId: string;
  garmentName: string;
  fromStatus: GarmentStatus;
  toStatus: GarmentStatus;
  note: string;
  batchId: string;
  createdAt?: unknown;
}

export interface LaundryBatchRecord {
  id: string;
  userId: string;
  action: 'mark_washed' | 'move_to_wash' | 'move_to_cleaning' | 'return_available';
  garmentIds: string[];
  itemCount: number;
  note: string;
  createdAt?: unknown;
}

export interface OutfitItemSnapshot {
  garmentId: string;
  role: 'top' | 'bottom' | 'outerwear' | 'shoes' | 'dress' | 'accessory';
  name: string;
  category: string;
  primaryColor: string;
  primaryColorHex: string;
  formality: FormalityLevel;
  imageRef: string;
}

export interface OutfitScoreBreakdown {
  occasionFormality: number; // 0-30
  colorHarmony: number; // 0-25
  weatherSuitability: number; // 0-20
  personalizationAndMood: number; // 0-15
  preferenceHistory: number; // 0-10
}

export interface Outfit {
  id: string;
  userId: string;
  title: string;
  occasion: string;
  dressCode: string;
  mood: string;
  garmentIds: string[];
  itemsSnapshot: OutfitItemSnapshot[];
  score: number;
  scoreBreakdown: OutfitScoreBreakdown;
  colorHarmonyType: string;
  colorHarmonyExplanation: string;
  weatherExplanation: string;
  stylingExplanation: string;
  weatherSummary: string;
  status: 'recommended' | 'selected' | 'saved' | 'rejected';
  rating: number;
  feedbackNote: string;
  wornConfirmedDates: string[];
  processedFeedbackEvents?: string[];
  createdAt?: unknown;
  updatedAt?: unknown;
}

export interface WearHistoryRecord {
  id: string;
  userId: string;
  outfitId: string;
  outfitTitle: string;
  occasion: string;
  wornDate: string; // YYYY-MM-DD
  garmentIds: string[];
  garmentNames: string[];
  createdAt?: unknown;
}

export interface MoodCheckin {
  id: string;
  userId: string;
  mood: string;
  customMood: string;
  note: string;
  source: 'manual' | 'expression_assisted';
  createdAt?: unknown;
}

export interface SkinAnalysisRecord {
  id: string;
  userId: string;
  undertone: 'warm' | 'cool' | 'neutral';
  contrastLevel: 'high' | 'medium' | 'low';
  confidence: number;
  recommendedColors: string[];
  avoidColors: string[];
  notes: string;
  overridden: boolean;
  createdAt?: unknown;
}

export interface WeatherData {
  locationName: string;
  temperatureC: number;
  feelsLikeC: number;
  humidity: number;
  rainProbability: number;
  condition: string;
  windKph: number;
  source: string;
  updatedAtIso: string;
  weatherIndependent?: boolean;
  forecast?: Array<{
    date: string;
    tempMaxC: number;
    tempMinC: number;
    condition: string;
    rainProbability: number;
  }>;
}

export interface AttributeConfidenceMap {
  category: number;
  primaryColor: number;
  pattern: number;
  fabricType: number;
  fabricWeight: number;
  formality: number;
  seasons: number;
}

export interface GarmentVisualObservations {
  silhouette: string;
  visibleDetails: string[];
  colorConfidenceNote: string;
}

export interface GarmentInferredProperties {
  formalityReasoning: string;
  seasonReasoning: string;
  fabricAssumed: boolean;
}

export interface AnalyzedGarmentAttributes {
  name: string;
  category: GarmentCategory;
  subcategory: string;
  primaryColor: string;
  primaryColorHex: string;
  secondaryColors: string[];
  pattern: string;
  fabricType: string;
  fabricWeight: FabricWeight;
  formality: FormalityLevel;
  seasons: SeasonTag[];
  description: string;
  confidence: number;
  attributeConfidence?: AttributeConfidenceMap;
  visualObservations?: GarmentVisualObservations;
  inferredProperties?: GarmentInferredProperties;
  validationStatus?: ValidationStatus;
  correctionsApplied?: string[];
  source: string;
  washAfterWears: number;
  colorModelVersion?: string;
  colorMethod?: ColorPredictionMethod;
  colorConfidence?: number;
  colorPredictedAt?: string;
  colorReviewRequired?: boolean;
  colorReviewReason?: string | null;
  secondaryColorDetails?: SecondaryColorDetail[];
  classProbabilities?: Record<string, number>;
  predictedCanonicalColor?: string;
}

export interface ImageQualityReport {
  width: number;
  height: number;
  meanLuminance: number;
  luminanceStdDev: number;
  edgeContrast: number;
  clippedWhiteRatio: number;
  clippedBlackRatio: number;
  qualityOk: boolean;
  warnings: string[];
}

export interface ColorClusterResult {
  name: string;
  hex: string;
  proportion: number; // 0..1
  deltaE00: number;
}

export interface SkinLightingReport {
  skinPixelRatio: number;
  meanLuminance: number;
  colorCastMagnitude: number;
  itaAngleDeg: number;
  lightingOk: boolean;
  uncertaintyReasons: string[];
}

export interface PredictionDiagnosticRecord {
  id: string;
  task:
    | 'garment_classification'
    | 'garment_segmentation'
    | 'expression_classification'
    | 'skin_analysis'
    | 'outfit_explanation'
    | 'outfit_scoring';
  model: string;
  promptVersion: string;
  timestamp: string;
  durationMs: number;
  validationStatus: ValidationStatus;
  fallbackUsed: boolean;
  confidence: number;
  failureReason?: string;
  correctionsApplied?: string[];
  summaryResult: string;
}
