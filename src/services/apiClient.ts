import { recordPredictionDiagnostic } from '../lib/diagnostics';
import { validateGarmentPrediction, validateSkinPrediction } from '../lib/predictionValidator';
import { auth } from '../lib/firebase';
import { validateModelOutfitSelection } from '../lib/modelOutfitRecommendations';
import type {
  ModelOutfitRequest,
  ModelOutfitSelection,
} from '../lib/modelOutfitRecommendations';
import {
  AnalyzedGarmentAttributes,
  CropBoxNormalized,
  CustomMlColorPrediction,
  DEFAULT_WASH_RULES,
  ExpressionPredictionResult,
  OpenCvImageProcessResult,
  SkinLightingReport,
  WeatherData,
} from '../types/bestfit';

interface DiagnosticEnvelope {
  model?: string;
  promptVersion?: string;
  colorModel?: string;
  colorMethod?: string;
  durationMs?: number;
  validationStatus?: 'accepted' | 'corrected' | 'rejected' | 'fallback';
  correctionsApplied?: string[];
  confidence?: number;
  fallbackUsed?: boolean;
  failureReason?: string;
}

async function authenticatedApiHeaders(includeJson = true): Promise<HeadersInit> {
  const token = await auth.currentUser?.getIdToken();
  return {
    ...(includeJson ? { 'Content-Type': 'application/json' } : {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };
}

export interface ColorModelStatusResponse {
  online: boolean;
  modelLoaded: boolean;
  artifactPresent: boolean;
  modelVersion: string | null;
  modelFamily: string | null;
  numFeatures: number;
  classes: string[];
  testMetrics: {
    accuracy?: number;
    top2_accuracy?: number;
    macro_f1?: number;
    weighted_f1?: number;
    balanced_accuracy?: number;
    log_loss?: number;
    inference_ms_per_sample?: number;
  };
  method: 'custom_ml' | 'canvas_deterministic_fallback';
  zeroLlmPolicy: boolean;
}

export async function fetchColorModelStatusApi(): Promise<ColorModelStatusResponse | null> {
  try {
    const res = await fetch('/api/wardrobe/color-model-status');
    if (!res.ok) return null;
    return (await res.json()) as ColorModelStatusResponse;
  } catch {
    return null;
  }
}

export async function predictGarmentColorApi(params: {
  imageDataUrl: string;
  cropBox?: CropBoxNormalized;
  detectedColorName?: string;
  detectedColorHex?: string;
  secondaryColorNames?: string[];
}): Promise<CustomMlColorPrediction | null> {
  const startedAt = Date.now();
  try {
    const res = await fetch('/api/ml/color/predict', {
      method: 'POST',
      headers: await authenticatedApiHeaders(),
      body: JSON.stringify(params),
    });
    if (!res.ok) return null;
    const pred = (await res.json()) as CustomMlColorPrediction;
    recordPredictionDiagnostic({
      task: 'garment_classification',
      model: pred.model || 'bestfit-color-classifier-v1',
      promptVersion: 'ml-color-v1',
      durationMs: pred.latencyMs ?? Date.now() - startedAt,
      validationStatus: pred.method === 'custom_ml' ? 'accepted' : 'fallback',
      fallbackUsed: pred.method !== 'custom_ml',
      confidence: pred.primaryColor?.confidence ?? 0.5,
      summaryResult: `Predicted color ${pred.primaryColor?.bestfitName || pred.primaryColor?.name} (${Math.round((pred.primaryColor?.confidence ?? 0) * 100)}%)${pred.reviewReason ? ` · ${pred.reviewReason}` : ''}`,
    });
    return pred;
  } catch {
    return null;
  }
}

export async function processGarmentWithOpenCvApi(params: {
  imageDataUrl: string;
  cropBox?: CropBoxNormalized;
  sourceType?: 'camera' | 'upload' | 'reprocess';
}): Promise<OpenCvImageProcessResult | null> {
  const startedAt = Date.now();
  try {
    const res = await fetch('/api/ml/image/process', {
      method: 'POST',
      headers: await authenticatedApiHeaders(),
      body: JSON.stringify({
        imageDataUrl: params.imageDataUrl,
        ...(params.cropBox ? { cropBox: params.cropBox } : {}),
        sourceType: params.sourceType || 'upload',
      }),
    });
    if (!res.ok) return null;
    const ocv = (await res.json()) as OpenCvImageProcessResult;
    if (params.sourceType === 'reprocess' || Boolean(params.cropBox)) {
      recordPredictionDiagnostic({
        task: 'garment_segmentation',
        model: ocv.segmentation.method || 'opencv-hybrid-v1',
        promptVersion: 'opencv-hybrid-v1',
        durationMs: ocv.latency_ms ?? Date.now() - startedAt,
        validationStatus: ocv.segmentation.status === 'success' ? 'accepted' : 'fallback',
        fallbackUsed: ocv.segmentation.status === 'failed',
        confidence: ocv.segmentation.confidence,
        summaryResult: `OpenCV ${params.sourceType || 'crop'} (${ocv.geometry.bounding_box_original.width}x${ocv.geometry.bounding_box_original.height}px, FG ${Math.round(ocv.segmentation.foreground_ratio * 100)}%, dominant ${ocv.color_regions.dominant_hex})`,
      });
    }
    return ocv;
  } catch {
    return null;
  }
}

export async function predictFacialExpressionApi(
  imageDataUrl: string
): Promise<ExpressionPredictionResult | null> {
  const startedAt = Date.now();
  try {
    const res = await fetch('/api/ml/expression/predict', {
      method: 'POST',
      headers: await authenticatedApiHeaders(),
      body: JSON.stringify({ imageDataUrl }),
    });
    if (!res.ok) {
      recordPredictionDiagnostic({
        task: 'expression_classification',
        model: 'bestfit-expression-classifier-v1',
        promptVersion: 'expression-v1',
        durationMs: Date.now() - startedAt,
        validationStatus: 'rejected',
        fallbackUsed: true,
        confidence: 0,
        failureReason: `HTTP ${res.status}`,
        summaryResult: 'Expression ML service unavailable; manual mood selection active.',
      });
      return null;
    }
    const expr = (await res.json()) as ExpressionPredictionResult;
    recordPredictionDiagnostic({
      task: 'expression_classification',
      model: expr.model_version || 'bestfit-expression-classifier-v1',
      promptVersion: 'expression-v1',
      durationMs: expr.latency_ms ?? Date.now() - startedAt,
      validationStatus: expr.face_detected ? 'accepted' : 'fallback',
      fallbackUsed: !expr.face_detected,
      confidence: expr.face_detected ? expr.confidence : 0,
      summaryResult: expr.face_detected
        ? `Expression=${expr.detected_expression} (${Math.round(expr.confidence * 100)}%), face=${expr.face_detection_quality}, lighting=${expr.image_quality_status}`
        : `No clear face detected (${expr.warnings[0] || expr.image_quality_status})`,
    });
    return expr;
  } catch {
    return null;
  }
}

export interface ThreeSystemModelsStatus {
  color_model?: {
    loaded?: boolean;
    artifactPresent?: boolean;
    metadata?: Record<string, unknown>;
  };
  category_fallback_model?: {
    loaded?: boolean;
    artifact?: string;
    classes?: string[];
  };
  expression_model?: {
    loaded?: boolean;
    artifactPresent?: boolean;
    metadata?: Record<string, unknown>;
  };
  opencv_engine?: {
    ready?: boolean;
    capabilities?: string[];
  };
}

export async function fetchThreeSystemStatusApi(): Promise<ThreeSystemModelsStatus | null> {
  try {
    const res = await fetch('/api/ml/models/status');
    if (!res.ok) return null;
    return (await res.json()) as ThreeSystemModelsStatus;
  } catch {
    return null;
  }
}

function buildFallbackAttributesWithColor(params: {
  detectedColorName: string;
  detectedColorHex: string;
  secondaryColorNames?: string[];
  colorPrediction?: CustomMlColorPrediction | null;
  validationStatus: 'fallback' | 'rejected';
  correctionsApplied?: string[];
  source: string;
  silhouetteNote: string;
}): AnalyzedGarmentAttributes {
  const cp = params.colorPrediction;
  const primaryName = cp?.primaryColor?.bestfitName || cp?.primaryColor?.name || params.detectedColorName;
  const primaryHex = cp?.primaryColor?.hex || params.detectedColorHex;
  const secondaryColors = cp?.secondaryColors
    ? cp.secondaryColors.map((s) => s.bestfitName || s.name)
    : params.secondaryColorNames ?? [];
  const colorConf = cp?.primaryColor?.confidence ?? 0.65;

  return {
    name: `${primaryName} Garment`,
    category: 'Other',
    subcategory: '',
    primaryColor: primaryName,
    primaryColorHex: primaryHex,
    secondaryColors,
    pattern: 'Unknown',
    fabricType: 'Unknown',
    fabricWeight: 'unknown',
    formality: 'Smart Casual',
    seasons: ['All-Season'],
    description: '',
    confidence: cp?.method === 'custom_ml' ? Math.max(0.45, Number((colorConf * 0.6).toFixed(2))) : 0.35,
    attributeConfidence: {
      category: 0.1,
      primaryColor: colorConf,
      pattern: 0.1,
      fabricType: 0.0,
      fabricWeight: 0.0,
      formality: 0.2,
      seasons: 0.2,
    },
    visualObservations: {
      silhouette: params.silhouetteNote,
      visibleDetails: [],
      colorConfidenceNote:
        cp?.method === 'custom_ml'
          ? `Custom ML (${cp.modelFamily}, ${cp.model}) predicted ${cp.primaryColor.name} (${Math.round(colorConf * 100)}%).`
          : `CIELAB pixel clustering detected ${primaryName}.`,
    },
    inferredProperties: {
      formalityReasoning: 'Default placeholder pending user selection.',
      seasonReasoning: 'Default placeholder pending user selection.',
      fabricAssumed: false,
    },
    validationStatus: params.validationStatus,
    correctionsApplied: params.correctionsApplied,
    source: cp?.method === 'custom_ml' ? `Custom ML Color (${cp.model}) + Manual Attributes` : params.source,
    washAfterWears: DEFAULT_WASH_RULES.Other,
    colorModelVersion: cp?.model ?? 'canvas-cielab-deterministic-fallback',
    colorMethod: cp?.method ?? 'canvas_deterministic_fallback',
    colorConfidence: colorConf,
    colorPredictedAt: new Date().toISOString(),
    colorReviewRequired: cp?.uncertain ?? true,
    colorReviewReason: cp?.reviewReason ?? null,
    secondaryColorDetails: cp?.secondaryColors,
    classProbabilities: cp?.classProbabilities,
    predictedCanonicalColor: cp?.primaryColor?.name,
  };
}

export async function analyzeGarmentImageApi(params: {
  imageDataUrl: string;
  cropBox?: CropBoxNormalized;
  detectedColorName: string;
  detectedColorHex: string;
  secondaryColorNames?: string[];
}): Promise<{ attributes: AnalyzedGarmentAttributes; fallbackUsed: boolean; notice?: string }> {
  const startedAt = Date.now();
  try {
    const res = await fetch('/api/wardrobe/analyze-image', {
      method: 'POST',
      headers: await authenticatedApiHeaders(),
      body: JSON.stringify(params),
    });

    const body = (await res.json().catch(() => ({}))) as Record<string, unknown> & {
      error?: string;
      notice?: string;
      colorPrediction?: CustomMlColorPrediction;
      _diagnostics?: DiagnosticEnvelope;
    };

    if (!res.ok) {
      const failureReason = body.error || `HTTP ${res.status} from garment classifier`;
      const cp = body.colorPrediction ?? (await predictGarmentColorApi(params));
      const resolvedColor = cp?.primaryColor?.bestfitName || params.detectedColorName;

      recordPredictionDiagnostic({
        task: 'garment_classification',
        model: body._diagnostics?.model || 'gemini-unavailable',
        promptVersion: body._diagnostics?.promptVersion || 'garment-v3.0-ml-color',
        durationMs: Date.now() - startedAt,
        validationStatus: 'fallback',
        fallbackUsed: true,
        confidence: cp?.primaryColor?.confidence ?? 0.35,
        failureReason,
        summaryResult:
          cp?.method === 'custom_ml'
            ? `AI attributes unavailable; Custom ML predicted color ${resolvedColor} (${Math.round((cp.primaryColor.confidence || 0) * 100)}%).`
            : `AI unavailable; used local CIELAB color (${resolvedColor}) + manual review required.`,
      });

      return {
        fallbackUsed: true,
        notice:
          cp?.method === 'custom_ml'
            ? `Custom ML predicted shirt color (${resolvedColor}). Category AI unavailable (${failureReason}) — please confirm garment category.`
            : `${failureReason} — please select category & details manually before saving.`,
        attributes: buildFallbackAttributesWithColor({
          detectedColorName: params.detectedColorName,
          detectedColorHex: params.detectedColorHex,
          secondaryColorNames: params.secondaryColorNames,
          colorPrediction: cp,
          validationStatus: 'fallback',
          correctionsApplied: ['AI attribute classifier unavailable; kept unknown fabric/pattern instead of guessing.'],
          source: 'Offline Color Extraction (AI Unavailable)',
          silhouetteNote: 'Not classified by AI (offline fallback active).',
        }),
      };
    }

    const validated = validateGarmentPrediction(body, {
      detectedColorName: params.detectedColorName,
      detectedColorHex: params.detectedColorHex,
      source: String(body.source || 'Cloudflare Workers AI + Custom ML Color'),
    });

    if (!validated.valid || !validated.attributes) {
      const errMsg = validated.errors.join('; ') || 'Invalid garment prediction schema.';
      const cp = body.colorPrediction ?? null;
      recordPredictionDiagnostic({
        task: 'garment_classification',
        model: body._diagnostics?.model || 'gemini',
        promptVersion: body._diagnostics?.promptVersion || 'garment-v3.0-ml-color',
        durationMs: Date.now() - startedAt,
        validationStatus: 'rejected',
        fallbackUsed: true,
        confidence: cp?.primaryColor?.confidence ?? 0.3,
        failureReason: errMsg,
        summaryResult: 'Rejected malformed AI payload on client validation.',
      });

      return {
        fallbackUsed: true,
        notice: `AI response rejected (${errMsg}) — review attributes manually.`,
        attributes: buildFallbackAttributesWithColor({
          detectedColorName: params.detectedColorName,
          detectedColorHex: params.detectedColorHex,
          secondaryColorNames: params.secondaryColorNames,
          colorPrediction: cp,
          validationStatus: 'rejected',
          correctionsApplied: validated.errors,
          source: 'Validation Rejected (Manual Entry Required)',
          silhouetteNote: 'AI attribute validation failed.',
        }),
      };
    }

    recordPredictionDiagnostic({
      task: 'garment_classification',
      model: body._diagnostics?.colorModel
        ? `${body._diagnostics?.model || 'gemini'} + ${body._diagnostics.colorModel}`
        : body._diagnostics?.model || '@cf/meta/llama-4-scout-17b-16e-instruct',
      promptVersion: body._diagnostics?.promptVersion || 'garment-v3.0-ml-color',
      durationMs: body._diagnostics?.durationMs ?? Date.now() - startedAt,
      validationStatus: validated.validationStatus,
      fallbackUsed: false,
      confidence: validated.attributes.confidence,
      correctionsApplied: validated.correctionsApplied,
      summaryResult: `${validated.attributes.name} [${validated.attributes.category}, ${validated.attributes.primaryColor} (${validated.attributes.colorMethod || 'custom_ml'})]`,
    });

    return {
      fallbackUsed: Boolean(body._diagnostics?.fallbackUsed),
      attributes: validated.attributes,
      notice: body.notice || (validated.attributes.colorReviewRequired
        ? validated.attributes.colorReviewReason || 'Low color confidence — please verify garment color.'
        : validated.correctionsApplied.length > 0
        ? `Normalized ${validated.correctionsApplied.length} field(s) to BestFit taxonomy.`
        : undefined),
    };
  } catch {
    const cp = await predictGarmentColorApi(params);
    recordPredictionDiagnostic({
      task: 'garment_classification',
      model: cp?.model || 'offline',
      promptVersion: 'garment-v3.0-ml-color',
      durationMs: Date.now() - startedAt,
      validationStatus: 'fallback',
      fallbackUsed: true,
      confidence: cp?.primaryColor?.confidence ?? 0.35,
      failureReason: 'Network error reaching /api/wardrobe/analyze-image',
      summaryResult: `Used fallback color (${cp?.primaryColor?.bestfitName || params.detectedColorName})`,
    });

    return {
      fallbackUsed: true,
      notice: 'Network error reaching AI classifier — enter garment category and details manually.',
      attributes: buildFallbackAttributesWithColor({
        detectedColorName: params.detectedColorName,
        detectedColorHex: params.detectedColorHex,
        secondaryColorNames: params.secondaryColorNames,
        colorPrediction: cp,
        validationStatus: 'fallback',
        source: 'Offline Color Extraction (Network Error)',
        silhouetteNote: 'Network error reaching attribute classifier.',
      }),
    };
  }
}

export async function analyzeSkinUndertoneApi(
  imageDataUrl: string,
  lightingContext?: SkinLightingReport
): Promise<{
  undertone: 'warm' | 'cool' | 'neutral';
  contrastLevel: 'high' | 'medium' | 'low';
  confidence: number;
  recommendedColors: string[];
  avoidColors: string[];
  notes: string;
  uncertaintyReasons: string[];
  faceDetected?: boolean;
  skinMetrics?: {
    skinPixelRatio?: number;
    itaAngleDeg?: number;
    colorCastMagnitude?: number;
    contrastDeltaL?: number;
    meanLab?: number[];
    faceDetectionQuality?: string;
  };
} | null> {
  const startedAt = Date.now();
  try {
    const res = await fetch('/api/personalization/skin-analysis', {
      method: 'POST',
      headers: await authenticatedApiHeaders(),
      body: JSON.stringify({ imageDataUrl, lightingContext }),
    });
    const body = (await res.json().catch(() => ({}))) as Record<string, unknown> & {
      error?: string;
      _diagnostics?: DiagnosticEnvelope;
    };

    if (!res.ok) {
      recordPredictionDiagnostic({
        task: 'skin_analysis',
        model: body._diagnostics?.model || 'gemini-unavailable',
        promptVersion: body._diagnostics?.promptVersion || 'skin-v2.1',
        durationMs: Date.now() - startedAt,
        validationStatus: 'fallback',
        fallbackUsed: true,
        confidence: 0.45,
        failureReason: body.error || `HTTP ${res.status}`,
        summaryResult: 'Fell back to local YCbCr/CIELAB skin-region estimation.',
      });
      return null;
    }

    const validated = validateSkinPrediction(body);
    if (!validated.valid || !validated.data) {
      recordPredictionDiagnostic({
        task: 'skin_analysis',
        model: body._diagnostics?.model || 'gemini',
        promptVersion: body._diagnostics?.promptVersion || 'skin-v2.1',
        durationMs: Date.now() - startedAt,
        validationStatus: 'rejected',
        fallbackUsed: true,
        confidence: 0.4,
        failureReason: validated.errors.join('; '),
        summaryResult: 'Rejected invalid skin undertone response.',
      });
      return null;
    }

    recordPredictionDiagnostic({
      task: 'skin_analysis',
      model: body._diagnostics?.model || '@cf/meta/llama-4-scout-17b-16e-instruct',
      promptVersion: body._diagnostics?.promptVersion || 'skin-v2.1',
      durationMs: body._diagnostics?.durationMs ?? Date.now() - startedAt,
      validationStatus: validated.validationStatus,
      fallbackUsed: false,
      confidence: validated.data.confidence,
      correctionsApplied: validated.correctionsApplied,
      summaryResult: `Undertone=${validated.data.undertone}, Contrast=${validated.data.contrastLevel}`,
    });

    return {
      ...validated.data,
      faceDetected: typeof body.faceDetected === 'boolean' ? body.faceDetected : undefined,
      skinMetrics:
        body.skinMetrics && typeof body.skinMetrics === 'object'
          ? (body.skinMetrics as {
              skinPixelRatio?: number;
              itaAngleDeg?: number;
              colorCastMagnitude?: number;
              contrastDeltaL?: number;
              meanLab?: number[];
              faceDetectionQuality?: string;
            })
          : undefined,
    };
  } catch {
    recordPredictionDiagnostic({
      task: 'skin_analysis',
      model: 'offline',
      promptVersion: 'skin-v2.1',
      durationMs: Date.now() - startedAt,
      validationStatus: 'fallback',
      fallbackUsed: true,
      confidence: 0.4,
      failureReason: 'Network error reaching skin analysis API',
      summaryResult: 'Fell back to local YCbCr/CIELAB skin-region estimation.',
    });
    return null;
  }
}

export async function fetchWeatherApi(params: {
  city?: string;
  lat?: number;
  lon?: number;
}): Promise<WeatherData> {
  const qs = new URLSearchParams();
  if (params.city) qs.set('city', params.city);
  if (typeof params.lat === 'number' && typeof params.lon === 'number') {
    qs.set('lat', String(params.lat));
    qs.set('lon', String(params.lon));
  }
  const res = await fetch(`/api/weather/current?${qs.toString()}`);
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    throw new Error(body.error || 'Weather lookup failed.');
  }
  return res.json();
}

export async function enhanceOutfitExplanationsApi(params: {
  occasion: string;
  mood: string;
  weatherSummary: string;
  outfits: Array<{ title: string; items: string[]; colorHarmonyType: string }>;
}): Promise<string[]> {
  const startedAt = Date.now();
  try {
    const res = await fetch('/api/outfits/explain', {
      method: 'POST',
      headers: await authenticatedApiHeaders(),
      body: JSON.stringify(params),
    });
    if (!res.ok) return [];
    const data = (await res.json()) as {
      explanations?: string[];
      _diagnostics?: DiagnosticEnvelope;
    };
    recordPredictionDiagnostic({
      task: 'outfit_explanation',
      model: data._diagnostics?.model || '@cf/meta/llama-4-scout-17b-16e-instruct',
      promptVersion: data._diagnostics?.promptVersion || 'stylist-v2.0',
      durationMs: data._diagnostics?.durationMs ?? Date.now() - startedAt,
      validationStatus: data._diagnostics?.validationStatus || 'accepted',
      fallbackUsed: Boolean(data._diagnostics?.fallbackUsed),
      confidence: 0.85,
      summaryResult: `Generated ${Array.isArray(data.explanations) ? data.explanations.length : 0} styling rationales.`,
    });
    return Array.isArray(data.explanations) ? data.explanations : [];
  } catch {
    return [];
  }
}

export async function generateOutfitRecommendationsApi(
  params: ModelOutfitRequest
): Promise<ModelOutfitSelection & { model: string }> {
  const res = await fetch('/api/outfits/recommend', {
    method: 'POST',
    headers: await authenticatedApiHeaders(),
    body: JSON.stringify(params),
  });
  const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
  if (!res.ok) {
    throw new Error(
      typeof data.error === 'string' ? data.error : 'AI outfit recommendations are unavailable.'
    );
  }
  if (typeof data.model !== 'string' || !data.model.trim()) {
    throw new Error('The outfit model did not identify its recommendation model.');
  }

  const selection = validateModelOutfitSelection(
    data,
    params.garments,
    params.excludeOutfitSignatures
  );
  return { ...selection, model: data.model };
}
