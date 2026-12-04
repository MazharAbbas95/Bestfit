import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  Camera,
  Check,
  Crop,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';
import { CameraStudioModal } from '../components/CameraStudioModal';
import { ManualCropModal } from '../components/ManualCropModal';
import { useBestFit } from '../context/BestFitContext';
import { hexToLab, nearestNamedColorLab } from '../lib/colorScience';
import { recordPredictionDiagnostic } from '../lib/diagnostics';
import { FirestoreOperationError } from '../lib/firebase';
import {
  prepareGarmentImageForOpenCv,
  processGarmentImageFile,
  ProcessedGarmentImage,
} from '../lib/imageProcessing';
import {
  analyzeGarmentImageApi,
  processGarmentWithOpenCvApi,
} from '../services/apiClient';
import { createGarment, recordColorCorrection } from '../services/bestfitStore';
import {
  AnalyzedGarmentAttributes,
  CropBoxNormalized,
  FabricWeight,
  FORMALITY_LEVELS,
  FormalityLevel,
  GARMENT_CATEGORIES,
  GARMENT_PATTERNS,
  GarmentCategory,
  OpenCvImageProcessResult,
  resolveCategoryWashThreshold,
  SEASONS,
  SeasonTag,
} from '../types/bestfit';

interface QueuedGarment {
  localId: string;
  fileName: string;
  images: ProcessedGarmentImage;
  opencvResult?: OpenCvImageProcessResult | null;
  attributes: AnalyzedGarmentAttributes;
  predictedColor: string;
  predictedColorHex: string;
  consentForTraining: boolean;
  fallbackUsed: boolean;
  notice?: string;
  showOriginal: boolean;
  saved: boolean;
}

export const AddGarmentPage: React.FC = () => {
  const { user, profile, navigate, pushToast } = useBestFit();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);

  const [dragActive, setDragActive] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cropOpen, setCropOpen] = useState(false);
  const [reprocessingCrop, setReprocessingCrop] = useState(false);
  const [processingCount, setProcessingCount] = useState(0);
  const [queue, setQueue] = useState<QueuedGarment[]>([]);
  const [activeIndex, setActiveIndex] = useState(0);
  const [saving, setSaving] = useState(false);

  const activeItem = queue[activeIndex] ?? null;

  const buildClustersFromOpenCv = (opencvRes: OpenCvImageProcessResult) => {
    return opencvRes.color_regions.color_regions.map((reg) => {
      const lab = hexToLab(reg.hex);
      const r = parseInt(reg.hex.slice(1, 3), 16) || 110;
      const g = parseInt(reg.hex.slice(3, 5), 16) || 116;
      const b = parseInt(reg.hex.slice(5, 7), 16) || 133;
      const mapped = nearestNamedColorLab(r, g, b);
      void lab;
      return {
        name: mapped.name,
        hex: reg.hex,
        proportion: reg.proportion,
        deltaE00: mapped.deltaE00,
      };
    });
  };

  const processSingleFile = async (file: File, sourceType: 'camera' | 'upload'): Promise<QueuedGarment> => {
    const startedAt = Date.now();
    const prep = await prepareGarmentImageForOpenCv(file);
    const opencvRes = await processGarmentWithOpenCvApi({
      imageDataUrl: prep.originalDataUrl,
      sourceType,
    });

    let mergedImages: ProcessedGarmentImage;
    if (opencvRes) {
      const clusters = buildClustersFromOpenCv(opencvRes);
      const primaryCluster = clusters[0] || {
        name: 'Slate Grey',
        hex: opencvRes.color_regions.dominant_hex,
        proportion: 1,
        deltaE00: 0,
      };
      const effectiveProcessedUrl =
        opencvRes.segmentation.status !== 'failed'
          ? opencvRes.garment_crop_data_url
          : prep.originalDataUrl;

      recordPredictionDiagnostic({
        task: 'garment_segmentation',
        model: 'opencv-hybrid-v1',
        promptVersion: 'opencv-v1.0',
        durationMs: Math.round(opencvRes.latency_ms || Date.now() - startedAt),
        validationStatus:
          opencvRes.segmentation.status === 'success'
            ? 'accepted'
            : opencvRes.segmentation.status === 'low_confidence'
            ? 'corrected'
            : 'rejected',
        fallbackUsed: false,
        confidence: opencvRes.segmentation.confidence,
        failureReason: opencvRes.segmentation.warnings[0],
        summaryResult: `OpenCV=${opencvRes.segmentation.status} (FG ${Math.round(
          opencvRes.segmentation.foreground_ratio * 100
        )}%), dominant=${primaryCluster.name} (${opencvRes.color_regions.dominant_hex})`,
      });

      mergedImages = {
        originalDataUrl: prep.originalDataUrl,
        processedDataUrl: effectiveProcessedUrl,
        bgRemovalApplied: opencvRes.segmentation.status !== 'failed',
        segmentationProvider: 'opencv_hybrid',
        segmentationStatus:
          opencvRes.segmentation.status === 'success'
            ? 'success'
            : opencvRes.segmentation.status === 'low_confidence'
            ? 'low_contrast_warning'
            : 'failed',
        segmentationFailureReason:
          opencvRes.segmentation.status === 'failed'
            ? opencvRes.segmentation.warnings[0] ||
              'Automatic OpenCV segmentation could not separate background; use manual crop.'
            : undefined,
        qualityReport: {
          width: opencvRes.image_quality.width,
          height: opencvRes.image_quality.height,
          meanLuminance: opencvRes.image_quality.mean_luminance,
          luminanceStdDev: opencvRes.image_quality.luminance_std,
          edgeContrast: opencvRes.image_quality.edge_contrast,
          clippedWhiteRatio: opencvRes.image_quality.clipped_white_ratio,
          clippedBlackRatio: opencvRes.image_quality.clipped_black_ratio,
          qualityOk: opencvRes.image_quality.quality_ok,
          warnings: opencvRes.image_quality.warnings,
        },
        colorClusters: clusters,
        detectedPrimaryHex: opencvRes.color_regions.dominant_hex,
        detectedPrimaryName: primaryCluster.name,
        detectedColorConfidence: opencvRes.segmentation.confidence,
        detectedSecondaryHexes: opencvRes.color_regions.secondary_hexes,
        detectedSecondaryNames: clusters.slice(1).map((c) => c.name),
      };
    } else {
      mergedImages = await processGarmentImageFile(file);
    }

    const aiResult = await analyzeGarmentImageApi({
      imageDataUrl: prep.originalDataUrl,
      detectedColorName: mergedImages.detectedPrimaryName,
      detectedColorHex: mergedImages.detectedPrimaryHex,
      secondaryColorNames: mergedImages.detectedSecondaryNames,
    });

    return {
      localId: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      fileName: file.name,
      images: mergedImages,
      opencvResult: opencvRes,
      attributes: aiResult.attributes,
      predictedColor: aiResult.attributes.primaryColor,
      predictedColorHex: aiResult.attributes.primaryColorHex,
      consentForTraining: false,
      fallbackUsed: aiResult.fallbackUsed,
      notice: aiResult.notice,
      showOriginal: false,
      saved: false,
    };
  };

  const handleFiles = async (fileList: FileList | null, sourceType: 'camera' | 'upload' = 'upload') => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList).slice(0, 8);
    setProcessingCount((c) => c + files.length);

    const added: QueuedGarment[] = [];
    for (const file of files) {
      try {
        added.push(await processSingleFile(file, sourceType));
      } catch (err) {
        pushToast(
          'error',
          err instanceof Error ? err.message : `Could not process ${file.name}`
        );
      } finally {
        setProcessingCount((c) => Math.max(0, c - 1));
      }
    }

    if (added.length > 0) {
      setQueue((prev) => {
        const next = [...prev, ...added];
        if (prev.length === 0) setActiveIndex(0);
        return next;
      });
    }
  };

  const handleApplyManualCrop = async (cropBox: CropBoxNormalized) => {
    if (!activeItem) return;
    setReprocessingCrop(true);
    try {
      const opencvRes = await processGarmentWithOpenCvApi({
        imageDataUrl: activeItem.images.originalDataUrl,
        cropBox,
        sourceType: 'upload',
      });
      if (!opencvRes) {
        pushToast('error', 'OpenCV service unavailable for manual crop.');
        return;
      }

      const aiResult = await analyzeGarmentImageApi({
        imageDataUrl: activeItem.images.originalDataUrl,
        cropBox,
        detectedColorName: activeItem.attributes.primaryColor,
        detectedColorHex: opencvRes.color_regions.dominant_hex,
      });

      setQueue((prev) =>
        prev.map((q, idx) => {
          if (idx !== activeIndex) return q;
          const nextClusters = buildClustersFromOpenCv(opencvRes);
          return {
            ...q,
            opencvResult: opencvRes,
            images: {
              ...q.images,
              processedDataUrl: opencvRes.garment_crop_data_url,
              bgRemovalApplied: opencvRes.segmentation.status !== 'failed',
              segmentationProvider: 'opencv_hybrid',
              segmentationStatus:
                opencvRes.segmentation.status === 'success'
                  ? 'success'
                  : opencvRes.segmentation.status === 'low_confidence'
                  ? 'low_contrast_warning'
                  : 'failed',
              segmentationFailureReason: undefined,
              colorClusters: nextClusters,
              detectedPrimaryHex: opencvRes.color_regions.dominant_hex,
              detectedPrimaryName: nextClusters[0]?.name || aiResult.attributes.primaryColor,
            },
            attributes: aiResult.attributes,
            predictedColor: aiResult.attributes.primaryColor,
            predictedColorHex: aiResult.attributes.primaryColorHex,
            fallbackUsed: aiResult.fallbackUsed,
            notice: aiResult.notice,
            showOriginal: false,
          };
        })
      );
      pushToast('success', 'Reprocessed manually cropped garment region.');
    } finally {
      setReprocessingCrop(false);
    }
  };

  const updateActiveAttr = <K extends keyof AnalyzedGarmentAttributes>(
    key: K,
    val: AnalyzedGarmentAttributes[K]
  ) => {
    setQueue((prev) =>
      prev.map((item, idx) =>
        idx === activeIndex ? { ...item, attributes: { ...item.attributes, [key]: val } } : item
      )
    );
  };

  const toggleSeason = (s: SeasonTag) => {
    if (!activeItem) return;
    const current = activeItem.attributes.seasons;
    const next = current.includes(s) ? current.filter((x) => x !== s) : [...current, s];
    updateActiveAttr('seasons', next.length > 0 ? next : ['All-Season']);
  };

  const handleConfirmSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user || !activeItem) return;

    setSaving(true);
    try {
      const attr = activeItem.attributes;
      const defaultThreshold = resolveCategoryWashThreshold(attr.category, profile?.washRules);

      const wasColorCorrected =
        attr.primaryColor.trim().toLowerCase() !== activeItem.predictedColor.trim().toLowerCase() ||
        attr.primaryColorHex.trim().toLowerCase() !== activeItem.predictedColorHex.trim().toLowerCase();

      const garmentId = await createGarment(
        user.uid,
        {
          name: attr.name.trim() || `${attr.primaryColor} ${attr.category}`,
          category: attr.category,
          subcategory: attr.subcategory,
          primaryColor: attr.primaryColor,
          primaryColorHex: attr.primaryColorHex,
          secondaryColors: attr.secondaryColors,
          pattern: attr.pattern,
          fabricType: attr.fabricType,
          fabricWeight: attr.fabricWeight,
          formality: attr.formality,
          seasons: attr.seasons,
          description: attr.description,
          aiConfidence: attr.confidence,
          aiSource: attr.source,
          status: 'available',
          washAfterWears: typeof attr.washAfterWears === 'number' ? attr.washAfterWears : defaultThreshold,
          imageRef: '',
          colorModelVersion: attr.colorModelVersion,
          colorMethod: wasColorCorrected ? 'user_manual' : attr.colorMethod,
          colorConfidence: attr.colorConfidence ?? attr.attributeConfidence?.primaryColor,
          colorUserCorrected: wasColorCorrected,
          colorPredictedAt: attr.colorPredictedAt,
          secondaryColorDetails: attr.secondaryColorDetails,
          classProbabilities: attr.classProbabilities,
          colorReviewRequired: wasColorCorrected ? false : attr.colorReviewRequired,
        },
        {
          originalDataUrl: activeItem.images.originalDataUrl,
          processedDataUrl: activeItem.images.processedDataUrl,
          bgRemovalApplied: activeItem.images.bgRemovalApplied,
        }
      );

      if (wasColorCorrected && garmentId) {
        await recordColorCorrection(user.uid, {
          garmentId,
          predictedColor: activeItem.predictedColor,
          predictedHex: activeItem.predictedColorHex,
          correctedColor: attr.primaryColor,
          correctedHex: attr.primaryColorHex,
          modelVersion: attr.colorModelVersion || 'canvas-cielab-deterministic-fallback',
          confidence: attr.colorConfidence ?? attr.attributeConfidence?.primaryColor ?? 0.65,
          consentForTraining: activeItem.consentForTraining,
          imageDataUrl: activeItem.consentForTraining
            ? activeItem.images.processedDataUrl
            : undefined,
        }).catch(() => undefined);
      }

      pushToast('success', `Saved "${attr.name}" to your wardrobe.`);

      const remainingUnsaved = queue.filter((q, idx) => idx !== activeIndex && !q.saved);
      setQueue((prev) =>
        prev.map((item, idx) => (idx === activeIndex ? { ...item, saved: true } : item))
      );

      if (remainingUnsaved.length === 0) {
        navigate('/wardrobe');
      } else {
        const nextIdx = queue.findIndex((q, idx) => idx !== activeIndex && !q.saved);
        if (nextIdx !== -1) setActiveIndex(nextIdx);
      }
    } catch (error) {
      if (error instanceof FirestoreOperationError && error.code === 'permission-denied') {
        pushToast(
          'error',
          'Firestore denied this save. Deploy the latest firestore.rules and verify your account email.'
        );
      } else if (error instanceof FirestoreOperationError) {
        pushToast('error', `Firestore save failed${error.code ? ` (${error.code})` : ''}: ${error.message}`);
      } else {
        console.error('Failed to save garment.', error);
        pushToast('error', 'Failed to save garment. Check the connection and try again.');
      }
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <button
          onClick={() => navigate('/wardrobe')}
          className="inline-flex items-center gap-2 text-sm font-medium text-[#9292A2] hover:text-[#101329] cursor-pointer"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Wardrobe
        </button>
      </div>

      {/* Dark Midnight Navy Upload Studio (Inspired by Reference Image) */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={`rounded-3xl bg-[#101329] text-white p-6 sm:p-8 border-2 transition-colors ${
          dragActive ? 'border-[#C89BE8]' : 'border-transparent'
        }`}
      >
        <div className="max-w-xl mx-auto text-center space-y-4">
          <button
            type="button"
            onClick={() => setCameraOpen(true)}
            className="w-16 h-16 rounded-full bg-[#C89BE8] text-[#101329] flex items-center justify-center mx-auto hover:bg-[#E5D5F0] transition-colors cursor-pointer"
            aria-label="Capture garment photo with camera"
          >
            <Camera className="w-7 h-7" />
          </button>

          <div className="space-y-1.5">
            <h2 className="font-display text-2xl font-bold tracking-tight">
              Snap or Upload Garments
            </h2>
            <p className="text-sm text-white/70">
              Drag and drop one or multiple photos, upload from files, or use your live camera.
              OpenCV garment segmentation and custom ML color prediction run automatically before you confirm.
            </p>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-white text-[#101329] text-xs font-semibold hover:bg-[#E5D5F0] transition-colors cursor-pointer"
            >
              <Upload className="w-4 h-4" />
              Choose Image(s)
            </button>
            <button
              type="button"
              onClick={() => setCameraOpen(true)}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#171A32] border border-white/15 text-white text-xs font-semibold hover:bg-white/10 transition-colors cursor-pointer"
            >
              <Camera className="w-4 h-4 text-[#C89BE8]" />
              Open Live Camera
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
          />
          <input
            ref={cameraInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
          />
        </div>
      </div>

      {processingCount > 0 && (
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/10 flex items-center gap-3 text-sm">
          <Loader2 className="w-5 h-5 text-[#101329] animate-spin" />
          <span>
            Cleaning studio background and analyzing attributes for {processingCount} image(s)…
          </span>
        </div>
      )}

      {/* Multi-upload Queue Selector */}
      {queue.length > 1 && (
        <div className="flex items-center gap-2 overflow-x-auto pb-1">
          {queue.map((item, idx) => (
            <button
              key={item.localId}
              onClick={() => setActiveIndex(idx)}
              className={`px-3.5 py-2 rounded-xl text-xs font-semibold whitespace-nowrap flex items-center gap-2 cursor-pointer ${
                idx === activeIndex
                  ? 'bg-[#101329] text-white'
                  : 'bg-white border border-[#101329]/10 text-[#101329]'
              }`}
            >
              {item.saved && <Check className="w-3.5 h-3.5 text-[#C89BE8]" />}
              <span>{item.attributes.name || item.fileName}</span>
            </button>
          ))}
        </div>
      )}

      {/* Review & Confirm Editor (Inspired by Reference Image "AI Read and Result") */}
      {activeItem && (
        <form
          onSubmit={handleConfirmSave}
          className="grid lg:grid-cols-12 gap-6 items-start"
        >
          {/* Left Studio Preview */}
          <div className="lg:col-span-5 bg-white rounded-3xl p-5 border border-[#101329]/8 space-y-4">
            <div className="relative aspect-square rounded-2xl bg-[#F5F4F7] overflow-hidden p-4 flex items-center justify-center">
              {/* Subtle Viewfinder Brackets inspired by Reference Image */}
              <div className="absolute top-3 left-3 w-5 h-5 border-t-2 border-l-2 border-[#101329]/20 rounded-tl-md pointer-events-none" />
              <div className="absolute top-3 right-3 w-5 h-5 border-t-2 border-r-2 border-[#101329]/20 rounded-tr-md pointer-events-none" />
              <div className="absolute bottom-3 left-3 w-5 h-5 border-b-2 border-l-2 border-[#101329]/20 rounded-bl-md pointer-events-none" />
              <div className="absolute bottom-3 right-3 w-5 h-5 border-b-2 border-r-2 border-[#101329]/20 rounded-br-md pointer-events-none" />

              <img
                src={
                  activeItem.showOriginal
                    ? activeItem.images.originalDataUrl
                    : activeItem.images.processedDataUrl
                }
                alt={activeItem.attributes.name}
                className="w-full h-full object-contain"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[#9292A2]">
                {activeItem.images.segmentationStatus === 'success'
                  ? `OpenCV garment segmented (${activeItem.images.segmentationProvider})`
                  : activeItem.images.segmentationStatus === 'low_contrast_warning'
                  ? 'Low-contrast edge cutout applied'
                  : 'Original framing retained (manual crop available)'}
              </span>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  disabled={reprocessingCrop}
                  onClick={() => setCropOpen(true)}
                  className="inline-flex items-center gap-1 font-semibold text-[#101329] hover:underline cursor-pointer"
                >
                  <Crop className="w-3.5 h-3.5 text-[#C89BE8]" />
                  {reprocessingCrop ? 'Cropping…' : 'Adjust Crop'}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setQueue((prev) =>
                      prev.map((q, idx) =>
                        idx === activeIndex ? { ...q, showOriginal: !q.showOriginal } : q
                      )
                    )
                  }
                  className="font-semibold text-[#101329] hover:underline cursor-pointer"
                >
                  {activeItem.showOriginal ? 'View Studio Cutout' : 'View Original'}
                </button>
              </div>
            </div>

            {activeItem.opencvResult && (
              <div className="rounded-xl bg-[#F5F4F7] p-3 text-[11px] space-y-1.5 text-[#101329]">
                <div className="flex items-center justify-between font-semibold">
                  <span>OpenCV Image Intelligence</span>
                  <span className="font-mono-num text-[#9292A2]">
                    Seg {Math.round(activeItem.opencvResult.segmentation.confidence * 100)}% · FG{' '}
                    {Math.round(activeItem.opencvResult.segmentation.foreground_ratio * 100)}%
                  </span>
                </div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-[#9292A2]">
                  <span>
                    Box {activeItem.opencvResult.geometry.garment_dimensions_px.width}×
                    {activeItem.opencvResult.geometry.garment_dimensions_px.height}px
                  </span>
                  <span>Quality {Math.round(activeItem.opencvResult.image_quality.quality_score * 100)}%</span>
                  <span>Dominant {activeItem.opencvResult.color_regions.dominant_hex}</span>
                </div>
                {activeItem.opencvResult.segmentation.manual_crop_recommended && (
                  <button
                    type="button"
                    onClick={() => setCropOpen(true)}
                    className="mt-1 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-amber-100 text-amber-900 font-semibold cursor-pointer"
                  >
                    <Crop className="w-3 h-3" />
                    Segmentation uncertain — click to manually crop garment
                  </button>
                )}
              </div>
            )}

            {activeItem.images.segmentationFailureReason && (
              <div className="flex items-start gap-2 rounded-xl bg-amber-50 text-amber-800 p-2.5 text-xs">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{activeItem.images.segmentationFailureReason}</span>
              </div>
            )}

            {activeItem.images.qualityReport.warnings.length > 0 && (
              <div className="rounded-xl bg-[#F5F4F7] p-3 text-xs space-y-1">
                <p className="font-semibold text-[#101329]">Image Quality Notes</p>
                {activeItem.images.qualityReport.warnings.map((w) => (
                  <p key={w} className="text-[#9292A2]">
                    • {w}
                  </p>
                ))}
              </div>
            )}

            {activeItem.images.colorClusters.length > 0 && (
              <div className="pt-2 border-t border-[#101329]/8 space-y-2">
                <p className="text-xs font-semibold text-[#101329]">
                  CIELAB Color Clusters (ΔE₀₀)
                </p>
                <div className="grid grid-cols-2 gap-2">
                  {activeItem.images.colorClusters.slice(0, 4).map((c) => (
                    <div
                      key={c.name}
                      className="flex items-center gap-2 rounded-xl bg-[#F5F4F7] px-2.5 py-2 text-xs"
                    >
                      <span
                        className="w-3.5 h-3.5 rounded-full border border-[#101329]/15 shrink-0"
                        style={{ backgroundColor: c.hex }}
                      />
                      <span className="truncate font-medium text-[#101329] flex-1">{c.name}</span>
                      <span className="font-mono-num text-[11px] text-[#9292A2]">
                        {Math.round(c.proportion * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="pt-3 border-t border-[#101329]/8 space-y-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#101329]">
                  <Sparkles className="w-3.5 h-3.5 text-[#C89BE8]" />
                  AI Read & Confidence
                </span>
                <span className="font-mono-num text-[#101329]">
                  {Math.round(activeItem.attributes.confidence * 100)}% ·{' '}
                  {activeItem.attributes.validationStatus ?? 'accepted'}
                </span>
              </div>
              <p className="text-xs text-[#9292A2]">{activeItem.attributes.source}</p>

              {activeItem.attributes.attributeConfidence && (
                <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-[#9292A2] bg-[#F5F4F7] rounded-xl p-2.5">
                  <div className="flex justify-between">
                    <span>Category</span>
                    <span className="font-mono-num text-[#101329]">
                      {Math.round(activeItem.attributes.attributeConfidence.category * 100)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Color</span>
                    <span className="font-mono-num text-[#101329]">
                      {Math.round(activeItem.attributes.attributeConfidence.primaryColor * 100)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Pattern</span>
                    <span className="font-mono-num text-[#101329]">
                      {Math.round(activeItem.attributes.attributeConfidence.pattern * 100)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Fabric</span>
                    <span className="font-mono-num text-[#101329]">
                      {Math.round(activeItem.attributes.attributeConfidence.fabricType * 100)}%
                    </span>
                  </div>
                </div>
              )}

              {activeItem.attributes.visualObservations && (
                <div className="text-[11px] text-[#9292A2] space-y-1">
                  <p>
                    <strong className="text-[#101329]">Observed:</strong>{' '}
                    {activeItem.attributes.visualObservations.silhouette}
                  </p>
                  {activeItem.attributes.inferredProperties?.formalityReasoning && (
                    <p>
                      <strong className="text-[#101329]">Inferred:</strong>{' '}
                      {activeItem.attributes.inferredProperties.formalityReasoning}
                    </p>
                  )}
                </div>
              )}

              {activeItem.attributes.correctionsApplied &&
                activeItem.attributes.correctionsApplied.length > 0 && (
                  <p className="text-[11px] text-[#9292A2]">
                    Normalized: {activeItem.attributes.correctionsApplied.join(' · ')}
                  </p>
                )}

              {activeItem.attributes.colorMethod && (
                <div className="rounded-xl bg-[#F5F4F7] p-3 text-xs space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[#101329]">
                      {activeItem.attributes.colorMethod === 'custom_ml'
                        ? 'Custom ML Color Classifier'
                        : 'Deterministic CIELAB Fallback'}
                    </span>
                    <span className="font-mono-num text-[11px] text-[#9292A2]">
                      {Math.round(
                        (activeItem.attributes.colorConfidence ??
                          activeItem.attributes.attributeConfidence?.primaryColor ??
                          0.65) * 100
                      )}
                      % conf
                    </span>
                  </div>
                  {activeItem.attributes.colorModelVersion && (
                    <p className="text-[11px] text-[#9292A2] font-mono-num">
                      Model: {activeItem.attributes.colorModelVersion}
                    </p>
                  )}
                  {activeItem.attributes.classProbabilities && (
                    <div className="space-y-1 pt-1">
                      {Object.entries(activeItem.attributes.classProbabilities)
                        .sort((a, b) => b[1] - a[1])
                        .slice(0, 3)
                        .map(([cls, prob]) => (
                          <div key={cls} className="flex items-center gap-2 text-[11px]">
                            <span className="w-16 truncate text-[#101329] font-medium">{cls}</span>
                            <div className="flex-1 h-1.5 rounded-full bg-white overflow-hidden">
                              <div
                                className="h-full bg-[#101329] rounded-full"
                                style={{ width: `${Math.max(3, Math.round(prob * 100))}%` }}
                              />
                            </div>
                            <span className="w-9 text-right font-mono-num text-[#9292A2]">
                              {Math.round(prob * 100)}%
                            </span>
                          </div>
                        ))}
                    </div>
                  )}
                </div>
              )}

              {activeItem.attributes.colorReviewRequired && (
                <div className="flex items-start gap-2 rounded-xl bg-amber-50 text-amber-800 p-2.5 text-xs">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>
                    {activeItem.attributes.colorReviewReason ||
                      'Low calibrated color confidence — please verify or adjust the shirt color before saving.'}
                  </span>
                </div>
              )}

              {activeItem.notice && (
                <div className="flex items-start gap-2 rounded-xl bg-amber-50 text-amber-800 p-2.5 text-xs">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{activeItem.notice}</span>
                </div>
              )}
            </div>
          </div>

          {/* Right Editable Attribute Form */}
          <div className="lg:col-span-7 bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-5">
            <div>
              <h3 className="font-display text-lg font-bold">Confirm Garment Attributes</h3>
              <p className="text-xs text-[#9292A2]">
                Review and edit every field before saving to your Smart Collection Bank.
              </p>
            </div>

            <div className="grid sm:grid-cols-2 gap-4">
              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Garment Name
                </label>
                <input
                  type="text"
                  required
                  value={activeItem.attributes.name}
                  onChange={(e) => updateActiveAttr('name', e.target.value)}
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm font-medium text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">Category</label>
                <select
                  value={activeItem.attributes.category}
                  onChange={(e) => {
                    const cat = e.target.value as GarmentCategory;
                    updateActiveAttr('category', cat);
                    updateActiveAttr(
                      'washAfterWears',
                      resolveCategoryWashThreshold(cat, profile?.washRules)
                    );
                  }}
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                >
                  {GARMENT_CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Subcategory
                </label>
                <input
                  type="text"
                  value={activeItem.attributes.subcategory}
                  onChange={(e) => updateActiveAttr('subcategory', e.target.value)}
                  placeholder="Not detected — e.g. Oxford, Chino, Bomber"
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Primary Color
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="color"
                    value={activeItem.attributes.primaryColorHex}
                    onChange={(e) => updateActiveAttr('primaryColorHex', e.target.value)}
                    aria-label="Primary color hex"
                    className="w-10 h-10 rounded-xl border border-[#101329]/10 bg-transparent cursor-pointer shrink-0"
                  />
                  <input
                    type="text"
                    required
                    value={activeItem.attributes.primaryColor}
                    onChange={(e) => updateActiveAttr('primaryColor', e.target.value)}
                    className="flex-1 min-w-0 rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                  />
                </div>
                {(activeItem.attributes.primaryColor.trim().toLowerCase() !==
                  activeItem.predictedColor.trim().toLowerCase() ||
                  activeItem.attributes.primaryColorHex.trim().toLowerCase() !==
                    activeItem.predictedColorHex.trim().toLowerCase()) && (
                  <label className="mt-2 flex items-start gap-2 text-[11px] text-[#101329] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={activeItem.consentForTraining}
                      onChange={(e) =>
                        setQueue((prev) =>
                          prev.map((q, idx) =>
                            idx === activeIndex
                              ? { ...q, consentForTraining: e.target.checked }
                              : q
                          )
                        )
                      }
                      className="mt-0.5 rounded border-[#101329]/25"
                    />
                    <span>
                      Allow this color correction ({activeItem.predictedColor} →{' '}
                      {activeItem.attributes.primaryColor}) to help improve BestFit&apos;s custom ML
                      color model.
                    </span>
                  </label>
                )}
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Formality Level
                </label>
                <select
                  value={activeItem.attributes.formality}
                  onChange={(e) => updateActiveAttr('formality', e.target.value as FormalityLevel)}
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                >
                  {FORMALITY_LEVELS.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">Pattern</label>
                <select
                  value={activeItem.attributes.pattern}
                  onChange={(e) => updateActiveAttr('pattern', e.target.value)}
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                >
                  {GARMENT_PATTERNS.map((pattern) => (
                    <option key={pattern} value={pattern}>
                      {pattern === 'Unknown' ? 'Not detected' : pattern}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Fabric Type
                </label>
                <input
                  type="text"
                  value={
                    activeItem.attributes.fabricType.toLowerCase() === 'unknown'
                      ? ''
                      : activeItem.attributes.fabricType
                  }
                  onChange={(e) => updateActiveAttr('fabricType', e.target.value)}
                  placeholder="Not detected — enter if known"
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Fabric Weight
                </label>
                <select
                  value={activeItem.attributes.fabricWeight}
                  onChange={(e) => updateActiveAttr('fabricWeight', e.target.value as FabricWeight)}
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                >
                  <option value="light">Light</option>
                  <option value="medium">Medium</option>
                  <option value="heavy">Heavy</option>
                  <option value="unknown">Not detected</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Wash After (Wears){' '}
                  <span className="text-[11px] font-normal">
                    {activeItem.attributes.source.startsWith('Local ML (')
                      ? '· category default'
                      : activeItem.attributes.washAfterWears === 0
                      ? '· Not washable'
                      : '(0 = No auto-wash)'}
                  </span>
                </label>
                <input
                  type="number"
                  min={0}
                  max={50}
                  value={activeItem.attributes.washAfterWears}
                  onChange={(e) =>
                    updateActiveAttr('washAfterWears', Math.max(0, Number(e.target.value) || 0))
                  }
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm font-mono-num text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                />
              </div>

              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-[#9292A2] mb-2">
                  Season Suitability
                </label>
                <div className="flex flex-wrap gap-2">
                  {SEASONS.map((s) => {
                    const selected = activeItem.attributes.seasons.includes(s);
                    return (
                      <button
                        type="button"
                        key={s}
                        onClick={() => toggleSeason(s)}
                        className={`px-3 py-1.5 rounded-xl text-xs font-medium transition-colors cursor-pointer ${
                          selected
                            ? 'bg-[#101329] text-white'
                            : 'bg-[#F5F4F7] text-[#9292A2] hover:text-[#101329]'
                        }`}
                      >
                        {s}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-[#9292A2] mb-1">
                  Description / Notes
                </label>
                <textarea
                  rows={2}
                  value={activeItem.attributes.description}
                  onChange={(e) => updateActiveAttr('description', e.target.value)}
                  className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
                />
              </div>
            </div>

            <div className="pt-3 border-t border-[#101329]/8 flex items-center justify-end gap-3">
              <button
                type="button"
                onClick={() => navigate('/wardrobe')}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold text-[#9292A2] hover:text-[#101329] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={saving || activeItem.saved}
                className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] disabled:opacity-50 cursor-pointer"
              >
                <Check className="w-4 h-4 text-[#C89BE8]" />
                <span>
                  {activeItem.saved
                    ? 'Saved'
                    : saving
                    ? 'Saving…'
                    : 'Confirm & Save Garment'}
                </span>
              </button>
            </div>
          </div>
        </form>
      )}
      <CameraStudioModal
        open={cameraOpen}
        title="Capture Garment Photo"
        subtitle="Frame shirt or garment clearly against floor, hanger, bed, or plain background."
        defaultFacingMode="environment"
        onClose={() => setCameraOpen(false)}
        onConfirmCapture={(file) => {
          const dt = new DataTransfer();
          dt.items.add(file);
          void handleFiles(dt.files, 'camera');
        }}
      />

      {activeItem && (
        <ManualCropModal
          open={cropOpen}
          imageDataUrl={activeItem.images.originalDataUrl}
          onClose={() => setCropOpen(false)}
          onApplyCrop={(box) => void handleApplyManualCrop(box)}
        />
      )}
    </div>
  );
};
