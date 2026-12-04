import React, { useEffect, useRef, useState } from 'react';
import { ArrowLeft, Check, RefreshCw, Sparkles, Trash2, Upload } from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import { prepareGarmentImageForOpenCv, processGarmentImageFile } from '../lib/imageProcessing';
import {
  analyzeGarmentImageApi,
  processGarmentWithOpenCvApi,
} from '../services/apiClient';
import {
  deleteGarment,
  recordColorCorrection,
  updateGarmentDetails,
  updateGarmentStatus,
} from '../services/bestfitStore';
import {
  FabricWeight,
  FORMALITY_LEVELS,
  FormalityLevel,
  GARMENT_CATEGORIES,
  GARMENT_PATTERNS,
  GarmentStatus,
  SEASONS,
  SeasonTag,
} from '../types/bestfit';

export const GarmentDetailPage: React.FC<{ garmentId: string }> = ({ garmentId }) => {
  const { user, garments, garmentImages, statusHistory, navigate, pushToast } = useBestFit();
  const garment = garments.find((g) => g.id === garmentId);
  const replaceInputRef = useRef<HTMLInputElement | null>(null);

  const [showOriginal, setShowOriginal] = useState(false);
  const [editing, setEditing] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [saving, setSaving] = useState(false);
  const [reprocessing, setReprocessing] = useState(false);

  const [name, setName] = useState('');
  const [category, setCategory] = useState('');
  const [subcategory, setSubcategory] = useState('');
  const [primaryColor, setPrimaryColor] = useState('');
  const [primaryColorHex, setPrimaryColorHex] = useState('#395C8A');
  const [pattern, setPattern] = useState('');
  const [fabricType, setFabricType] = useState('');
  const [fabricWeight, setFabricWeight] = useState<FabricWeight>('medium');
  const [formality, setFormality] = useState<FormalityLevel>('Smart Casual');
  const [seasons, setSeasons] = useState<string[]>(['All-Season']);
  const [washAfterWears, setWashAfterWears] = useState(1);
  const [description, setDescription] = useState('');
  const [consentForTraining, setConsentForTraining] = useState(false);

  useEffect(() => {
    if (!garment) return;
    setName(garment.name);
    setCategory(garment.category);
    setSubcategory(garment.subcategory);
    setPrimaryColor(garment.primaryColor);
    setPrimaryColorHex(garment.primaryColorHex);
    setPattern(garment.pattern);
    setFabricType(garment.fabricType);
    setFabricWeight(garment.fabricWeight);
    setFormality(garment.formality);
    setSeasons(garment.seasons);
    setWashAfterWears(garment.washAfterWears);
    setDescription(garment.description);
  }, [garment]);

  if (!garment) {
    return (
      <div className="bg-white rounded-3xl p-10 border border-[#101329]/8 text-center space-y-4">
        <p className="text-sm text-[#9292A2]">Garment not found or still loading.</p>
        <button
          onClick={() => navigate('/wardrobe')}
          className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
        >
          Return to Wardrobe
        </button>
      </div>
    );
  }

  const itemHistory = statusHistory.filter((h) => h.garmentId === garment.id).slice(0, 8);

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user) return;
    setSaving(true);
    try {
      const colorEdited =
        primaryColor.trim().toLowerCase() !== garment.primaryColor.trim().toLowerCase() ||
        primaryColorHex.trim().toLowerCase() !== garment.primaryColorHex.trim().toLowerCase();

      await updateGarmentDetails(user.uid, garment.id, {
        name,
        category,
        subcategory,
        primaryColor,
        primaryColorHex,
        pattern,
        fabricType,
        fabricWeight,
        formality,
        seasons,
        washAfterWears,
        description,
        ...(colorEdited
          ? {
              colorUserCorrected: true,
              colorMethod: 'user_manual',
              colorReviewRequired: false,
            }
          : {}),
      });

      if (colorEdited) {
        await recordColorCorrection(user.uid, {
          garmentId: garment.id,
          predictedColor: garment.primaryColor,
          predictedHex: garment.primaryColorHex,
          correctedColor: primaryColor,
          correctedHex: primaryColorHex,
          modelVersion: garment.colorModelVersion || 'legacy-or-manual',
          confidence: garment.colorConfidence ?? garment.aiConfidence ?? 0.7,
          consentForTraining,
          imageDataUrl: consentForTraining
            ? garmentImages[garment.id]?.processedDataUrl
            : undefined,
        }).catch(() => undefined);
      }

      setEditing(false);
      setConsentForTraining(false);
      pushToast('success', 'Garment details updated.');
    } catch {
      pushToast('error', 'Failed to update garment details.');
    } finally {
      setSaving(false);
    }
  };

  const buildReprocessUpdates = (attrs: {
    primaryColor?: string;
    primaryColorHex?: string;
    secondaryColors: string[];
    category: typeof garment.category;
    subcategory: string;
    pattern: string;
    colorModelVersion?: string;
    colorMethod?: typeof garment.colorMethod;
    colorConfidence?: number;
    colorReviewRequired?: boolean;
    secondaryColorDetails?: typeof garment.secondaryColorDetails;
    classProbabilities?: typeof garment.classProbabilities;
  }) => ({
    primaryColor: attrs.primaryColor || garment.primaryColor,
    primaryColorHex: attrs.primaryColorHex || garment.primaryColorHex,
    secondaryColors: attrs.secondaryColors,
    colorModelVersion: attrs.colorModelVersion,
    colorMethod: attrs.colorMethod,
    colorConfidence: attrs.colorConfidence,
    colorReviewRequired: attrs.colorReviewRequired,
    secondaryColorDetails: attrs.secondaryColorDetails,
    classProbabilities: attrs.classProbabilities,
    ...(garment.category === 'Other' && attrs.category !== 'Other'
      ? { category: attrs.category }
      : {}),
    ...(!garment.subcategory && attrs.subcategory ? { subcategory: attrs.subcategory } : {}),
    ...(garment.pattern === 'Unknown' && attrs.pattern !== 'Unknown'
      ? { pattern: attrs.pattern }
      : {}),
  });

  const handleReplaceImage = async (file: File | undefined) => {
    if (!file || !user) return;
    setReprocessing(true);
    try {
      const prep = await prepareGarmentImageForOpenCv(file);
      const opencvRes = await processGarmentWithOpenCvApi({
        imageDataUrl: prep.originalDataUrl,
        sourceType: 'upload',
      });
      const fallbackProcessed = opencvRes ? null : await processGarmentImageFile(file);
      const aiResult = await analyzeGarmentImageApi({
        imageDataUrl: prep.originalDataUrl,
        detectedColorName: garment.primaryColor,
        detectedColorHex: opencvRes?.color_regions.dominant_hex || fallbackProcessed?.detectedPrimaryHex || garment.primaryColorHex,
      });

      const nextProcessedUrl =
        opencvRes && opencvRes.segmentation.status !== 'failed'
          ? opencvRes.garment_crop_data_url
          : fallbackProcessed?.processedDataUrl || prep.originalDataUrl;
      const bgApplied = opencvRes
        ? opencvRes.segmentation.status !== 'failed'
        : Boolean(fallbackProcessed?.bgRemovalApplied);

      await updateGarmentDetails(
        user.uid,
        garment.id,
        buildReprocessUpdates(aiResult.attributes),
        {
          originalDataUrl: prep.originalDataUrl,
          processedDataUrl: nextProcessedUrl,
          bgRemovalApplied: bgApplied,
        }
      );
      pushToast(
        'success',
        `Photo replaced & analyzed via OpenCV + ML (${aiResult.attributes.primaryColor}).`
      );
    } catch (err) {
      pushToast('error', err instanceof Error ? err.message : 'Failed to replace image.');
    } finally {
      setReprocessing(false);
    }
  };

  const handleReprocessExisting = async () => {
    if (!user) return;
    const imgDoc = garmentImages[garment.id];
    const sourceUrl = imgDoc?.originalDataUrl || imgDoc?.processedDataUrl;
    if (!sourceUrl) {
      pushToast('info', 'No stored photo found to reprocess for this garment.');
      return;
    }
    setReprocessing(true);
    try {
      const opencvRes = await processGarmentWithOpenCvApi({
        imageDataUrl: sourceUrl,
        sourceType: 'reprocess',
      });
      const aiResult = await analyzeGarmentImageApi({
        imageDataUrl: sourceUrl,
        detectedColorName: garment.primaryColor,
        detectedColorHex: opencvRes?.color_regions.dominant_hex || garment.primaryColorHex,
      });

      const nextProcessedUrl =
        opencvRes && opencvRes.segmentation.status !== 'failed'
          ? opencvRes.garment_crop_data_url
          : imgDoc.processedDataUrl;

      await updateGarmentDetails(
        user.uid,
        garment.id,
        buildReprocessUpdates(aiResult.attributes),
        {
          originalDataUrl: imgDoc.originalDataUrl || sourceUrl,
          processedDataUrl: nextProcessedUrl,
          bgRemovalApplied: opencvRes ? opencvRes.segmentation.status !== 'failed' : imgDoc.bgRemovalApplied,
        }
      );
      pushToast(
        'success',
        `Reprocessed via OpenCV + ML (${aiResult.attributes.category}, ${aiResult.attributes.primaryColor}).`
      );
    } catch {
      pushToast('error', 'Failed to reprocess garment image.');
    } finally {
      setReprocessing(false);
    }
  };

  const handleDelete = async () => {
    if (!user) return;
    try {
      await deleteGarment(user.uid, garment.id);
      pushToast('info', `Deleted "${garment.name}".`);
      navigate('/wardrobe');
    } catch {
      pushToast('error', 'Could not delete garment.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-4">
        <button
          onClick={() => navigate('/wardrobe')}
          className="inline-flex items-center gap-2 text-sm font-medium text-[#9292A2] hover:text-[#101329] cursor-pointer"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Wardrobe
        </button>

        <div className="flex items-center gap-2">
          <button
            onClick={() => setEditing((v) => !v)}
            className="px-4 py-2 rounded-xl bg-white border border-[#101329]/12 text-xs font-semibold hover:bg-[#F5F4F7] cursor-pointer"
          >
            {editing ? 'Cancel Edit' : 'Edit Attributes'}
          </button>
          <button
            onClick={() => setConfirmDelete(true)}
            aria-label="Delete garment"
            className="p-2 rounded-xl bg-white border border-rose-200 text-rose-600 hover:bg-rose-50 cursor-pointer"
          >
            <Trash2 className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div className="grid lg:grid-cols-12 gap-6 items-start">
        {/* Photo & Quick Status */}
        <div className="lg:col-span-5 bg-white rounded-3xl p-5 border border-[#101329]/8 space-y-4">
          <div className="aspect-square rounded-2xl bg-[#F5F4F7] overflow-hidden p-4">
            <GarmentPhoto
              garmentId={garment.id}
              imageRef={garment.imageRef}
              name={garment.name}
              primaryColorHex={garment.primaryColorHex}
              preferOriginal={showOriginal}
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <button
              onClick={() => setShowOriginal((v) => !v)}
              className="text-[#9292A2] hover:text-[#101329] cursor-pointer"
            >
              {showOriginal ? 'Show Studio Preview' : 'Show Original Photo'}
            </button>
            <div className="flex items-center gap-3">
              <button
                type="button"
                disabled={reprocessing}
                onClick={() => void handleReprocessExisting()}
                className="inline-flex items-center gap-1 font-semibold text-[#101329] hover:underline cursor-pointer disabled:opacity-50"
              >
                <Sparkles className="w-3.5 h-3.5 text-[#C89BE8]" />
                {reprocessing ? 'Reprocessing…' : 'Reprocess OpenCV + ML'}
              </button>
              <button
                onClick={() => replaceInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 font-semibold text-[#101329] hover:underline cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5" />
                Replace Image
              </button>
            </div>
            <input
              ref={replaceInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleReplaceImage(e.target.files?.[0])}
            />
          </div>

          <div className="pt-4 border-t border-[#101329]/8 space-y-2">
            <p className="text-xs font-medium text-[#9292A2]">Availability State</p>
            <div className="grid grid-cols-2 gap-2">
              {(['available', 'in_wash', 'in_cleaning', 'archived'] as GarmentStatus[]).map((st) => (
                <button
                  key={st}
                  onClick={() => user && updateGarmentStatus(user.uid, garment, st)}
                  className={`py-2 px-3 rounded-xl text-xs font-semibold capitalize transition-colors cursor-pointer ${
                    garment.status === st
                      ? 'bg-[#101329] text-white'
                      : 'bg-[#F5F4F7] text-[#9292A2] hover:text-[#101329]'
                  }`}
                >
                  {st.replace('_', ' ')}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Details or Edit Form */}
        <div className="lg:col-span-7 space-y-6">
          {editing ? (
            <form
              onSubmit={handleSaveEdit}
              className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4"
            >
              <h2 className="font-display text-xl font-bold">Edit Garment</h2>
              <div className="grid sm:grid-cols-2 gap-4">
                <div className="sm:col-span-2">
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">Name</label>
                  <input
                    type="text"
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">Category</label>
                  <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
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
                    value={subcategory}
                    onChange={(e) => setSubcategory(e.target.value)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">
                    Primary Color
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      type="color"
                      value={primaryColorHex}
                      onChange={(e) => setPrimaryColorHex(e.target.value)}
                      className="w-10 h-10 rounded-xl border border-[#101329]/10"
                    />
                    <input
                      type="text"
                      value={primaryColor}
                      onChange={(e) => setPrimaryColor(e.target.value)}
                      className="flex-1 rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                    />
                  </div>
                  {(primaryColor.trim().toLowerCase() !== garment.primaryColor.trim().toLowerCase() ||
                    primaryColorHex.trim().toLowerCase() !==
                      garment.primaryColorHex.trim().toLowerCase()) && (
                    <label className="mt-2 flex items-start gap-2 text-[11px] text-[#101329] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={consentForTraining}
                        onChange={(e) => setConsentForTraining(e.target.checked)}
                        className="mt-0.5 rounded border-[#101329]/25"
                      />
                      <span>
                        Allow this color correction to help improve BestFit&apos;s custom ML color
                        model.
                      </span>
                    </label>
                  )}
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">Formality</label>
                  <select
                    value={formality}
                    onChange={(e) => setFormality(e.target.value as FormalityLevel)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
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
                    value={pattern}
                    onChange={(e) => setPattern(e.target.value)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                  >
                    {pattern && !GARMENT_PATTERNS.some((value) => value === pattern) && (
                      <option value={pattern}>{pattern}</option>
                    )}
                    {GARMENT_PATTERNS.map((value) => (
                      <option key={value} value={value}>
                        {value === 'Unknown' ? 'Not detected' : value}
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
                    value={fabricType.toLowerCase() === 'unknown' ? '' : fabricType}
                    onChange={(e) => setFabricType(e.target.value)}
                    placeholder="Not detected — enter if known"
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">
                    Fabric Weight
                  </label>
                  <select
                    value={fabricWeight}
                    onChange={(e) => setFabricWeight(e.target.value as FabricWeight)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                  >
                    <option value="light">Light</option>
                    <option value="medium">Medium</option>
                    <option value="heavy">Heavy</option>
                    <option value="unknown">Not detected</option>
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">
                    Wash After (Wears) <span className="font-normal">(0 = Not washable)</span>
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={50}
                    value={washAfterWears}
                    onChange={(e) => setWashAfterWears(Math.max(0, Number(e.target.value) || 0))}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm font-mono-num"
                  />
                </div>
                <div className="sm:col-span-2">
                  <label className="block text-xs font-medium text-[#9292A2] mb-1">Seasons</label>
                  <div className="flex flex-wrap gap-2">
                    {SEASONS.map((s: SeasonTag) => {
                      const active = seasons.includes(s);
                      return (
                        <button
                          type="button"
                          key={s}
                          onClick={() =>
                            setSeasons((prev) =>
                              prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]
                            )
                          }
                          className={`px-3 py-1.5 rounded-xl text-xs font-medium cursor-pointer ${
                            active ? 'bg-[#101329] text-white' : 'bg-[#F5F4F7] text-[#9292A2]'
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
                    Description
                  </label>
                  <textarea
                    rows={2}
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
                  />
                </div>
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="submit"
                  disabled={saving}
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
                >
                  <Check className="w-4 h-4 text-[#C89BE8]" />
                  {saving ? 'Saving…' : 'Save Changes'}
                </button>
              </div>
            </form>
          ) : (
            <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-5">
              <div>
                <p className="text-xs text-[#9292A2]">
                  {garment.category}
                  {garment.subcategory ? ` · ${garment.subcategory}` : ''} · {garment.formality}
                </p>
                <h2 className="font-display text-2xl font-bold text-[#101329] mt-1">
                  {garment.name}
                </h2>
                {garment.description && (
                  <p className="mt-2 text-sm text-[#9292A2] leading-relaxed">
                    {garment.description}
                  </p>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 pt-4 border-t border-[#101329]/8 text-sm">
                <div>
                  <p className="text-xs text-[#9292A2]">Color</p>
                  <div className="flex items-center gap-2 mt-1 font-medium">
                    <span
                      className="w-3.5 h-3.5 rounded-full border border-[#101329]/15"
                      style={{ backgroundColor: garment.primaryColorHex }}
                    />
                    <span>{garment.primaryColor}</span>
                  </div>
                </div>
                <div>
                  <p className="text-xs text-[#9292A2]">Pattern</p>
                  <p className="font-medium mt-1">
                    {!garment.pattern || garment.pattern === 'Unknown'
                      ? 'Not detected'
                      : garment.pattern}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-[#9292A2]">Fabric</p>
                  <p className="font-medium mt-1">
                    {garment.fabricType && garment.fabricType.toLowerCase() !== 'unknown'
                      ? garment.fabricType
                      : 'Not detected'}{' '}
                    ({garment.fabricWeight === 'unknown' ? 'weight not detected' : garment.fabricWeight})
                  </p>
                </div>
                <div>
                  <p className="text-xs text-[#9292A2]">Seasons</p>
                  <p className="font-medium mt-1">{garment.seasons.join(', ')}</p>
                </div>
                <div>
                  <p className="text-xs text-[#9292A2]">Total Wears</p>
                  <p className="font-mono-num font-bold mt-1">{garment.wearCount}</p>
                </div>
                <div>
                  <p className="text-xs text-[#9292A2]">Wash Cycle</p>
                  <p className="font-mono-num font-medium mt-1">
                    {garment.washAfterWears <= 0
                      ? 'Not washable (Spot-clean only)'
                      : `${garment.wearsSinceWash} / ${garment.washAfterWears} wears`}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-[#9292A2]">Last Worn</p>
                  <p className="font-mono-num font-medium mt-1">
                    {garment.lastWornAt || 'Never'}
                  </p>
                </div>
                <div className="col-span-2">
                  <p className="text-xs text-[#9292A2]">Detection Source</p>
                  <p className="font-medium mt-1 text-xs">
                    {garment.aiSource || 'Manual'} · Confidence{' '}
                    <span className="font-mono-num">{Math.round(garment.aiConfidence * 100)}%</span>
                  </p>
                </div>
                {garment.colorMethod && (
                  <div className="col-span-2 sm:col-span-3 rounded-2xl bg-[#F5F4F7] p-3.5 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-[#101329]">
                        Color Engine:{' '}
                        {garment.colorMethod === 'custom_ml'
                          ? 'Custom ML Classifier'
                          : garment.colorMethod === 'user_manual'
                          ? 'User Corrected'
                          : 'Deterministic CIELAB Fallback'}
                      </span>
                      <span className="font-mono-num text-[#9292A2]">
                        {garment.colorModelVersion || 'cielab-fallback'} ·{' '}
                        {Math.round((garment.colorConfidence ?? garment.aiConfidence) * 100)}% color
                        confidence
                      </span>
                    </div>
                    {garment.classProbabilities && (
                      <div className="grid sm:grid-cols-3 gap-2 pt-1">
                        {Object.entries(garment.classProbabilities)
                          .sort((a, b) => b[1] - a[1])
                          .slice(0, 3)
                          .map(([cls, prob]) => (
                            <div
                              key={cls}
                              className="flex items-center justify-between rounded-xl bg-white px-2.5 py-1.5 text-[11px]"
                            >
                              <span className="font-medium text-[#101329]">{cls}</span>
                              <span className="font-mono-num text-[#9292A2]">
                                {Math.round(prob * 100)}%
                              </span>
                            </div>
                          ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Status Change Audit Log */}
          <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-3">
            <div className="flex items-center gap-2">
              <RefreshCw className="w-4 h-4 text-[#101329]" />
              <h3 className="font-display text-base font-bold">Status History</h3>
            </div>
            {itemHistory.length === 0 ? (
              <p className="text-xs text-[#9292A2]">No laundry or status transitions recorded yet.</p>
            ) : (
              <div className="divide-y divide-[#101329]/8">
                {itemHistory.map((h) => (
                  <div key={h.id} className="py-2.5 flex items-center justify-between gap-4 text-xs">
                    <div>
                      <span className="font-semibold text-[#101329]">
                        {h.fromStatus.replace('_', ' ')} → {h.toStatus.replace('_', ' ')}
                      </span>
                      <p className="text-[#9292A2] mt-0.5">{h.note}</p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Delete Confirmation Modal */}
      {confirmDelete && (
        <div className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white rounded-3xl p-6 max-w-sm w-full space-y-4 shadow-xl">
            <h3 className="font-display text-lg font-bold">Delete “{garment.name}”?</h3>
            <p className="text-sm text-[#9292A2]">
              This permanently removes the garment and its studio image from your wardrobe.
            </p>
            <div className="flex items-center justify-end gap-2 pt-2">
              <button
                onClick={() => setConfirmDelete(false)}
                className="px-4 py-2 rounded-xl text-xs font-semibold text-[#9292A2] cursor-pointer"
              >
                Cancel
              </button>
              <button
                onClick={handleDelete}
                className="px-4 py-2 rounded-xl bg-rose-600 text-white text-xs font-semibold hover:bg-rose-700 cursor-pointer"
              >
                Delete Garment
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
