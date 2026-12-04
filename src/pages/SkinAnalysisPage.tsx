import React, { useRef, useState } from 'react';
import { AlertCircle, Camera, Check, Palette, ShieldCheck, Trash2, Upload } from 'lucide-react';
import { CameraStudioModal } from '../components/CameraStudioModal';
import { useBestFit } from '../context/BestFitContext';
import { analyzeSelfieLocally } from '../lib/imageProcessing';
import { analyzeSkinUndertoneApi } from '../services/apiClient';
import {
  overrideProfileUndertone,
  saveSkinAnalysis,
} from '../services/bestfitStore';

const UNDERTONE_PALETTES: Record<'warm' | 'cool' | 'neutral', string[]> = {
  warm: ['Cream', 'Olive', 'Camel', 'Terracotta', 'Warm Brown', 'Mustard'],
  cool: ['Midnight Navy', 'Crisp White', 'Charcoal', 'Lavender', 'Sky Blue', 'Forest Green'],
  neutral: ['Midnight Navy', 'Cream', 'Slate Grey', 'Burgundy', 'Beige', 'Denim Blue'],
};

export const SkinAnalysisPage: React.FC = () => {
  const { user, profile, pushToast } = useBestFit();
  const fileRef = useRef<HTMLInputElement | null>(null);

  const [analyzing, setAnalyzing] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [undertone, setUndertone] = useState<'warm' | 'cool' | 'neutral'>(
    profile?.undertone && profile.undertone !== 'unset' ? profile.undertone : 'neutral'
  );
  const [contrastLevel, setContrastLevel] = useState<'high' | 'medium' | 'low'>(
    profile?.contrastLevel && profile.contrastLevel !== 'unset'
      ? profile.contrastLevel
      : 'medium'
  );
  const [confidence, setConfidence] = useState<number>(profile?.undertoneConfidence || 0);
  const [recommendedColors, setRecommendedColors] = useState<string[]>(
    profile?.recommendedColorFamilies?.length
      ? profile.recommendedColorFamilies
      : UNDERTONE_PALETTES.neutral
  );
  const [notes, setNotes] = useState<string>('');
  const [uncertaintyReasons, setUncertaintyReasons] = useState<string[]>([]);
  const [lightingSummary, setLightingSummary] = useState<string>('');
  const [saving, setSaving] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);

  const handleSelfie = async (file: File | undefined) => {
    if (!file || !user) return;
    setAnalyzing(true);
    try {
      const localRes = await analyzeSelfieLocally(file);
      setPreviewUrl(localRes.dataUrl);

      const apiRes = await analyzeSkinUndertoneApi(localRes.dataUrl, localRes.lightingReport);
      const chosen = apiRes || {
        ...localRes,
        uncertaintyReasons: localRes.lightingReport.uncertaintyReasons,
      };
      const sm = apiRes?.skinMetrics;
      const ratioPct = ((sm?.skinPixelRatio ?? localRes.lightingReport.skinPixelRatio) * 100).toFixed(0);
      const castMag = (sm?.colorCastMagnitude ?? localRes.lightingReport.colorCastMagnitude).toFixed(2);
      const itaDeg = sm?.itaAngleDeg ?? localRes.lightingReport.itaAngleDeg;
      const faceBadge =
        apiRes?.faceDetected === false
          ? 'No face detected'
          : sm?.faceDetectionQuality
          ? `YuNet face (${sm.faceDetectionQuality})`
          : 'Canvas region';
      setLightingSummary(
        `${faceBadge} · Skin ${ratioPct}% · Cast ${castMag} · ITA ${itaDeg}°`
      );

      setUndertone(chosen.undertone);
      setContrastLevel(chosen.contrastLevel);
      setConfidence(chosen.confidence);
      setRecommendedColors(
        chosen.recommendedColors.length > 0
          ? chosen.recommendedColors
          : UNDERTONE_PALETTES[chosen.undertone]
      );
      setNotes(chosen.notes);
      setUncertaintyReasons(
        Array.from(
          new Set([
            ...(chosen.uncertaintyReasons ?? []),
            ...localRes.lightingReport.uncertaintyReasons,
          ])
        )
      );

      await saveSkinAnalysis(user.uid, {
        undertone: chosen.undertone,
        contrastLevel: chosen.contrastLevel,
        confidence: chosen.confidence,
        recommendedColors:
          chosen.recommendedColors.length > 0
            ? chosen.recommendedColors
            : UNDERTONE_PALETTES[chosen.undertone],
        avoidColors: chosen.avoidColors,
        notes: chosen.notes,
        overridden: false,
      });

      pushToast('success', 'Undertone analysis completed and saved. You may edit or override below.');
    } catch (err) {
      pushToast('error', err instanceof Error ? err.message : 'Unable to analyze selfie.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSaveOverride = async () => {
    if (!user) return;
    setSaving(true);
    try {
      const palette = UNDERTONE_PALETTES[undertone];
      setRecommendedColors(palette);
      await overrideProfileUndertone(user.uid, undertone, contrastLevel, palette);
      pushToast('success', `Saved ${undertone} undertone (${contrastLevel} contrast) preference.`);
    } catch {
      pushToast('error', 'Failed to update undertone preference.');
    } finally {
      setSaving(false);
    }
  };

  const handleClearSelfieAndReset = async () => {
    setPreviewUrl(null);
    if (!user) return;
    try {
      await overrideProfileUndertone(user.uid, 'unset', 'unset', []);
      setConfidence(0);
      setNotes('');
      setUncertaintyReasons([]);
      setLightingSummary('');
      pushToast('info', 'Selfie cleared and undertone personalization disabled.');
    } catch {
      pushToast('error', 'Failed to reset undertone settings.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-[#101329] text-white rounded-3xl p-6 sm:p-8 flex flex-col md:flex-row md:items-center justify-between gap-6">
        <div className="space-y-2 max-w-xl">
          <div className="inline-flex items-center gap-2 text-xs font-medium text-[#C89BE8]">
            <Palette className="w-4 h-4" />
            Optional Color Personalization
          </div>
          <h2 className="font-display text-2xl font-bold">Skin Undertone & Contrast Studio</h2>
          <p className="text-xs sm:text-sm text-white/75 leading-relaxed">
            Upload a selfie in indirect daylight to estimate warm, cool, or neutral undertones and
            contrast level. Your selfie is never saved to the database—only your resulting palette
            preference is stored.
          </p>
        </div>

        <div className="flex flex-wrap gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => setCameraOpen(true)}
            disabled={analyzing}
            className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-[#C89BE8] text-[#101329] text-xs font-bold hover:bg-[#E5D5F0] cursor-pointer disabled:opacity-50"
          >
            <Camera className="w-4 h-4" />
            {analyzing ? 'Analyzing…' : 'Use Camera'}
          </button>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            disabled={analyzing}
            className="inline-flex items-center gap-2 px-4 py-3 rounded-2xl bg-white/10 text-white text-xs font-semibold hover:bg-white/20 cursor-pointer disabled:opacity-50"
          >
            <Upload className="w-4 h-4" />
            Upload Selfie
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => handleSelfie(e.target.files?.[0])}
          />
        </div>
      </div>

      {/* Explicit Disclaimer */}
      <div className="bg-amber-50 rounded-2xl p-4 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <p>
            <strong>Manual confirmation recommended:</strong> camera undertone estimation scored
            macro-F1 0.556 in evaluation and can shift with ambient light and camera white balance.
            Treat the result as a suggestion, then choose your undertone below.
          </p>
          <p>
            For a better estimate, face a window in indirect daylight or open shade. Avoid direct
            sunlight, strong indoor lights, filters, and tinted glasses.
          </p>
          <p className="text-amber-800">
            BestFit never infers character or personal traits from facial features. Your selfie is
            used transiently and is not saved.
          </p>
        </div>
      </div>

      <div className="grid lg:grid-cols-12 gap-6 items-start">
        {/* Manual Override & Current Setting */}
        <div className="lg:col-span-7 bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-lg font-bold">Confirm Your Color Profile</h3>
              <p className="text-xs text-[#9292A2]">
                {confidence > 0
                  ? `Model estimate: ${Math.round(confidence * 100)}% confidence · change any selection below`
                  : 'Choose your undertone and contrast manually, or run a selfie estimate'}
              </p>
            </div>
            {(previewUrl || (profile?.undertone && profile.undertone !== 'unset')) && (
              <button
                onClick={handleClearSelfieAndReset}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-rose-600 hover:underline cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Remove & Reset
              </button>
            )}
          </div>

          {previewUrl && (
            <div className="flex items-center gap-4 p-3 rounded-2xl bg-[#F5F4F7]">
              <img
                src={previewUrl}
                alt="Temporary analysis preview"
                className="w-16 h-16 rounded-xl object-cover"
              />
              <div className="text-xs text-[#9292A2]">
                <p className="font-semibold text-[#101329]">Temporary Session Preview</p>
                <p>Not persisted to cloud storage; discarded when you leave this page.</p>
              </div>
            </div>
          )}

          <div className="space-y-3">
            <label className="block text-xs font-semibold text-[#101329]">
              Your Undertone · Select or override the estimate
            </label>
            <div className="grid grid-cols-3 gap-2.5">
              {(['warm', 'cool', 'neutral'] as const).map((tone) => (
                <button
                  type="button"
                  key={tone}
                  onClick={() => {
                    setUndertone(tone);
                    setRecommendedColors(UNDERTONE_PALETTES[tone]);
                  }}
                  className={`py-3 rounded-xl text-xs font-bold capitalize cursor-pointer ${
                    undertone === tone
                      ? 'bg-[#101329] text-white'
                      : 'bg-[#F5F4F7] text-[#101329] hover:bg-[#E5D5F0]/40'
                  }`}
                >
                  {tone}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <label className="block text-xs font-medium text-[#9292A2]">Contrast Level</label>
            <div className="grid grid-cols-3 gap-2.5">
              {(['low', 'medium', 'high'] as const).map((lvl) => (
                <button
                  type="button"
                  key={lvl}
                  onClick={() => setContrastLevel(lvl)}
                  className={`py-3 rounded-xl text-xs font-bold capitalize cursor-pointer ${
                    contrastLevel === lvl
                      ? 'bg-[#101329] text-white'
                      : 'bg-[#F5F4F7] text-[#101329] hover:bg-[#E5D5F0]/40'
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>
          </div>

          {lightingSummary && (
            <p className="text-xs font-mono-num text-[#101329] bg-[#F5F4F7] rounded-xl p-3">
              Lighting check: {lightingSummary}
            </p>
          )}

          {uncertaintyReasons.length > 0 && (
            <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs text-amber-800 space-y-1">
              <p className="font-semibold">Lighting & Framing Warnings</p>
              {uncertaintyReasons.map((r) => (
                <p key={r}>• {r}</p>
              ))}
            </div>
          )}

          {notes && (
            <p className="text-xs text-[#9292A2] bg-[#F5F4F7] rounded-xl p-3">{notes}</p>
          )}

          <button
            onClick={handleSaveOverride}
            disabled={saving}
            className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer"
          >
            <Check className="w-4 h-4 text-[#C89BE8]" />
            {saving ? 'Saving…' : 'Save My Undertone Choice'}
          </button>
        </div>

        {/* Recommended Color Families */}
        <div className="lg:col-span-5 bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
          <h3 className="font-display text-base font-bold">Recommended Wardrobe Colors</h3>
          <p className="text-xs text-[#9292A2]">
            The recommendation engine gives a positive scoring weight to garments matching these
            color families.
          </p>
          <div className="grid grid-cols-2 gap-2.5">
            {recommendedColors.map((colorName) => (
              <div
                key={colorName}
                className="rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-xs font-semibold text-[#101329]"
              >
                {colorName}
              </div>
            ))}
          </div>
          <div className="pt-3 border-t border-[#101329]/8 flex items-center gap-2 text-xs text-[#9292A2]">
            <ShieldCheck className="w-4 h-4 text-[#101329]" />
            <span>You control this profile anytime from Settings.</span>
          </div>
        </div>
      </div>
      <CameraStudioModal
        open={cameraOpen}
        title="Skin Undertone Check (Transient)"
        subtitle="Face a window in indirect daylight or open shade; avoid direct sun and indoor lighting. Frame is discarded after analysis."
        defaultFacingMode="user"
        onClose={() => setCameraOpen(false)}
        onConfirmCapture={(file) => {
          void handleSelfie(file);
        }}
      />
    </div>
  );
};
