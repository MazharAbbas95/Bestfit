import React, { useRef, useState } from 'react';
import { AlertCircle, Camera, Check, Loader2, ShieldCheck, Smile, Sparkles, Upload } from 'lucide-react';
import { CameraStudioModal } from '../components/CameraStudioModal';
import { useBestFit } from '../context/BestFitContext';
import { fileToDataUrl } from '../lib/imageProcessing';
import { predictFacialExpressionApi } from '../services/apiClient';
import { createMoodCheckin } from '../services/bestfitStore';
import { ExpressionPredictionResult, MOODS } from '../types/bestfit';

const MOOD_DESCRIPTIONS: Record<string, string> = {
  'Confident & Bold': 'Prioritizes structured tailoring and expressive contrast.',
  Relaxed: 'Leans into breathable knits, soft textures, and effortless silhouettes.',
  'Low-Energy': 'Minimizes decision friction with monochrome or tonal neutral pairings.',
  Creative: 'Surfaces unexpected complementary or triadic color pairings.',
  Professional: 'Focuses on crisp collars, tailored trousers, and sharp formality.',
  Energetic: 'Highlights lighter layers and active-ready combinations.',
  Minimal: 'Curates clean neutral essentials with understated proportions.',
  Custom: 'Set your own daily style vibe.',
};

export const MoodPage: React.FC = () => {
  const { user, moodCheckins, navigate, pushToast } = useBestFit();
  const faceUploadRef = useRef<HTMLInputElement | null>(null);

  const [selectedMood, setSelectedMood] = useState<string>(moodCheckins[0]?.mood || 'Confident & Bold');
  const [customMood, setCustomMood] = useState('');
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);

  const [cameraOpen, setCameraOpen] = useState(false);
  const [analyzingFace, setAnalyzingFace] = useState(false);
  const [expressionResult, setExpressionResult] = useState<ExpressionPredictionResult | null>(null);
  const [appliedSuggestion, setAppliedSuggestion] = useState(false);

  const runExpressionAnalysis = async (dataUrl: string) => {
    setAnalyzingFace(true);
    try {
      const res = await predictFacialExpressionApi(dataUrl);
      if (!res) {
        pushToast('error', 'Expression ML service is currently offline. Select your mood manually below.');
        return;
      }
      setExpressionResult(res);
      setAppliedSuggestion(false);
      if (!res.face_detected) {
        pushToast('info', 'No clear face detected. You can retry or select your mood manually.');
      } else {
        pushToast('success', `Visible expression read: ${res.detected_expression}`);
      }
    } finally {
      setAnalyzingFace(false);
    }
  };

  const handleFaceFileUpload = async (file: File | undefined) => {
    if (!file) return;
    const dataUrl = await fileToDataUrl(file);
    await runExpressionAnalysis(dataUrl);
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user) return;
    setSaving(true);
    try {
      const effectiveMood =
        selectedMood === 'Custom' && customMood.trim() ? customMood.trim() : selectedMood;
      await createMoodCheckin(user.uid, {
        mood: effectiveMood,
        customMood: selectedMood === 'Custom' ? customMood.trim() : '',
        note: note.trim(),
        source: appliedSuggestion ? 'expression_assisted' : 'manual',
      });
      setNote('');
      setAppliedSuggestion(false);
      pushToast('success', `Mood checked in: ${effectiveMood}`);
    } catch {
      pushToast('error', 'Could not save mood check-in.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-[#101329] text-white rounded-3xl p-6 sm:p-8 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-2 text-xs font-medium text-[#C89BE8]">
            <Smile className="w-4 h-4" />
            Daily Vibe Personalization
          </div>
          <h2 className="font-display text-2xl font-bold">How do you want to feel today?</h2>
          <p className="text-xs sm:text-sm text-white/70 max-w-xl">
            Your mood guides color contrast and silhouette weighting in the Style Assistant. Used
            strictly as a styling signal.
          </p>
        </div>
        <button
          onClick={() => navigate('/style-assistant')}
          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-[#C89BE8] text-[#101329] text-xs font-bold hover:bg-[#E5D5F0] shrink-0 cursor-pointer"
        >
          <Sparkles className="w-4 h-4" />
          Style for This Mood
        </button>
      </div>

      {/* Optional Transient Camera Facial Expression Assist (System 2) */}
      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <h3 className="font-display text-base font-bold text-[#101329]">
              Optional Camera Expression Assist
            </h3>
            <p className="text-xs text-[#9292A2] max-w-2xl">
              Optionally analyze visible facial expression using BestFit&apos;s custom ML classifier.
              Images are processed transiently in memory and never stored. Always select your actual mood manually below.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={analyzingFace}
              onClick={() => setCameraOpen(true)}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer disabled:opacity-50"
            >
              {analyzingFace ? (
                <Loader2 className="w-4 h-4 animate-spin text-[#C89BE8]" />
              ) : (
                <Camera className="w-4 h-4 text-[#C89BE8]" />
              )}
              Use Camera
            </button>
            <button
              type="button"
              disabled={analyzingFace}
              onClick={() => faceUploadRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#F5F4F7] text-[#101329] text-xs font-semibold hover:bg-[#E5D5F0]/50 cursor-pointer disabled:opacity-50"
            >
              <Upload className="w-4 h-4" />
              Upload Frame
            </button>
            <input
              ref={faceUploadRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => void handleFaceFileUpload(e.target.files?.[0])}
            />
          </div>
        </div>

        <div className="flex items-center gap-2 text-[11px] text-[#9292A2]">
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
          <span>Transient processing only — selfie frames are never persisted to Firestore or disk.</span>
        </div>

        {expressionResult && (
          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-[#9292A2]">Visible Expression: </span>
                <span className="font-bold text-[#101329]">
                  {expressionResult.face_detected
                    ? expressionResult.detected_expression
                    : 'No face detected'}
                </span>
                {expressionResult.face_detected && (
                  <span className="ml-2 font-mono-num text-[#9292A2]">
                    ({Math.round(expressionResult.confidence * 100)}% conf)
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-2 text-[11px] font-mono-num text-[#9292A2]">
                <span>Face: {expressionResult.face_detection_quality}</span>
                <span>· Quality: {expressionResult.image_quality_status}</span>
                <span>· {expressionResult.model_version}</span>
              </div>
            </div>

            {expressionResult.face_detected &&
              Object.keys(expressionResult.class_probabilities).length > 0 && (
                <div className="grid sm:grid-cols-2 gap-x-6 gap-y-1.5">
                  {Object.entries(expressionResult.class_probabilities)
                    .slice(0, 4)
                    .map(([expr, prob]) => (
                      <div key={expr} className="flex items-center gap-2 text-[11px]">
                        <span className="w-16 font-medium text-[#101329]">{expr}</span>
                        <div className="flex-1 h-1.5 rounded-full bg-white overflow-hidden">
                          <div
                            className="h-full bg-[#C89BE8] rounded-full"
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

            {expressionResult.warnings.length > 0 && (
              <div className="flex items-start gap-2 rounded-xl bg-amber-50 text-amber-800 p-2.5 text-[11px]">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{expressionResult.warnings.join(' ')}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <p className="text-[11px] text-[#9292A2] max-w-xl">{expressionResult.disclaimer}</p>
              {expressionResult.suggested_mood && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedMood(expressionResult.suggested_mood!);
                    setAppliedSuggestion(true);
                    pushToast('info', `Selected suggested mood: ${expressionResult.suggested_mood}`);
                  }}
                  className="px-3.5 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer"
                >
                  Apply Suggested Vibe ({expressionResult.suggested_mood})
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      <form
        onSubmit={handleSave}
        className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-5"
      >
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {MOODS.map((m) => {
            const active = selectedMood === m;
            return (
              <button
                type="button"
                key={m}
                onClick={() => {
                  setSelectedMood(m);
                  setAppliedSuggestion(false);
                }}
                className={`p-4 rounded-2xl border text-left transition-all cursor-pointer ${
                  active
                    ? 'bg-[#101329] text-white border-[#101329]'
                    : 'bg-[#F5F4F7] text-[#101329] border-transparent hover:border-[#C89BE8]'
                }`}
              >
                <p className="font-display text-sm font-bold">{m}</p>
                <p className={`text-xs mt-1 leading-relaxed ${active ? 'text-white/70' : 'text-[#9292A2]'}`}>
                  {MOOD_DESCRIPTIONS[m]}
                </p>
              </button>
            );
          })}
        </div>

        {selectedMood === 'Custom' && (
          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">Custom Mood</label>
            <input
              type="text"
              required
              value={customMood}
              onChange={(e) => setCustomMood(e.target.value)}
              placeholder="e.g. Sharp & Understated"
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>
        )}

        <div>
          <label className="block text-xs font-medium text-[#9292A2] mb-1">
            Optional Context Note
          </label>
          <input
            type="text"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="e.g. Presenting quarterly roadmap today"
            className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
          />
        </div>

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] cursor-pointer disabled:opacity-50"
          >
            <Check className="w-4 h-4 text-[#C89BE8]" />
            {saving ? 'Saving…' : 'Save Today’s Check-In'}
          </button>
        </div>
      </form>

      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-3">
        <h3 className="font-display text-base font-bold">Recent Check-Ins</h3>
        {moodCheckins.length === 0 ? (
          <p className="text-xs text-[#9292A2]">No mood check-ins recorded yet.</p>
        ) : (
          <div className="divide-y divide-[#101329]/8">
            {moodCheckins.slice(0, 8).map((mc) => (
              <div key={mc.id} className="py-2.5 flex items-center justify-between gap-4 text-xs">
                <div>
                  <span className="font-bold text-[#101329]">{mc.mood}</span>
                  {mc.note && <span className="text-[#9292A2]"> — {mc.note}</span>}
                </div>
                <span className="text-[#9292A2] capitalize">{mc.source.replace('_', ' ')}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      <CameraStudioModal
        open={cameraOpen}
        title="Expression Check (Transient)"
        subtitle="Center your face in even lighting. Frame is discarded immediately after inference."
        defaultFacingMode="user"
        onClose={() => setCameraOpen(false)}
        onConfirmCapture={(_file, dataUrl) => {
          void runExpressionAnalysis(dataUrl);
        }}
      />
    </div>
  );
};
