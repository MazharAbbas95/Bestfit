import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  Bookmark,
  Check,
  CloudSun,
  RefreshCw,
  Shuffle,
  Sparkles,
  Star,
  ThumbsDown,
} from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import {
  toSnapshot,
  swapOutfitGarment,
} from '../lib/colorHarmony';
import { FirestoreOperationError } from '../lib/firebase';
import { generateOutfitRecommendationsApi } from '../services/apiClient';
import {
  persistSwappedOutfit,
  rateAndFeedbackOutfit,
  saveGeneratedOutfits,
  updateOutfitStatus,
} from '../services/bestfitStore';
import {
  FORMALITY_LEVELS,
  FormalityLevel,
  MOODS,
  OCCASIONS,
  Outfit,
} from '../types/bestfit';

function summarizeLearnedPreferences(weights?: Record<string, number>): string[] {
  return Object.entries(weights ?? {})
    .filter(([preference, weight]) => preference.trim() && Number.isFinite(weight) && weight !== 0)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 8)
    .map(([preference, weight]) => `${preference}: ${weight.toFixed(1)}`);
}

export const StyleAssistantPage: React.FC = () => {
  const {
    user,
    profile,
    garments,
    weather,
    weatherIndependent,
    setWeatherIndependent,
    moodCheckins,
    navigate,
    pushToast,
  } = useBestFit();

  const [occasion, setOccasion] = useState<string>('Job Interview');
  const [customOccasion, setCustomOccasion] = useState('');
  const [dressCode, setDressCode] = useState<FormalityLevel>('Business');
  const [mood, setMood] = useState<string>(moodCheckins[0]?.mood || 'Confident & Bold');
  useEffect(() => {
    if (moodCheckins[0]?.mood && MOODS.includes(moodCheckins[0].mood as (typeof MOODS)[number])) {
      setMood(moodCheckins[0].mood);
    }
  }, [moodCheckins]);
  const [colorPreference, setColorPreference] = useState('');
  const [generating, setGenerating] = useState(false);
  const [results, setResults] = useState<Outfit[]>([]);
  const [resultsPersisted, setResultsPersisted] = useState(true);
  const [missingNotice, setMissingNotice] = useState<string | null>(null);
  const [excludedSignatures, setExcludedSignatures] = useState<string[]>([]);
  const [feedbackDrafts, setFeedbackDrafts] = useState<Record<string, string>>({});

  const effectiveOccasion =
    occasion === 'Custom Occasion' && customOccasion.trim()
      ? customOccasion.trim()
      : occasion;

  const handleGenerate = async (regenerate = false) => {
    if (!user) return;
    setGenerating(true);
    setMissingNotice(null);

    try {
      const preferredColors = colorPreference
        .split(',')
        .map((c) => c.trim())
        .filter(Boolean);

      const exclude = regenerate
        ? Array.from(
            new Set([
              ...excludedSignatures,
              ...results.map((o) => [...o.garmentIds].sort().join('|')),
            ])
          ).slice(-30)
        : [];

      const availableGarments = garments.filter((garment) => garment.status === 'available');
      const weatherSummary =
        !weatherIndependent && weather
          ? `${weather.temperatureC}°C, ${weather.condition}`
          : 'Weather-independent';
      const generated = await generateOutfitRecommendationsApi({
        occasion: effectiveOccasion,
        dressCode,
        mood,
        weatherSummary,
        preferredColors,
        preferences: {
          stylePreferences: profile?.stylePreferences ?? [],
          preferredColors: profile?.preferredColors ?? [],
          learnedColorPreferences: summarizeLearnedPreferences(profile?.learnedColorWeights),
          learnedFormalityPreferences: summarizeLearnedPreferences(
            profile?.learnedFormalityWeights
          ),
          learnedCategoryPreferences: summarizeLearnedPreferences(
            profile?.learnedCategoryWeights
          ),
          undertone: profile?.undertone ?? 'unset',
          contrastLevel: profile?.contrastLevel ?? 'unset',
        },
        garments: availableGarments.map(
          ({
            id,
            name,
            category,
            subcategory,
            primaryColor,
            pattern,
            fabricType,
            fabricWeight,
            formality,
            seasons,
            status,
            wearCount,
          }) => ({
            id,
            name,
            category,
            subcategory,
            primaryColor,
            pattern,
            fabricType,
            fabricWeight,
            formality,
            seasons,
            status,
            wearCount,
          })
        ),
        excludeOutfitSignatures: exclude,
      });

      if (generated.recommendations.length === 0) {
        setResults([]);
        setResultsPersisted(true);
        setMissingNotice(
          generated.missingRoles.length > 0
            ? `The AI stylist could not complete an outfit. Missing: ${generated.missingRoles.join(', ')}.`
            : regenerate && exclude.length > 0
              ? 'The AI stylist could not find a different outfit. Generate again to include previous combinations.'
              : 'The AI stylist could not assemble a complete outfit from your available garments.'
        );
        return;
      }

      const availableById = new Map(availableGarments.map((garment) => [garment.id, garment]));
      const generatedRecords = generated.recommendations.map((recommendation) => {
        const selectedGarments = recommendation.garmentIds.map((id) => {
          const garment = availableById.get(id);
          if (!garment) throw new Error('The model selected a garment that is no longer available.');
          return garment;
        });
        return {
          title: recommendation.title,
          occasion: effectiveOccasion,
          dressCode,
          mood,
          garmentIds: recommendation.garmentIds,
          itemsSnapshot: selectedGarments.map(toSnapshot),
          score: recommendation.score,
          scoreBreakdown: recommendation.scoreBreakdown,
          colorHarmonyType: recommendation.colorHarmonyType,
          colorHarmonyExplanation: recommendation.colorHarmonyExplanation,
          weatherExplanation: recommendation.weatherExplanation,
          stylingExplanation: recommendation.stylingExplanation,
          weatherSummary,
          status: 'recommended' as const,
          rating: 0,
          feedbackNote: '',
          wornConfirmedDates: [],
        };
      });
      const previewOutfits: Outfit[] = generatedRecords.map((record, index) => ({
        ...record,
        id: `preview-${Date.now()}-${index}`,
        userId: user.uid,
      }));
      setResults(previewOutfits);
      setResultsPersisted(false);

      try {
        const saved = await saveGeneratedOutfits(user.uid, generatedRecords);
        setResults(saved);
        setResultsPersisted(true);
      } catch (error) {
        setResults(previewOutfits);
        pushToast(
          'error',
          error instanceof FirestoreOperationError && error.code === 'permission-denied'
            ? 'AI outfits were generated but Firestore denied saving. Deploy the latest firestore.rules and verify your account email. Actions are disabled until saved.'
            : 'AI outfits were generated but could not be saved. They are shown temporarily; actions are disabled.'
        );
      }

      setMissingNotice(null);
      if (regenerate) {
        setExcludedSignatures(exclude);
      } else {
        setExcludedSignatures([]);
      }
    } catch (error) {
      pushToast(
        'error',
        error instanceof Error ? error.message : 'Failed to generate AI outfit recommendations.'
      );
    } finally {
      setGenerating(false);
    }
  };

  const handleSwap = async (
    outfit: Outfit,
    role: 'top' | 'bottom' | 'outerwear' | 'shoes' | 'dress' | 'accessory'
  ) => {
    if (!user) return;
    if (!resultsPersisted) {
      pushToast('info', 'This preview is not saved yet, so it cannot be changed.');
      return;
    }
    const swapped = swapOutfitGarment({
      outfit,
      roleToSwap: role,
      garments,
      weather: weatherIndependent ? null : weather,
      profile,
    });
    if ('error' in swapped) {
      pushToast('info', swapped.error);
      return;
    }
    try {
      await persistSwappedOutfit(user.uid, swapped.updatedOutfit);
      setResults((prev) =>
        prev.map((o) => (o.id === outfit.id ? swapped.updatedOutfit : o))
      );
      pushToast('success', `Swapped ${role} to ${swapped.swappedName}.`);
    } catch {
      pushToast('error', 'Failed to persist swapped garment.');
    }
  };

  const handleAction = async (
    outfit: Outfit,
    status: 'selected' | 'saved' | 'rejected'
  ) => {
    if (!user) return;
    if (!resultsPersisted) {
      pushToast('info', 'This preview is not saved yet, so its status cannot be changed.');
      return;
    }
    try {
      await updateOutfitStatus(user.uid, outfit, status, profile);
      setResults((prev) => prev.map((o) => (o.id === outfit.id ? { ...o, status } : o)));
      pushToast(
        status === 'rejected' ? 'info' : 'success',
        status === 'selected'
          ? 'Outfit selected for today! Confirm wearing it at end of day.'
          : status === 'saved'
          ? 'Outfit saved to your lookbook.'
          : 'Feedback recorded — preferences updated.'
      );
    } catch {
      pushToast('error', 'Could not update outfit status.');
    }
  };

  const handleRate = async (outfit: Outfit, rating: number) => {
    if (!user) return;
    if (!resultsPersisted) {
      pushToast('info', 'This preview is not saved yet, so it cannot be rated.');
      return;
    }
    const note = feedbackDrafts[outfit.id] ?? outfit.feedbackNote;
    try {
      await rateAndFeedbackOutfit(user.uid, outfit, rating, note, profile);
      setResults((prev) =>
        prev.map((o) => (o.id === outfit.id ? { ...o, rating, feedbackNote: note } : o))
      );
      pushToast('success', `Rated ${rating}/5 — preference weights updated.`);
    } catch {
      pushToast('error', 'Failed to save rating.');
    }
  };

  const availableCount = garments.filter((g) => g.status === 'available').length;

  return (
    <div className="space-y-6">
      {/* Guided Stylist Input Console (Midnight Navy Studio Card) */}
      <div className="bg-[#101329] text-white rounded-3xl p-6 sm:p-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-2xl font-bold tracking-tight">
              AI Outfit Studio
            </h2>
            <p className="text-xs sm:text-sm text-white/70 mt-1">
              The AI stylist selects and ranks outfits from your{' '}
              <span className="font-mono-num text-[#C89BE8] font-semibold">{availableCount}</span>{' '}
              Available garments. In-Wash, In-Cleaning, and Archived items are excluded.
            </p>
          </div>
          <button
            onClick={() => setWeatherIndependent(!weatherIndependent)}
            className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              weatherIndependent
                ? 'bg-[#C89BE8] text-[#101329]'
                : 'bg-[#171A32] text-white/80 border border-white/15'
            }`}
          >
            <CloudSun className="w-4 h-4" />
            {weatherIndependent
              ? 'Weather-Independent Mode'
              : weather
              ? `${weather.locationName} · ${Math.round(weather.temperatureC)}°C`
              : 'Weather Context Active'}
          </button>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <label className="block text-xs text-white/65 mb-1.5">Occasion</label>
            <select
              value={occasion}
              onChange={(e) => setOccasion(e.target.value)}
              className="w-full rounded-xl bg-[#171A32] border border-white/12 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
            >
              {OCCASIONS.map((occ) => (
                <option key={occ} value={occ}>
                  {occ}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs text-white/65 mb-1.5">Dress Code</label>
            <select
              value={dressCode}
              onChange={(e) => setDressCode(e.target.value as FormalityLevel)}
              className="w-full rounded-xl bg-[#171A32] border border-white/12 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
            >
              {FORMALITY_LEVELS.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs text-white/65 mb-1.5">Current Mood</label>
            <select
              value={mood}
              onChange={(e) => setMood(e.target.value)}
              className="w-full rounded-xl bg-[#171A32] border border-white/12 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
            >
              {MOODS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs text-white/65 mb-1.5">
              Optional Color Focus
            </label>
            <input
              type="text"
              value={colorPreference}
              onChange={(e) => setColorPreference(e.target.value)}
              placeholder="e.g. Navy, Cream"
              className="w-full rounded-xl bg-[#171A32] border border-white/12 px-3.5 py-2.5 text-sm text-white placeholder:text-white/35 focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
            />
          </div>

          {occasion === 'Custom Occasion' && (
            <div className="sm:col-span-2 lg:col-span-4">
              <input
                type="text"
                value={customOccasion}
                onChange={(e) => setCustomOccasion(e.target.value)}
                placeholder="Describe your custom event (e.g. Gallery Opening, Tech Demo)…"
                className="w-full rounded-xl bg-[#171A32] border border-white/12 px-3.5 py-2.5 text-sm text-white placeholder:text-white/40"
              />
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
          <p className="text-xs text-white/65">
            Undertone profile:{' '}
            <span className="text-white font-medium capitalize">
              {profile?.undertone && profile.undertone !== 'unset'
                ? `${profile.undertone} (${profile.contrastLevel} contrast)`
                : 'Not configured (optional)'}
            </span>
          </p>

          <div className="flex items-center gap-2.5">
            {results.length > 0 && (
              <button
                type="button"
                disabled={generating}
                onClick={() => handleGenerate(true)}
                className="inline-flex items-center gap-2 px-4 py-3 rounded-2xl bg-[#171A32] border border-white/15 text-white text-xs font-semibold hover:bg-white/10 cursor-pointer"
              >
                <RefreshCw className={`w-4 h-4 ${generating ? 'animate-spin' : ''}`} />
                Regenerate
              </button>
            )}
            <button
              type="button"
              disabled={generating}
              onClick={() => handleGenerate(false)}
              className="inline-flex items-center gap-2 px-6 py-3 rounded-2xl bg-[#C89BE8] text-[#101329] text-sm font-bold hover:bg-[#E5D5F0] transition-colors cursor-pointer disabled:opacity-50"
            >
              <Sparkles className="w-4 h-4" />
              <span>{generating ? 'Asking AI stylist…' : 'Generate Top 3 AI Outfits'}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Missing Garment Honest Notice */}
      {missingNotice && (
        <div className="bg-white rounded-3xl p-6 border border-amber-300 space-y-4">
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h3 className="font-display text-base font-bold text-[#101329]">
                Insufficient Available Clothing
              </h3>
              <p className="text-sm text-[#9292A2] leading-relaxed">{missingNotice}</p>
            </div>
          </div>
          <div className="flex flex-wrap gap-3 pl-8">
            <button
              onClick={() => navigate('/wardrobe/add')}
              className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
            >
              Add Missing Garment
            </button>
            <button
              onClick={() => navigate('/laundry')}
              className="px-4 py-2 rounded-xl bg-[#F5F4F7] text-[#101329] text-xs font-semibold cursor-pointer"
            >
              Check Laundry Queue
            </button>
          </div>
        </div>
      )}

      {/* Top 3 Outfit Recommendation Cards */}
      {results.length > 0 && !resultsPersisted && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-2xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900"
        >
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
          <p>
            These are AI-generated previews and could not be saved to Firestore. They are temporary;
            outfit actions are disabled until saving works.
          </p>
        </div>
      )}
      {results.length > 0 && (
        <div className="grid lg:grid-cols-3 gap-6">
          {results.map((outfit) => (
            <div
              key={outfit.id}
              className="bg-white rounded-3xl p-5 border border-[#101329]/8 flex flex-col justify-between space-y-5"
            >
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs text-[#9292A2]">
                      {outfit.colorHarmonyType} · {outfit.dressCode}
                    </p>
                    <h3 className="font-display text-lg font-bold text-[#101329]">
                      {outfit.title}
                    </h3>
                  </div>
                  <div className="text-right shrink-0">
                    <span className="font-mono-num text-xl font-bold text-[#101329]">
                      {outfit.score}
                    </span>
                    <span className="text-xs text-[#9292A2]">/100</span>
                  </div>
                </div>

                {/* Garment Tiles */}
                <div className="grid grid-cols-2 gap-2.5">
                  {outfit.itemsSnapshot.map((item) => (
                    <div
                      key={item.garmentId}
                      className="rounded-2xl bg-[#F5F4F7] p-2.5 flex flex-col justify-between"
                    >
                      <button
                        onClick={() => navigate(`/wardrobe/${item.garmentId}`)}
                        className="aspect-square rounded-xl bg-white overflow-hidden mb-2 cursor-pointer"
                      >
                        <GarmentPhoto
                          garmentId={item.garmentId}
                          imageRef={item.imageRef}
                          name={item.name}
                          primaryColorHex={item.primaryColorHex}
                        />
                      </button>
                      <div>
                        <p className="text-xs font-semibold text-[#101329] truncate">{item.name}</p>
                        <p className="text-[11px] text-[#9292A2] truncate">
                          {item.category} · {item.primaryColor}
                        </p>
                      </div>
                      {item.role !== 'accessory' && (
                        <button
                          disabled={!resultsPersisted}
                          onClick={() => handleSwap(outfit, item.role)}
                          className="mt-2 w-full inline-flex items-center justify-center gap-1 py-1.5 rounded-lg bg-white text-[11px] font-semibold text-[#101329] hover:bg-[#E5D5F0]/50 transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          <Shuffle className="w-3 h-3" />
                          Swap {item.role}
                        </button>
                      )}
                    </div>
                  ))}
                </div>

                {/* Model-assigned score breakdown */}
                <div className="rounded-2xl bg-[#F5F4F7] p-3.5 space-y-2 text-xs">
                  <p className="font-semibold text-[#101329]">AI Stylist Score</p>
                  <div className="flex justify-between">
                    <span className="text-[#9292A2]">Occasion & Formality</span>
                    <span className="font-mono-num font-semibold">
                      {outfit.scoreBreakdown.occasionFormality}/30
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#9292A2]">Color Harmony</span>
                    <span className="font-mono-num font-semibold">
                      {outfit.scoreBreakdown.colorHarmony}/25
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#9292A2]">Weather Suitability</span>
                    <span className="font-mono-num font-semibold">
                      {outfit.scoreBreakdown.weatherSuitability}/20
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#9292A2]">Undertone & Mood</span>
                    <span className="font-mono-num font-semibold">
                      {outfit.scoreBreakdown.personalizationAndMood}/15
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#9292A2]">Learned History</span>
                    <span className="font-mono-num font-semibold">
                      {outfit.scoreBreakdown.preferenceHistory}/10
                    </span>
                  </div>
                </div>

                <div className="space-y-1.5 text-xs text-[#9292A2] leading-relaxed">
                  <p>
                    <strong className="text-[#101329]">Style:</strong> {outfit.stylingExplanation}
                  </p>
                  <p>
                    <strong className="text-[#101329]">Weather:</strong> {outfit.weatherExplanation}
                  </p>
                </div>
              </div>

              {/* Actions & Rating */}
              <div className="pt-4 border-t border-[#101329]/8 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1">
                    {[1, 2, 3, 4, 5].map((star) => (
                      <button
                        key={star}
                        disabled={!resultsPersisted}
                        onClick={() => handleRate(outfit, star)}
                        aria-label={`Rate ${star} stars`}
                        className="p-1 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <Star
                          className={`w-4 h-4 ${
                            star <= outfit.rating
                              ? 'fill-[#C89BE8] text-[#C89BE8]'
                              : 'text-[#9292A2]/50'
                          }`}
                        />
                      </button>
                    ))}
                  </div>
                  <span className="text-[11px] font-medium text-[#9292A2] capitalize">
                    {outfit.status}
                  </span>
                </div>

                <input
                  type="text"
                  disabled={!resultsPersisted}
                  value={feedbackDrafts[outfit.id] ?? outfit.feedbackNote}
                  onChange={(e) =>
                    setFeedbackDrafts((prev) => ({ ...prev, [outfit.id]: e.target.value }))
                  }
                  placeholder="Optional feedback note…"
                  className="w-full rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs text-[#101329] placeholder:text-[#9292A2]"
                />

                <div className="grid grid-cols-3 gap-2">
                  <button
                    disabled={!resultsPersisted}
                    onClick={() => handleAction(outfit, 'selected')}
                    className={`py-2.5 rounded-xl text-xs font-semibold flex items-center justify-center gap-1 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${
                      outfit.status === 'selected'
                        ? 'bg-[#C89BE8] text-[#101329]'
                        : 'bg-[#101329] text-white hover:bg-[#171A32]'
                    }`}
                  >
                    <Check className="w-3.5 h-3.5" />
                    Select
                  </button>
                  <button
                    disabled={!resultsPersisted}
                    onClick={() => handleAction(outfit, 'saved')}
                    className="py-2.5 rounded-xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/50 text-[#101329] text-xs font-semibold flex items-center justify-center gap-1 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Bookmark className="w-3.5 h-3.5" />
                    Save
                  </button>
                  <button
                    disabled={!resultsPersisted}
                    onClick={() => handleAction(outfit, 'rejected')}
                    className="py-2.5 rounded-xl bg-[#F5F4F7] hover:bg-rose-50 text-[#9292A2] hover:text-rose-600 text-xs font-semibold flex items-center justify-center gap-1 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <ThumbsDown className="w-3.5 h-3.5" />
                    Reject
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
