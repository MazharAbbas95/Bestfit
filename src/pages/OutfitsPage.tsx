import React, { useMemo, useState } from 'react';
import { ArrowLeft, Check, Layers, Shuffle, Sparkles, Star } from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import { swapOutfitGarment } from '../lib/colorHarmony';
import {
  confirmOutfitWornToday,
  persistSwappedOutfit,
  rateAndFeedbackOutfit,
  updateOutfitStatus,
} from '../services/bestfitStore';
import { Outfit } from '../types/bestfit';

export const OutfitsPage: React.FC = () => {
  const { outfits, navigate } = useBestFit();
  const [filter, setFilter] = useState<'all' | 'selected' | 'saved' | 'recommended' | 'rejected'>('all');

  const filtered = useMemo(() => {
    if (filter === 'all') return outfits;
    return outfits.filter((o) => o.status === filter);
  }, [outfits, filter]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1 p-1 bg-white rounded-xl border border-[#101329]/8 overflow-x-auto">
          {(['all', 'selected', 'saved', 'recommended', 'rejected'] as const).map((st) => (
            <button
              key={st}
              onClick={() => setFilter(st)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize whitespace-nowrap cursor-pointer ${
                filter === st ? 'bg-[#101329] text-white' : 'text-[#9292A2] hover:text-[#101329]'
              }`}
            >
              {st}
            </button>
          ))}
        </div>

        <button
          onClick={() => navigate('/style-assistant')}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
        >
          <Sparkles className="w-4 h-4 text-[#C89BE8]" />
          New Recommendation
        </button>
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white rounded-3xl p-12 border border-[#101329]/8 text-center space-y-3">
          <Layers className="w-8 h-8 text-[#9292A2] mx-auto" />
          <h3 className="font-display text-lg font-bold">No outfits in this view</h3>
          <p className="text-sm text-[#9292A2]">
            Visit the Style Assistant to generate combinations from your available wardrobe.
          </p>
          <button
            onClick={() => navigate('/style-assistant')}
            className="px-5 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
          >
            Open Style Assistant
          </button>
        </div>
      ) : (
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
          {filtered.map((o) => (
            <button
              key={o.id}
              onClick={() => navigate(`/outfits/${o.id}`)}
              className="bg-white rounded-3xl p-5 border border-[#101329]/8 hover:border-[#C89BE8] transition-all text-left space-y-4 cursor-pointer"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="text-xs text-[#9292A2] capitalize">
                    {o.occasion} · {o.status}
                  </p>
                  <h3 className="font-display text-base font-bold text-[#101329]">{o.title}</h3>
                </div>
                <span className="font-mono-num text-sm font-bold text-[#101329]">
                  {o.score}/100
                </span>
              </div>

              <div className="grid grid-cols-4 gap-2">
                {o.itemsSnapshot.map((item) => (
                  <div
                    key={item.garmentId}
                    className="aspect-square rounded-xl bg-[#F5F4F7] overflow-hidden p-1"
                  >
                    <GarmentPhoto
                      garmentId={item.garmentId}
                      imageRef={item.imageRef}
                      name={item.name}
                      primaryColorHex={item.primaryColorHex}
                    />
                  </div>
                ))}
              </div>

              <p className="text-xs text-[#9292A2] line-clamp-2">{o.stylingExplanation}</p>
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

export const OutfitDetailPage: React.FC<{ outfitId: string }> = ({ outfitId }) => {
  const {
    user,
    profile,
    garments,
    outfits,
    weather,
    weatherIndependent,
    navigate,
    pushToast,
  } = useBestFit();

  const outfit: Outfit | undefined = outfits.find((o) => o.id === outfitId);
  const [confirming, setConfirming] = useState(false);
  const [note, setNote] = useState('');

  if (!outfit) {
    return (
      <div className="bg-white rounded-3xl p-10 border border-[#101329]/8 text-center space-y-3">
        <p className="text-sm text-[#9292A2]">Outfit not found.</p>
        <button
          onClick={() => navigate('/outfits')}
          className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
        >
          Back to Outfits
        </button>
      </div>
    );
  }

  const todayStr = new Date().toISOString().slice(0, 10);
  const confirmedToday = outfit.wornConfirmedDates.includes(todayStr);

  const handleConfirmWorn = async () => {
    if (!user) return;
    setConfirming(true);
    try {
      const res = await confirmOutfitWornToday(user.uid, outfit, garments, todayStr, profile);
      if (res.alreadyConfirmed) {
        pushToast('info', 'Already confirmed as worn today.');
      } else {
        const msg =
          res.movedToWashNames.length > 0
            ? `Confirmed worn today. Moved ${res.movedToWashNames.join(', ')} to In-Wash.`
            : 'Confirmed worn today. Wear counts updated.';
        pushToast('success', msg);
      }
    } catch {
      pushToast('error', 'Failed to confirm wear.');
    } finally {
      setConfirming(false);
    }
  };

  const handleSwap = async (
    role: 'top' | 'bottom' | 'outerwear' | 'shoes' | 'dress' | 'accessory'
  ) => {
    if (!user) return;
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
    await persistSwappedOutfit(user.uid, swapped.updatedOutfit);
    pushToast('success', `Swapped ${role} to ${swapped.swappedName}.`);
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <button
          onClick={() => navigate('/outfits')}
          className="inline-flex items-center gap-2 text-sm font-medium text-[#9292A2] hover:text-[#101329] cursor-pointer"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Outfits
        </button>

        <div className="flex items-center gap-2">
          <button
            disabled={confirming || confirmedToday}
            onClick={handleConfirmWorn}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold disabled:opacity-50 cursor-pointer"
          >
            <Check className="w-4 h-4 text-[#C89BE8]" />
            {confirmedToday ? `Confirmed Worn (${todayStr})` : 'Confirm Worn Today'}
          </button>
        </div>
      </div>

      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <p className="text-xs text-[#9292A2]">
              {outfit.occasion} · {outfit.dressCode} · Mood: {outfit.mood} · {outfit.weatherSummary}
            </p>
            <h2 className="font-display text-2xl font-bold mt-1">{outfit.title}</h2>
          </div>
          <div className="font-mono-num text-3xl font-bold text-[#101329]">
            {outfit.score}
            <span className="text-sm font-normal text-[#9292A2]">/100</span>
          </div>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {outfit.itemsSnapshot.map((item) => {
            const liveItem = garments.find((g) => g.id === item.garmentId);
            return (
              <div key={item.garmentId} className="rounded-2xl bg-[#F5F4F7] p-3.5 space-y-2.5">
                <button
                  onClick={() => navigate(`/wardrobe/${item.garmentId}`)}
                  className="aspect-square w-full rounded-xl bg-white overflow-hidden cursor-pointer"
                >
                  <GarmentPhoto
                    garmentId={item.garmentId}
                    imageRef={item.imageRef}
                    name={item.name}
                    primaryColorHex={item.primaryColorHex}
                  />
                </button>
                <div>
                  <p className="text-sm font-bold text-[#101329] truncate">{item.name}</p>
                  <p className="text-xs text-[#9292A2]">
                    {item.category} · {liveItem ? liveItem.status.replace('_', ' ') : 'Removed'}
                  </p>
                </div>
                {item.role !== 'accessory' && (
                  <button
                    onClick={() => handleSwap(item.role)}
                    className="w-full py-2 rounded-xl bg-white text-xs font-semibold text-[#101329] hover:bg-[#E5D5F0]/50 inline-flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Shuffle className="w-3.5 h-3.5" />
                    Swap {item.role}
                  </button>
                )}
              </div>
            );
          })}
        </div>

        <div className="grid md:grid-cols-2 gap-6 pt-4 border-t border-[#101329]/8">
          <div className="space-y-2 text-sm text-[#9292A2]">
            <p>
              <strong className="text-[#101329]">Color Harmony ({outfit.colorHarmonyType}):</strong>{' '}
              {outfit.colorHarmonyExplanation}
            </p>
            <p>
              <strong className="text-[#101329]">Weather Fit:</strong> {outfit.weatherExplanation}
            </p>
            <p>
              <strong className="text-[#101329]">Styling Notes:</strong> {outfit.stylingExplanation}
            </p>
          </div>

          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <span className="text-xs font-medium text-[#9292A2]">Rating:</span>
              {[1, 2, 3, 4, 5].map((s) => (
                <button
                  key={s}
                  onClick={() =>
                    user && rateAndFeedbackOutfit(user.uid, outfit, s, note || outfit.feedbackNote, profile)
                  }
                  className="cursor-pointer"
                >
                  <Star
                    className={`w-4 h-4 ${
                      s <= outfit.rating ? 'fill-[#C89BE8] text-[#C89BE8]' : 'text-[#9292A2]/40'
                    }`}
                  />
                </button>
              ))}
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={note || outfit.feedbackNote}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Save feedback note…"
                className="flex-1 rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs"
              />
              <button
                onClick={() =>
                  user &&
                  rateAndFeedbackOutfit(
                    user.uid,
                    outfit,
                    outfit.rating || 4,
                    note || outfit.feedbackNote,
                    profile
                  ).then(() => pushToast('success', 'Feedback saved.'))
                }
                className="px-4 py-2 rounded-xl bg-[#F5F4F7] text-xs font-semibold cursor-pointer"
              >
                Save Note
              </button>
            </div>
            <div className="flex gap-2">
              {(['selected', 'saved', 'rejected'] as const).map((st) => (
                <button
                  key={st}
                  onClick={() => user && updateOutfitStatus(user.uid, outfit, st, profile)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-semibold capitalize cursor-pointer ${
                    outfit.status === st ? 'bg-[#101329] text-white' : 'bg-[#F5F4F7] text-[#9292A2]'
                  }`}
                >
                  {st}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
