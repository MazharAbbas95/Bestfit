import React, { useState } from 'react';
import {
  ArrowRight,
  Check,
  CloudRain,
  CloudSun,
  Droplets,
  LocateFixed,
  Plus,
  RefreshCw,
  Shirt,
  Sparkles,
  Thermometer,
  WashingMachine,
  Wind,
  X,
} from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import { confirmOutfitWornToday, seedDemoWardrobe } from '../services/bestfitStore';

export const DashboardPage: React.FC = () => {
  const {
    user,
    profile,
    garments,
    outfits,
    wearHistory,
    moodCheckins,
    weather,
    weatherLoading,
    weatherError,
    weatherIndependent,
    setWeatherIndependent,
    refreshWeather,
    navigate,
    pushToast,
  } = useBestFit();

  const [cityInput, setCityInput] = useState(profile?.preferredLocation || '');
  const [seeding, setSeeding] = useState(false);
  const [confirmingWear, setConfirmingWear] = useState(false);
  const [dismissedPromptOutfitIds, setDismissedPromptOutfitIds] = useState<string[]>([]);

  const todayStr = new Date().toISOString().slice(0, 10);

  const totalCount = garments.length;
  const availableCount = garments.filter((g) => g.status === 'available').length;
  const inWashCount = garments.filter((g) => g.status === 'in_wash').length;
  const inCleaningCount = garments.filter((g) => g.status === 'in_cleaning').length;
  const archivedCount = garments.filter((g) => g.status === 'archived').length;

  const pendingConfirmOutfit = outfits.find(
    (o) =>
      o.status === 'selected' &&
      !o.wornConfirmedDates.includes(todayStr) &&
      !dismissedPromptOutfitIds.includes(o.id)
  );

  const featuredOutfit =
    outfits.find((o) => o.status === 'selected') ||
    outfits.find((o) => o.status === 'saved') ||
    outfits.find((o) => o.status === 'recommended');

  const latestMood = moodCheckins[0];

  const handleSeedDemo = async () => {
    if (!user || seeding) return;
    setSeeding(true);
    try {
      await seedDemoWardrobe(user.uid);
      pushToast('success', 'Loaded 5 sample capsule garments into your wardrobe.');
    } catch {
      pushToast('error', 'Failed to load sample garments.');
    } finally {
      setSeeding(false);
    }
  };

  const handleConfirmWorn = async (yes: boolean) => {
    if (!user || !pendingConfirmOutfit) return;
    if (!yes) {
      setDismissedPromptOutfitIds((prev) => [...prev, pendingConfirmOutfit.id]);
      pushToast('info', 'No problem — garment availability remains unchanged.');
      return;
    }

    setConfirmingWear(true);
    try {
      const res = await confirmOutfitWornToday(
        user.uid,
        pendingConfirmOutfit,
        garments,
        todayStr,
        profile
      );
      if (res.alreadyConfirmed) {
        pushToast('info', 'You already confirmed wearing this outfit today.');
      } else {
        const washNote =
          res.movedToWashNames.length > 0
            ? ` Moved ${res.movedToWashNames.join(', ')} to In-Wash.`
            : '';
        pushToast('success', `Wear history updated for today.${washNote}`);
      }
    } catch {
      pushToast('error', 'Could not record wear confirmation.');
    } finally {
      setConfirmingWear(false);
    }
  };

  // Weekly activity (last 7 days)
  const last7Days = Array.from({ length: 7 }, (_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (6 - i));
    const iso = d.toISOString().slice(0, 10);
    const label = d.toLocaleDateString(undefined, { weekday: 'short' });
    const wears = wearHistory.filter((w) => w.wornDate === iso).length;
    return { iso, label, wears };
  });

  return (
    <div className="space-y-6">
      {/* Welcome & Weather Hero Split */}
      <div className="grid lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-[#101329] text-white rounded-3xl p-6 sm:p-8 flex flex-col justify-between">
          <div className="space-y-3">
            <p className="text-xs font-medium text-[#C89BE8]">
              {new Date().toLocaleDateString(undefined, {
                weekday: 'long',
                month: 'long',
                day: 'numeric',
              })}
              {latestMood ? ` · Mood: ${latestMood.mood}` : ''}
            </p>
            <h2 className="font-display text-2xl sm:text-3xl font-bold tracking-tight [text-wrap:balance]">
              Welcome back, {profile?.displayName?.split(' ')[0] || 'there'}.
            </h2>
            <p className="text-sm text-white/75 max-w-lg leading-relaxed">
              You have <span className="font-mono-num text-white font-semibold">{availableCount}</span>{' '}
              ready-to-wear garments available today and{' '}
              <span className="font-mono-num text-[#C89BE8] font-semibold">
                {inWashCount + inCleaningCount}
              </span>{' '}
              currently in laundry care.
            </p>
          </div>

          <div className="mt-6 pt-5 border-t border-white/10 flex flex-wrap items-center gap-3">
            <button
              onClick={() => navigate('/style-assistant')}
              className="inline-flex items-center gap-2 rounded-2xl bg-[#C89BE8] text-[#101329] px-5 py-3 text-sm font-semibold hover:bg-[#E5D5F0] transition-colors cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              <span>Generate Today’s Outfit</span>
            </button>
            <button
              onClick={() => navigate('/wardrobe/add')}
              className="inline-flex items-center gap-2 rounded-2xl bg-[#171A32] border border-white/15 text-white px-4 py-3 text-sm font-medium hover:bg-white/10 transition-colors cursor-pointer"
            >
              <Plus className="w-4 h-4 text-[#C89BE8]" />
              <span>Add Clothing</span>
            </button>
            <button
              onClick={() => navigate('/mood')}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-white/75 hover:text-white px-3 py-2 cursor-pointer"
            >
              <span>Check-in Mood</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Live Weather Widget */}
        <div className="lg:col-span-5 bg-white rounded-3xl p-6 border border-[#101329]/8 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <CloudSun className="w-5 h-5 text-[#101329]" />
                <h3 className="font-display text-base font-bold">Today’s Weather</h3>
              </div>
              <button
                onClick={() => setWeatherIndependent(!weatherIndependent)}
                className={`text-xs font-medium px-2.5 py-1 rounded-lg transition-colors cursor-pointer ${
                  weatherIndependent
                    ? 'bg-[#101329] text-white'
                    : 'bg-[#F5F4F7] text-[#9292A2] hover:text-[#101329]'
                }`}
              >
                {weatherIndependent ? 'Weather-Free On' : 'Weather-Free'}
              </button>
            </div>

            {weatherError && !weatherIndependent && (
              <p className="mt-3 text-xs text-rose-600 bg-rose-50 rounded-xl px-3 py-2">
                {weatherError}
              </p>
            )}

            {weather && !weatherIndependent ? (
              <div className="mt-4 space-y-4">
                <div className="flex items-baseline justify-between">
                  <div>
                    <p className="font-mono-num text-3xl font-bold text-[#101329]">
                      {Math.round(weather.temperatureC)}°C
                    </p>
                    <p className="text-xs text-[#9292A2] mt-0.5">
                      {weather.locationName} · {weather.condition}
                    </p>
                  </div>
                  <span className="text-xs text-[#9292A2] font-mono-num">
                    Feels {Math.round(weather.feelsLikeC)}°C
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 pt-3 border-t border-[#101329]/8 text-xs">
                  <div className="flex items-center gap-1.5 text-[#9292A2]">
                    <Droplets className="w-3.5 h-3.5 text-[#101329]/70" />
                    <span className="font-mono-num text-[#101329] font-medium">
                      {weather.humidity}%
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 text-[#9292A2]">
                    <CloudRain className="w-3.5 h-3.5 text-[#101329]/70" />
                    <span className="font-mono-num text-[#101329] font-medium">
                      {weather.rainProbability}%
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 text-[#9292A2]">
                    <Wind className="w-3.5 h-3.5 text-[#101329]/70" />
                    <span className="font-mono-num text-[#101329] font-medium">
                      {weather.windKph} km/h
                    </span>
                  </div>
                </div>
              </div>
            ) : weatherIndependent ? (
              <div className="mt-5 p-4 rounded-2xl bg-[#F5F4F7] text-xs text-[#9292A2]">
                Weather-independent styling active. Recommendations ignore temperature and rain
                constraints.
              </div>
            ) : (
              <div className="mt-5 text-xs text-[#9292A2]">
                {weatherLoading ? 'Loading local forecast…' : 'Enter a city or allow GPS location.'}
              </div>
            )}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (cityInput.trim()) refreshWeather({ city: cityInput.trim() });
            }}
            className="mt-4 pt-4 border-t border-[#101329]/8 flex items-center gap-2"
          >
            <input
              type="text"
              value={cityInput}
              onChange={(e) => setCityInput(e.target.value)}
              placeholder="City (e.g. London)"
              aria-label="City for weather"
              className="flex-1 min-w-0 rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs text-[#101329] placeholder:text-[#9292A2] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
            />
            <button
              type="submit"
              disabled={weatherLoading}
              aria-label="Update city weather"
              className="p-2 rounded-xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/50 text-[#101329] cursor-pointer"
            >
              <RefreshCw className={`w-4 h-4 ${weatherLoading ? 'animate-spin' : ''}`} />
            </button>
            <button
              type="button"
              onClick={() => refreshWeather({ useGeolocation: true })}
              title="Use current GPS location"
              aria-label="Use current GPS location"
              className="p-2 rounded-xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/50 text-[#101329] cursor-pointer"
            >
              <LocateFixed className="w-4 h-4" />
            </button>
          </form>
        </div>
      </div>

      {/* End-of-Day Wear Confirmation Banner */}
      {pendingConfirmOutfit && (
        <div className="bg-white rounded-3xl p-5 sm:p-6 border border-[#C89BE8] flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="text-xs font-semibold text-[#101329]">End-of-Day Wear Check</p>
            <h3 className="font-display text-lg font-bold text-[#101329]">
              Did you wear “{pendingConfirmOutfit.title}” today?
            </h3>
            <p className="text-xs text-[#9292A2]">
              Confirming increments wear counts and moves wash-due items to In-Wash atomically.
            </p>
          </div>
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              disabled={confirmingWear}
              onClick={() => handleConfirmWorn(true)}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer disabled:opacity-50"
            >
              <Check className="w-4 h-4 text-[#C89BE8]" />
              Yes, I wore it
            </button>
            <button
              disabled={confirmingWear}
              onClick={() => handleConfirmWorn(false)}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-[#F5F4F7] text-[#101329] text-xs font-semibold hover:bg-[#E5D5F0]/40 cursor-pointer"
            >
              <X className="w-4 h-4" />
              No, I didn’t
            </button>
          </div>
        </div>
      )}

      {/* Inventory Counters Row */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 sm:gap-4">
        {[
          { label: 'Total Clothes', count: totalCount, filter: 'all' },
          { label: 'Available', count: availableCount, filter: 'available' },
          { label: 'In-Wash', count: inWashCount, filter: 'in_wash' },
          { label: 'In-Cleaning', count: inCleaningCount, filter: 'in_cleaning' },
          { label: 'Archived', count: archivedCount, filter: 'archived' },
        ].map((stat) => (
          <button
            key={stat.label}
            onClick={() =>
              navigate(stat.filter === 'in_wash' || stat.filter === 'in_cleaning' ? '/laundry' : '/wardrobe')
            }
            className="bg-white rounded-2xl p-4 border border-[#101329]/8 text-left hover:border-[#C89BE8] transition-colors cursor-pointer"
          >
            <p className="text-xs text-[#9292A2]">{stat.label}</p>
            <p className="font-mono-num text-2xl font-bold text-[#101329] mt-1">{stat.count}</p>
          </button>
        ))}
      </div>

      {/* Empty Wardrobe Onboarding / Optional Sample Seed */}
      {garments.length === 0 && (
        <div className="bg-white rounded-3xl p-8 border border-[#101329]/8 text-center space-y-4">
          <div className="w-12 h-12 rounded-2xl bg-[#E5D5F0] text-[#101329] flex items-center justify-center mx-auto">
            <Shirt className="w-6 h-6" />
          </div>
          <div className="max-w-md mx-auto space-y-2">
            <h3 className="font-display text-xl font-bold">Start building your digital closet</h3>
            <p className="text-sm text-[#9292A2]">
              Upload photos of your shirts, trousers, jackets, and shoes—or optionally load a
              5-piece starter capsule to test outfit generation right away.
            </p>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <button
              onClick={() => navigate('/wardrobe/add')}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] cursor-pointer"
            >
              <Plus className="w-4 h-4 text-[#C89BE8]" />
              Upload My First Garment
            </button>
            <button
              onClick={handleSeedDemo}
              disabled={seeding}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-[#F5F4F7] text-[#101329] text-sm font-semibold hover:bg-[#E5D5F0]/50 cursor-pointer disabled:opacity-50"
            >
              {seeding ? 'Loading Sample Capsule…' : 'Load 5-Piece Sample Capsule'}
            </button>
          </div>
        </div>
      )}

      {/* Main Content Split: Today's Outfit + Recent Wardrobe & Weekly Activity */}
      <div className="grid lg:grid-cols-12 gap-6">
        {/* Recommended / Selected Outfit Spotlight */}
        <div className="lg:col-span-7 bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-5">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h3 className="font-display text-lg font-bold">Today’s Outfit Spotlight</h3>
              <p className="text-xs text-[#9292A2] mt-0.5">
                {featuredOutfit
                  ? `${featuredOutfit.occasion} · ${featuredOutfit.colorHarmonyType} · Score ${featuredOutfit.score}/100`
                  : 'Generate context-aware combinations from your available garments'}
              </p>
            </div>
            <button
              onClick={() => navigate('/style-assistant')}
              className="text-xs font-semibold text-[#101329] hover:underline whitespace-nowrap cursor-pointer"
            >
              Open Stylist
            </button>
          </div>

          {featuredOutfit ? (
            <div className="space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {featuredOutfit.itemsSnapshot.map((item) => (
                  <button
                    key={item.garmentId}
                    onClick={() => navigate(`/wardrobe/${item.garmentId}`)}
                    className="rounded-2xl bg-[#F5F4F7] p-2.5 text-left hover:ring-2 hover:ring-[#C89BE8] transition-all cursor-pointer"
                  >
                    <div className="aspect-square rounded-xl bg-white overflow-hidden mb-2">
                      <GarmentPhoto
                        garmentId={item.garmentId}
                        imageRef={item.imageRef}
                        name={item.name}
                        primaryColorHex={item.primaryColorHex}
                      />
                    </div>
                    <p className="text-xs font-semibold text-[#101329] truncate">{item.name}</p>
                    <p className="text-[11px] text-[#9292A2] truncate">{item.category}</p>
                  </button>
                ))}
              </div>
              <p className="text-xs text-[#9292A2] leading-relaxed">
                {featuredOutfit.stylingExplanation}
              </p>
              <div className="flex items-center justify-between pt-2 border-t border-[#101329]/8">
                <button
                  onClick={() => navigate(`/outfits/${featuredOutfit.id}`)}
                  className="text-xs font-semibold text-[#101329] hover:underline cursor-pointer"
                >
                  Inspect Full Breakdown
                </button>
                <button
                  onClick={() => navigate('/outfits')}
                  className="text-xs text-[#9292A2] hover:text-[#101329] cursor-pointer"
                >
                  All Saved Outfits ({outfits.length})
                </button>
              </div>
            </div>
          ) : (
            <div className="py-10 text-center space-y-3 bg-[#F5F4F7] rounded-2xl">
              <Thermometer className="w-6 h-6 text-[#9292A2] mx-auto" />
              <p className="text-sm text-[#9292A2]">No outfit generated yet.</p>
              <button
                onClick={() => navigate('/style-assistant')}
                className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
              >
                Launch Style Assistant
              </button>
            </div>
          )}
        </div>

        {/* Recent Additions & Weekly Wear Activity */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-base font-bold">Weekly Wear Activity</h3>
              <button
                onClick={() => navigate('/analytics')}
                className="text-xs text-[#9292A2] hover:text-[#101329] cursor-pointer"
              >
                Analytics
              </button>
            </div>
            <div className="grid grid-cols-7 gap-2 items-end h-24 pt-2">
              {last7Days.map((d) => {
                const heightPct = Math.min(100, Math.max(12, d.wears * 45));
                return (
                  <div key={d.iso} className="flex flex-col items-center gap-1.5 h-full justify-end">
                    <div
                      title={`${d.iso}: ${d.wears} confirmed outfit(s)`}
                      className={`w-full rounded-lg transition-all ${
                        d.wears > 0 ? 'bg-[#101329]' : 'bg-[#F5F4F7]'
                      }`}
                      style={{ height: `${heightPct}%` }}
                    />
                    <span className="text-[11px] text-[#9292A2]">{d.label}</span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-base font-bold">Recent Additions</h3>
              <button
                onClick={() => navigate('/wardrobe')}
                className="text-xs font-semibold text-[#101329] hover:underline cursor-pointer"
              >
                View All
              </button>
            </div>

            {garments.length === 0 ? (
              <p className="text-xs text-[#9292A2]">No garments added yet.</p>
            ) : (
              <div className="space-y-2.5">
                {garments.slice(0, 4).map((g) => (
                  <button
                    key={g.id}
                    onClick={() => navigate(`/wardrobe/${g.id}`)}
                    className="w-full flex items-center gap-3 p-2 rounded-2xl hover:bg-[#F5F4F7] transition-colors text-left cursor-pointer"
                  >
                    <div className="w-11 h-11 rounded-xl bg-[#F5F4F7] overflow-hidden shrink-0">
                      <GarmentPhoto
                        garmentId={g.id}
                        imageRef={g.imageRef}
                        name={g.name}
                        primaryColorHex={g.primaryColorHex}
                      />
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-semibold text-[#101329] truncate">{g.name}</p>
                      <p className="text-xs text-[#9292A2] truncate">
                        {g.category} · {g.primaryColor} · {g.status.replace('_', ' ')}
                      </p>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="bg-white rounded-3xl p-5 border border-[#101329]/8 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <WashingMachine className="w-5 h-5 text-[#101329]" />
              <div>
                <p className="text-sm font-bold">Laundry Queue</p>
                <p className="text-xs text-[#9292A2]">
                  {inWashCount + inCleaningCount} item(s) awaiting wash
                </p>
              </div>
            </div>
            <button
              onClick={() => navigate('/laundry')}
              className="px-3.5 py-2 rounded-xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/40 text-xs font-semibold cursor-pointer"
            >
              Manage
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
