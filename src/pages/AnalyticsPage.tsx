import React, { useMemo } from 'react';
import {
  Archive,
  BarChart3,
  Check,
  HeartHandshake,
  Shirt,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import { toggleDonationArchive } from '../services/bestfitStore';
import { Garment } from '../types/bestfit';

function getTimestampMs(val: unknown): number {
  if (!val) return Date.now();
  if (typeof val === 'object' && val !== null && 'toMillis' in val) {
    return (val as { toMillis: () => number }).toMillis();
  }
  if (typeof val === 'string') {
    const parsed = Date.parse(val);
    return Number.isNaN(parsed) ? Date.now() : parsed;
  }
  return Date.now();
}

export const AnalyticsPage: React.FC = () => {
  const { user, garments, outfits, wearHistory, navigate, pushToast } = useBestFit();

  const totalGarments = garments.length;
  const availableCount = garments.filter((g) => g.status === 'available').length;
  const laundryCount = garments.filter(
    (g) => g.status === 'in_wash' || g.status === 'in_cleaning'
  ).length;

  const mostWorn = useMemo(
    () => [...garments].sort((a, b) => b.wearCount - a.wearCount).slice(0, 5),
    [garments]
  );

  const unworn = useMemo(
    () => garments.filter((g) => g.wearCount === 0 && g.status !== 'archived'),
    [garments]
  );

  const leastWorn = useMemo(
    () =>
      [...garments]
        .filter((g) => g.status !== 'archived')
        .sort((a, b) => a.wearCount - b.wearCount)
        .slice(0, 5),
    [garments]
  );

  const categoryData = useMemo(() => {
    const map = new Map<string, number>();
    for (const g of garments) {
      map.set(g.category, (map.get(g.category) ?? 0) + 1);
    }
    return Array.from(map.entries())
      .map(([category, count]) => ({ category, count }))
      .sort((a, b) => b.count - a.count);
  }, [garments]);

  const colorData = useMemo(() => {
    const map = new Map<string, { color: string; hex: string; count: number }>();
    for (const g of garments) {
      const key = g.primaryColor;
      const existing = map.get(key);
      if (existing) existing.count++;
      else map.set(key, { color: key, hex: g.primaryColorHex, count: 1 });
    }
    return Array.from(map.values()).sort((a, b) => b.count - a.count);
  }, [garments]);

  const monthlyWearData = useMemo(() => {
    const map = new Map<string, number>();
    for (const w of wearHistory) {
      const month = w.wornDate.slice(0, 7);
      map.set(month, (map.get(month) ?? 0) + 1);
    }
    return Array.from(map.entries())
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([month, wears]) => ({ month, wears }));
  }, [wearHistory]);

  const acceptanceMetrics = useMemo(() => {
    const decided = outfits.filter((o) => o.status !== 'recommended');
    const accepted = outfits.filter(
      (o) => o.status === 'selected' || o.status === 'saved'
    ).length;
    const rejected = outfits.filter((o) => o.status === 'rejected').length;
    const rate = decided.length > 0 ? Math.round((accepted / decided.length) * 100) : 0;
    return { total: outfits.length, accepted, rejected, rate };
  }, [outfits]);

  // Decluttering insights: untouched >= 180 days (6 months)
  const declutterCandidates = useMemo(() => {
    const sixMonthsMs = 180 * 24 * 60 * 60 * 1000;
    const now = Date.now();
    return garments.filter((g) => {
      if (g.status === 'archived') return false;
      const refMs = g.lastWornAt ? Date.parse(g.lastWornAt) : getTimestampMs(g.createdAt);
      return !Number.isNaN(refMs) && now - refMs >= sixMonthsMs;
    });
  }, [garments]);

  const handleDeclutterAction = async (
    g: Garment,
    action: 'keep' | 'archive' | 'donate'
  ) => {
    if (!user) return;
    try {
      if (action === 'archive') {
        await toggleDonationArchive(user.uid, g, { status: 'archived' });
        pushToast('info', `Archived "${g.name}".`);
      } else if (action === 'donate') {
        await toggleDonationArchive(user.uid, g, {
          donationFlag: true,
          status: 'archived',
        });
        pushToast('success', `Marked "${g.name}" for donation and archived it.`);
      } else {
        await toggleDonationArchive(user.uid, g, { donationFlag: false });
        pushToast('success', `Kept "${g.name}" active in your wardrobe.`);
      }
    } catch {
      pushToast('error', 'Failed to update declutter decision.');
    }
  };

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 sm:gap-4">
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">Total Garments</p>
          <p className="font-mono-num text-2xl font-bold mt-1">{totalGarments}</p>
        </div>
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">Available</p>
          <p className="font-mono-num text-2xl font-bold mt-1">{availableCount}</p>
        </div>
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">In Laundry</p>
          <p className="font-mono-num text-2xl font-bold mt-1">{laundryCount}</p>
        </div>
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">Confirmed Wears</p>
          <p className="font-mono-num text-2xl font-bold mt-1">{wearHistory.length}</p>
        </div>
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8 col-span-2 lg:col-span-1">
          <p className="text-xs text-[#9292A2]">Outfit Acceptance</p>
          <p className="font-mono-num text-2xl font-bold mt-1">{acceptanceMetrics.rate}%</p>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-base font-bold flex items-center gap-2">
              <BarChart3 className="w-4 h-4" />
              Category Distribution
            </h3>
            <span className="text-xs text-[#9292A2] font-mono-num">
              {categoryData.length} categories
            </span>
          </div>

          {categoryData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-[#9292A2] bg-[#F5F4F7] rounded-2xl">
              Add garments to see category distribution.
            </div>
          ) : (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={categoryData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E4EA" vertical={false} />
                  <XAxis dataKey="category" tick={{ fontSize: 11, fill: '#9292A2' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#9292A2' }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#101329" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-base font-bold flex items-center gap-2">
              <TrendingUp className="w-4 h-4" />
              Monthly Wear Frequency
            </h3>
            <span className="text-xs text-[#9292A2] font-mono-num">
              {wearHistory.length} total logs
            </span>
          </div>

          {monthlyWearData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-[#9292A2] bg-[#F5F4F7] rounded-2xl">
              Confirm wearing outfits to chart monthly frequency.
            </div>
          ) : (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={monthlyWearData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E4EA" vertical={false} />
                  <XAxis dataKey="month" tick={{ fontSize: 11, fill: '#9292A2' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#9292A2' }} />
                  <Tooltip />
                  <Bar dataKey="wears" fill="#C89BE8" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Most-Worn, Least-Worn & Color Palette */}
      <div className="grid lg:grid-cols-3 gap-6">
        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
          <h3 className="font-display text-base font-bold">Most-Worn Staples</h3>
          {mostWorn.length === 0 ? (
            <p className="text-xs text-[#9292A2]">No garments yet.</p>
          ) : (
            <div className="space-y-3">
              {mostWorn.map((g) => (
                <button
                  key={g.id}
                  onClick={() => navigate(`/wardrobe/${g.id}`)}
                  className="w-full flex items-center justify-between gap-3 text-left hover:bg-[#F5F4F7] p-2 rounded-xl cursor-pointer"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-10 h-10 rounded-xl bg-[#F5F4F7] overflow-hidden shrink-0">
                      <GarmentPhoto
                        garmentId={g.id}
                        imageRef={g.imageRef}
                        name={g.name}
                        primaryColorHex={g.primaryColorHex}
                      />
                    </div>
                    <div className="min-w-0">
                      <p className="text-xs font-bold truncate">{g.name}</p>
                      <p className="text-[11px] text-[#9292A2]">{g.category}</p>
                    </div>
                  </div>
                  <span className="font-mono-num text-xs font-bold text-[#101329]">
                    {g.wearCount}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-base font-bold">Least-Worn / Unworn</h3>
            <span className="text-xs text-[#9292A2] font-mono-num">{unworn.length} unworn</span>
          </div>
          {leastWorn.length === 0 ? (
            <p className="text-xs text-[#9292A2]">No active garments yet.</p>
          ) : (
            <div className="space-y-3">
              {leastWorn.map((g) => (
                <button
                  key={g.id}
                  onClick={() => navigate(`/wardrobe/${g.id}`)}
                  className="w-full flex items-center justify-between gap-3 text-left hover:bg-[#F5F4F7] p-2 rounded-xl cursor-pointer"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-10 h-10 rounded-xl bg-[#F5F4F7] overflow-hidden shrink-0">
                      <GarmentPhoto
                        garmentId={g.id}
                        imageRef={g.imageRef}
                        name={g.name}
                        primaryColorHex={g.primaryColorHex}
                      />
                    </div>
                    <div className="min-w-0">
                      <p className="text-xs font-bold truncate">{g.name}</p>
                      <p className="text-[11px] text-[#9292A2]">{g.category}</p>
                    </div>
                  </div>
                  <span className="font-mono-num text-xs text-[#9292A2]">{g.wearCount}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
          <h3 className="font-display text-base font-bold">Color Distribution</h3>
          {colorData.length === 0 ? (
            <p className="text-xs text-[#9292A2]">No color data yet.</p>
          ) : (
            <div className="space-y-2.5">
              {colorData.slice(0, 7).map((c) => (
                <div key={c.color} className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2.5">
                    <span
                      className="w-3.5 h-3.5 rounded-full border border-[#101329]/15"
                      style={{ backgroundColor: c.hex }}
                    />
                    <span className="font-medium text-[#101329]">{c.color}</span>
                  </div>
                  <span className="font-mono-num text-[#9292A2]">{c.count}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Decluttering Insights (Untouched >= 6 Months) */}
      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="font-display text-lg font-bold">
              Decluttering Insights (Untouched 6+ Months)
            </h3>
            <p className="text-xs text-[#9292A2]">
              Real calculation of active garments not worn in the past 180 days. Keep, archive, or
              flag for donation.
            </p>
          </div>
          <span className="font-mono-num text-xs font-semibold text-[#101329]">
            {declutterCandidates.length} candidate(s)
          </span>
        </div>

        {declutterCandidates.length === 0 ? (
          <div className="p-6 rounded-2xl bg-[#F5F4F7] text-center space-y-1">
            <Shirt className="w-5 h-5 text-[#9292A2] mx-auto" />
            <p className="text-xs font-medium text-[#101329]">
              No garments untouched for 6+ months right now.
            </p>
          </div>
        ) : (
          <div className="divide-y divide-[#101329]/8">
            {declutterCandidates.map((g) => (
              <div
                key={g.id}
                className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
              >
                <div className="flex items-center gap-3">
                  <div className="w-12 h-12 rounded-xl bg-[#F5F4F7] overflow-hidden shrink-0">
                    <GarmentPhoto
                      garmentId={g.id}
                      imageRef={g.imageRef}
                      name={g.name}
                      primaryColorHex={g.primaryColorHex}
                    />
                  </div>
                  <div>
                    <p className="text-sm font-bold">{g.name}</p>
                    <p className="text-xs text-[#9292A2]">
                      Last worn: {g.lastWornAt || 'Never'} · {g.wearCount} total wears
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    onClick={() => handleDeclutterAction(g, 'keep')}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#F5F4F7] text-xs font-semibold cursor-pointer"
                  >
                    <Check className="w-3.5 h-3.5" />
                    Keep
                  </button>
                  <button
                    onClick={() => handleDeclutterAction(g, 'archive')}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#F5F4F7] text-xs font-semibold cursor-pointer"
                  >
                    <Archive className="w-3.5 h-3.5" />
                    Archive
                  </button>
                  <button
                    onClick={() => handleDeclutterAction(g, 'donate')}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
                  >
                    <HeartHandshake className="w-3.5 h-3.5 text-[#C89BE8]" />
                    Donate
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
