import React, { useMemo, useState } from 'react';
import {
  Check,
  CheckSquare,
  History,
  SlidersHorizontal,
  Sparkles,
  Square,
  WashingMachine,
} from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import {
  batchUpdateLaundry,
  updateGarmentStatus,
  updateUserProfile,
} from '../services/bestfitStore';
import {
  DEFAULT_WASH_RULES,
  GARMENT_CATEGORIES,
  Garment,
  GarmentStatus,
  resolveCategoryWashThreshold,
} from '../types/bestfit';

const STATUS_LABEL: Record<GarmentStatus, string> = {
  available: 'Available',
  in_wash: 'In-Wash',
  in_cleaning: 'In-Cleaning',
  archived: 'Archived',
};

export const LaundryPage: React.FC = () => {
  const {
    user,
    profile,
    garments,
    statusHistory,
    laundryBatches,
    pushToast,
    navigate,
  } = useBestFit();

  const [tab, setTab] = useState<'unavailable' | 'available' | 'all'>('unavailable');
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [showRules, setShowRules] = useState(false);
  const [washRules, setWashRules] = useState<Record<string, number>>(
    () => profile?.washRules ?? { ...DEFAULT_WASH_RULES }
  );

  const unavailableItems = useMemo(
    () => garments.filter((g) => g.status === 'in_wash' || g.status === 'in_cleaning'),
    [garments]
  );

  const displayedItems = useMemo(() => {
    if (tab === 'unavailable') return unavailableItems;
    if (tab === 'available') return garments.filter((g) => g.status === 'available');
    return garments;
  }, [garments, unavailableItems, tab]);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const toggleSelectAll = () => {
    if (selectedIds.length === displayedItems.length) {
      setSelectedIds([]);
    } else {
      setSelectedIds(displayedItems.map((g) => g.id));
    }
  };

  const runBatch = async (
    action: 'mark_washed' | 'move_to_wash' | 'move_to_cleaning' | 'return_available'
  ) => {
    if (!user || selectedIds.length === 0) return;
    const targets = garments.filter((g) => selectedIds.includes(g.id));
    if (targets.length === 0) return;

    setBusy(true);
    try {
      await batchUpdateLaundry(user.uid, targets, action);
      setSelectedIds([]);
      const label =
        action === 'mark_washed'
          ? 'marked washed and returned to Available'
          : action === 'return_available'
          ? 'returned to Available'
          : action === 'move_to_wash'
          ? 'moved to In-Wash'
          : 'moved to In-Cleaning';
      pushToast('success', `${targets.length} garment(s) ${label}.`);
    } catch {
      pushToast('error', 'Batch laundry update failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleSingleStatus = async (g: Garment, status: GarmentStatus) => {
    if (!user) return;
    try {
      await updateGarmentStatus(user.uid, g, status, 'Updated on Laundry board');
      pushToast('success', `${g.name} → ${STATUS_LABEL[status]}`);
    } catch {
      pushToast('error', 'Failed to update garment status.');
    }
  };

  const handleSaveRules = async () => {
    if (!user) return;
    try {
      await updateUserProfile(user.uid, { washRules });
      setShowRules(false);
      pushToast('success', 'Category wash thresholds saved.');
    } catch {
      pushToast('error', 'Failed to save wash thresholds.');
    }
  };

  const inWashCount = garments.filter((g) => g.status === 'in_wash').length;
  const inCleaningCount = garments.filter((g) => g.status === 'in_cleaning').length;
  const availableCount = garments.filter((g) => g.status === 'available').length;

  return (
    <div className="space-y-6">
      {/* Counters & Wash Rules Button */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">Available to Wear</p>
          <p className="font-mono-num text-2xl font-bold text-[#101329] mt-1">{availableCount}</p>
        </div>
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">In-Wash</p>
          <p className="font-mono-num text-2xl font-bold text-[#101329] mt-1">{inWashCount}</p>
        </div>
        <div className="bg-white rounded-2xl p-4 border border-[#101329]/8">
          <p className="text-xs text-[#9292A2]">In-Cleaning</p>
          <p className="font-mono-num text-2xl font-bold text-[#101329] mt-1">
            {inCleaningCount}
          </p>
        </div>
        <button
          onClick={() => {
            setWashRules(profile?.washRules ?? { ...DEFAULT_WASH_RULES });
            setShowRules((v) => !v);
          }}
          className="bg-[#101329] text-white rounded-2xl p-4 text-left hover:bg-[#171A32] transition-colors flex flex-col justify-between cursor-pointer"
        >
          <span className="text-xs text-[#C89BE8] inline-flex items-center gap-1.5 font-medium">
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Wash Frequency Rules
          </span>
          <span className="text-sm font-semibold mt-1">Configure Auto-Wash →</span>
        </button>
      </div>

      {/* Configurable Wash-After-Wear Rules */}
      {showRules && (
        <div className="bg-white rounded-3xl p-6 border border-[#C89BE8] space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-base font-bold">
                Repeated-Wear Wash Rules by Category
              </h3>
              <p className="text-xs text-[#9292A2]">
                Choose how many confirmed wears move each category into In-Wash (e.g., 1 for
                shirts, 4 for jeans, 6 for jackets). Set to 0 for non-washable items like Shoes and
                Accessories (watches, belts, bags).
              </p>
            </div>
            <button
              onClick={handleSaveRules}
              className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
            >
              Save Rules
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
            {GARMENT_CATEGORIES.map((cat) => (
              <div key={cat} className="rounded-xl bg-[#F5F4F7] p-3 flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-[#101329] truncate">{cat}</span>
                <input
                  type="number"
                  min={0}
                  max={50}
                  value={resolveCategoryWashThreshold(cat, washRules)}
                  onChange={(e) =>
                    setWashRules((prev) => ({
                      ...prev,
                      [cat]: Math.max(0, Number(e.target.value) || 0),
                    }))
                  }
                  aria-label={`Wears before wash for ${cat}`}
                  className="w-14 rounded-lg bg-white px-2 py-1 text-xs font-mono-num text-center border border-[#101329]/10"
                />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Batch Toolbar & View Tabs */}
      <div className="bg-white rounded-3xl p-4 sm:p-5 border border-[#101329]/8 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#F5F4F7] rounded-xl w-fit">
            {[
              { id: 'unavailable', label: `Laundry Queue (${unavailableItems.length})` },
              { id: 'available', label: `Available (${availableCount})` },
              { id: 'all', label: `All (${garments.length})` },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => {
                  setTab(t.id as typeof tab);
                  setSelectedIds([]);
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap cursor-pointer ${
                  tab === t.id ? 'bg-[#101329] text-white' : 'text-[#9292A2] hover:text-[#101329]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={toggleSelectAll}
              disabled={displayedItems.length === 0}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#F5F4F7] text-xs font-semibold text-[#101329] hover:bg-[#E5D5F0]/40 disabled:opacity-50 cursor-pointer"
            >
              {selectedIds.length > 0 && selectedIds.length === displayedItems.length ? (
                <CheckSquare className="w-4 h-4" />
              ) : (
                <Square className="w-4 h-4" />
              )}
              <span>
                {selectedIds.length > 0 ? `${selectedIds.length} Selected` : 'Select All'}
              </span>
            </button>

            {selectedIds.length > 0 && (
              <>
                <button
                  disabled={busy}
                  onClick={() => runBatch('mark_washed')}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer"
                >
                  <Sparkles className="w-3.5 h-3.5 text-[#C89BE8]" />
                  Mark Batch Washed
                </button>
                <button
                  disabled={busy}
                  onClick={() => runBatch('move_to_wash')}
                  className="px-3.5 py-2 rounded-xl bg-[#E5D5F0] text-[#101329] text-xs font-semibold hover:bg-[#C89BE8] cursor-pointer"
                >
                  Move to In-Wash
                </button>
                <button
                  disabled={busy}
                  onClick={() => runBatch('move_to_cleaning')}
                  className="px-3.5 py-2 rounded-xl bg-[#F5F4F7] text-[#101329] text-xs font-semibold hover:bg-[#E5D5F0]/40 cursor-pointer"
                >
                  In-Cleaning
                </button>
              </>
            )}
          </div>
        </div>

        {/* Garment List */}
        {displayedItems.length === 0 ? (
          <div className="py-12 text-center space-y-2 bg-[#F5F4F7] rounded-2xl">
            <WashingMachine className="w-7 h-7 text-[#9292A2] mx-auto" />
            <p className="text-sm font-semibold text-[#101329]">
              {tab === 'unavailable'
                ? 'All caught up — zero garments in wash or cleaning.'
                : 'No garments in this view.'}
            </p>
            <p className="text-xs text-[#9292A2]">
              Switch tabs to move items into In-Wash or wear an outfit to track automatically.
            </p>
          </div>
        ) : (
          <div className="divide-y divide-[#101329]/8">
            {displayedItems.map((g) => {
              const checked = selectedIds.includes(g.id);
              return (
                <div
                  key={g.id}
                  className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <button
                      type="button"
                      onClick={() => toggleSelect(g.id)}
                      aria-label={`Select ${g.name}`}
                      className={`w-6 h-6 rounded-lg border flex items-center justify-center shrink-0 cursor-pointer ${
                        checked
                          ? 'bg-[#101329] border-[#101329] text-[#C89BE8]'
                          : 'border-[#101329]/20 bg-white'
                      }`}
                    >
                      {checked && <Check className="w-3.5 h-3.5" />}
                    </button>

                    <button
                      onClick={() => navigate(`/wardrobe/${g.id}`)}
                      className="w-12 h-12 rounded-xl bg-[#F5F4F7] overflow-hidden shrink-0 cursor-pointer"
                    >
                      <GarmentPhoto
                        garmentId={g.id}
                        imageRef={g.imageRef}
                        name={g.name}
                        primaryColorHex={g.primaryColorHex}
                      />
                    </button>

                    <div className="min-w-0">
                      <button
                        onClick={() => navigate(`/wardrobe/${g.id}`)}
                        className="text-sm font-bold text-[#101329] hover:underline truncate block text-left cursor-pointer"
                      >
                        {g.name}
                      </button>
                      <p className="text-xs text-[#9292A2] truncate">
                        {g.category} · {STATUS_LABEL[g.status]} ·{' '}
                        <span className="font-mono-num">
                          {g.washAfterWears <= 0
                            ? 'Not washable · Spot-clean only'
                            : `${g.wearsSinceWash}/${g.washAfterWears} wears since wash`}
                        </span>
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 pl-9 sm:pl-0 shrink-0">
                    {g.status !== 'available' && (
                      <button
                        onClick={() => handleSingleStatus(g, 'available')}
                        className="px-3 py-1.5 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
                      >
                        Return Available
                      </button>
                    )}
                    {g.status !== 'in_wash' && (
                      <button
                        onClick={() => handleSingleStatus(g, 'in_wash')}
                        className="px-3 py-1.5 rounded-xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/50 text-[#101329] text-xs font-medium cursor-pointer"
                      >
                        In-Wash
                      </button>
                    )}
                    {g.status !== 'in_cleaning' && (
                      <button
                        onClick={() => handleSingleStatus(g, 'in_cleaning')}
                        className="px-3 py-1.5 rounded-xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/50 text-[#101329] text-xs font-medium cursor-pointer"
                      >
                        Dry Clean
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Laundry History & Audit Log */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-3">
          <div className="flex items-center gap-2">
            <History className="w-4 h-4 text-[#101329]" />
            <h3 className="font-display text-base font-bold">Recent Batch Operations</h3>
          </div>
          {laundryBatches.length === 0 ? (
            <p className="text-xs text-[#9292A2]">No batch laundry updates recorded yet.</p>
          ) : (
            <div className="divide-y divide-[#101329]/8">
              {laundryBatches.slice(0, 6).map((b) => (
                <div key={b.id} className="py-2.5 flex items-center justify-between text-xs">
                  <div>
                    <p className="font-semibold text-[#101329] capitalize">
                      {b.action.replaceAll('_', ' ')}
                    </p>
                    <p className="text-[#9292A2]">{b.note}</p>
                  </div>
                  <span className="font-mono-num text-[#101329] font-semibold">
                    {b.itemCount} item(s)
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-3">
          <h3 className="font-display text-base font-bold">Status Change Log</h3>
          {statusHistory.length === 0 ? (
            <p className="text-xs text-[#9292A2]">No individual transitions logged yet.</p>
          ) : (
            <div className="divide-y divide-[#101329]/8">
              {statusHistory.slice(0, 6).map((h) => (
                <div key={h.id} className="py-2.5 text-xs">
                  <p className="font-semibold text-[#101329]">
                    {h.garmentName}: {STATUS_LABEL[h.fromStatus]} → {STATUS_LABEL[h.toStatus]}
                  </p>
                  <p className="text-[#9292A2] mt-0.5">{h.note}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
