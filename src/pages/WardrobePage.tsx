import React, { useMemo, useState } from 'react';
import { LayoutGrid, List, Plus, Search, Shirt } from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { GarmentPhoto } from '../components/GarmentPhoto';
import { updateGarmentStatus } from '../services/bestfitStore';
import {
  FORMALITY_LEVELS,
  GARMENT_CATEGORIES,
  Garment,
  GarmentStatus,
  SEASONS,
} from '../types/bestfit';

const STATUS_LABELS: Record<GarmentStatus, string> = {
  available: 'Available',
  in_wash: 'In-Wash',
  in_cleaning: 'In-Cleaning',
  archived: 'Archived',
};

export const WardrobePage: React.FC = () => {
  const { user, garments, navigate, pushToast } = useBestFit();

  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid');
  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('All');
  const [statusFilter, setStatusFilter] = useState<'all' | GarmentStatus>('all');
  const [seasonFilter, setSeasonFilter] = useState('All');
  const [formalityFilter, setFormalityFilter] = useState('All');
  const [colorFilter, setColorFilter] = useState('All');

  const uniqueColors = useMemo(() => {
    const set = new Set(garments.map((g) => g.primaryColor).filter(Boolean));
    return ['All', ...Array.from(set)];
  }, [garments]);

  const categoryOptions = useMemo(() => {
    const categories = new Set<string>(GARMENT_CATEGORIES);
    garments.forEach((garment) => {
      if (garment.category.trim()) categories.add(garment.category);
    });
    return Array.from(categories);
  }, [garments]);

  const filtered = useMemo(() => {
    return garments.filter((g) => {
      if (categoryFilter !== 'All' && g.category !== categoryFilter) return false;
      if (statusFilter !== 'all' && g.status !== statusFilter) return false;
      if (formalityFilter !== 'All' && g.formality !== formalityFilter) return false;
      if (colorFilter !== 'All' && g.primaryColor !== colorFilter) return false;
      if (
        seasonFilter !== 'All' &&
        !g.seasons.includes(seasonFilter) &&
        !g.seasons.includes('All-Season')
      ) {
        return false;
      }
      if (search.trim()) {
        const q = search.toLowerCase();
        const hay = `${g.name} ${g.category} ${g.subcategory} ${g.primaryColor} ${g.fabricType}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [garments, categoryFilter, statusFilter, seasonFilter, formalityFilter, colorFilter, search]);

  const handleQuickStatus = async (e: React.MouseEvent, garment: Garment, next: GarmentStatus) => {
    e.stopPropagation();
    if (!user) return;
    try {
      await updateGarmentStatus(user.uid, garment, next, 'Updated from Wardrobe');
      pushToast('success', `${garment.name} marked ${STATUS_LABELS[next]}.`);
    } catch {
      pushToast('error', 'Failed to update garment status.');
    }
  };

  return (
    <div className="space-y-6">
      {/* Search & Controls */}
      <div className="bg-white rounded-3xl p-4 sm:p-5 border border-[#101329]/8 space-y-4">
        <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-[#9292A2] absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search garments by name, color, or fabric…"
              aria-label="Search wardrobe"
              className="w-full rounded-xl bg-[#F5F4F7] pl-10 pr-4 py-2.5 text-sm text-[#101329] placeholder:text-[#9292A2] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
            />
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <div className="flex items-center p-1 bg-[#F5F4F7] rounded-xl">
              <button
                onClick={() => setViewMode('grid')}
                aria-label="Grid view"
                className={`p-2 rounded-lg transition-colors cursor-pointer ${
                  viewMode === 'grid' ? 'bg-white text-[#101329] shadow-xs' : 'text-[#9292A2]'
                }`}
              >
                <LayoutGrid className="w-4 h-4" />
              </button>
              <button
                onClick={() => setViewMode('list')}
                aria-label="List view"
                className={`p-2 rounded-lg transition-colors cursor-pointer ${
                  viewMode === 'list' ? 'bg-white text-[#101329] shadow-xs' : 'text-[#9292A2]'
                }`}
              >
                <List className="w-4 h-4" />
              </button>
            </div>

            <button
              onClick={() => navigate('/wardrobe/add')}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#101329] text-white px-4 py-2.5 text-xs font-semibold hover:bg-[#171A32] whitespace-nowrap cursor-pointer"
            >
              <Plus className="w-4 h-4 text-[#C89BE8]" />
              <span>Add Garment</span>
            </button>
          </div>
        </div>

        {/* Interactive Filter Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-[#F5F4F7] rounded-xl overflow-x-auto max-w-full">
            {(['all', 'available', 'in_wash', 'in_cleaning', 'archived'] as const).map((st) => (
              <button
                key={st}
                onClick={() => setStatusFilter(st)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  statusFilter === st
                    ? 'bg-[#101329] text-white'
                    : 'text-[#9292A2] hover:text-[#101329]'
                }`}
              >
                {st === 'all' ? 'All States' : STATUS_LABELS[st]}
              </button>
            ))}
          </div>

          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            aria-label="Filter by category"
            className="rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs font-medium text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
          >
            <option value="All">All Categories</option>
            {categoryOptions.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <select
            value={colorFilter}
            onChange={(e) => setColorFilter(e.target.value)}
            aria-label="Filter by color"
            className="rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs font-medium text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
          >
            {uniqueColors.map((c) => (
              <option key={c} value={c}>
                {c === 'All' ? 'All Colors' : c}
              </option>
            ))}
          </select>

          <select
            value={seasonFilter}
            onChange={(e) => setSeasonFilter(e.target.value)}
            aria-label="Filter by season"
            className="rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs font-medium text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
          >
            <option value="All">All Seasons</option>
            {SEASONS.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <select
            value={formalityFilter}
            onChange={(e) => setFormalityFilter(e.target.value)}
            aria-label="Filter by formality"
            className="rounded-xl bg-[#F5F4F7] px-3 py-2 text-xs font-medium text-[#101329] focus:outline-none focus:ring-2 focus:ring-[#C89BE8]"
          >
            <option value="All">All Formality</option>
            {FORMALITY_LEVELS.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Results Count */}
      <div className="flex items-center justify-between text-xs text-[#9292A2] px-1">
        <span className="tabular-nums">
          Showing {filtered.length} of {garments.length} garments
        </span>
        {(categoryFilter !== 'All' ||
          statusFilter !== 'all' ||
          seasonFilter !== 'All' ||
          formalityFilter !== 'All' ||
          colorFilter !== 'All' ||
          search) && (
          <button
            onClick={() => {
              setCategoryFilter('All');
              setStatusFilter('all');
              setSeasonFilter('All');
              setFormalityFilter('All');
              setColorFilter('All');
              setSearch('');
            }}
            className="text-[#101329] font-medium hover:underline cursor-pointer"
          >
            Clear Filters
          </button>
        )}
      </div>

      {/* Empty State */}
      {filtered.length === 0 ? (
        <div className="bg-white rounded-3xl p-12 border border-[#101329]/8 text-center space-y-3">
          <Shirt className="w-8 h-8 text-[#9292A2] mx-auto" />
          <h3 className="font-display text-lg font-bold">
            {garments.length === 0 ? 'Your wardrobe is empty' : 'No garments match these filters'}
          </h3>
          <p className="text-sm text-[#9292A2] max-w-md mx-auto">
            {garments.length === 0
              ? 'Snap or upload your first piece of clothing to populate your Smart Collection Bank.'
              : 'Try broadening your search or resetting the active category and status filters.'}
          </p>
          <button
            onClick={() => navigate('/wardrobe/add')}
            className="mt-2 inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold cursor-pointer"
          >
            <Plus className="w-4 h-4 text-[#C89BE8]" />
            Add Garment
          </button>
        </div>
      ) : viewMode === 'grid' ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4 sm:gap-5">
          {filtered.map((g) => (
            <div
              key={g.id}
              onClick={() => navigate(`/wardrobe/${g.id}`)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') navigate(`/wardrobe/${g.id}`);
              }}
              className="group bg-white rounded-3xl p-3.5 border border-[#101329]/8 hover:border-[#C89BE8] transition-all flex flex-col cursor-pointer"
            >
              <div className="aspect-square rounded-2xl bg-[#F5F4F7] overflow-hidden mb-3 relative">
                <GarmentPhoto
                  garmentId={g.id}
                  imageRef={g.imageRef}
                  name={g.name}
                  primaryColorHex={g.primaryColorHex}
                  className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform duration-200"
                />
              </div>

              <div className="space-y-1 flex-1">
                <h3 className="font-display text-sm font-bold text-[#101329] truncate">
                  {g.name}
                </h3>
                <p className="text-xs text-[#9292A2] truncate">
                  {g.category} · {g.primaryColor} · {g.formality}
                </p>
                <p className="text-[11px] text-[#9292A2] font-mono-num">
                  {STATUS_LABELS[g.status]} · {g.wearCount} wears
                </p>
              </div>

              <div
                className="mt-3 pt-2.5 border-t border-[#101329]/6 flex items-center justify-between gap-2"
                onClick={(e) => e.stopPropagation()}
              >
                <select
                  value={g.status}
                  onChange={(e) =>
                    handleQuickStatus(
                      e as unknown as React.MouseEvent,
                      g,
                      e.target.value as GarmentStatus
                    )
                  }
                  aria-label={`Availability status for ${g.name}`}
                  className="text-[11px] font-medium text-[#101329] bg-[#F5F4F7] rounded-lg px-2 py-1 focus:outline-none cursor-pointer"
                >
                  <option value="available">Available</option>
                  <option value="in_wash">In-Wash</option>
                  <option value="in_cleaning">In-Cleaning</option>
                  <option value="archived">Archived</option>
                </select>
                <span
                  className="w-3 h-3 rounded-full border border-[#101329]/15 shrink-0"
                  style={{ backgroundColor: g.primaryColorHex }}
                  title={g.primaryColor}
                />
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="bg-white rounded-3xl border border-[#101329]/8 divide-y divide-[#101329]/8 overflow-hidden">
          {filtered.map((g) => (
            <div
              key={g.id}
              onClick={() => navigate(`/wardrobe/${g.id}`)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') navigate(`/wardrobe/${g.id}`);
              }}
              className="flex items-center justify-between gap-4 p-4 hover:bg-[#F5F4F7]/70 transition-colors cursor-pointer"
            >
              <div className="flex items-center gap-4 min-w-0">
                <div className="w-14 h-14 rounded-2xl bg-[#F5F4F7] overflow-hidden shrink-0">
                  <GarmentPhoto
                    garmentId={g.id}
                    imageRef={g.imageRef}
                    name={g.name}
                    primaryColorHex={g.primaryColorHex}
                  />
                </div>
                <div className="min-w-0">
                  <h3 className="font-display text-sm font-bold text-[#101329] truncate">
                    {g.name}
                  </h3>
                  <p className="text-xs text-[#9292A2] truncate">
                    {g.category} · {g.primaryColor} · {g.formality} · {g.seasons.join(', ')}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-4 shrink-0" onClick={(e) => e.stopPropagation()}>
                <span className="hidden sm:inline text-xs font-mono-num text-[#9292A2]">
                  {g.wearCount} wears
                </span>
                <select
                  value={g.status}
                  onChange={(e) =>
                    handleQuickStatus(
                      e as unknown as React.MouseEvent,
                      g,
                      e.target.value as GarmentStatus
                    )
                  }
                  aria-label={`Availability status for ${g.name}`}
                  className="text-xs font-medium text-[#101329] bg-[#F5F4F7] rounded-xl px-3 py-1.5 cursor-pointer"
                >
                  <option value="available">Available</option>
                  <option value="in_wash">In-Wash</option>
                  <option value="in_cleaning">In-Cleaning</option>
                  <option value="archived">Archived</option>
                </select>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
