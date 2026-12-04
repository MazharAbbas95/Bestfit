import React, { useEffect, useState } from 'react';
import { deleteUser } from 'firebase/auth';
import { Activity, Check, LogOut, RotateCcw, ShieldAlert, Sparkles, Trash2 } from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import {
  deleteAllUserData,
  resetLearnedPreferences,
  updateUserProfile,
} from '../services/bestfitStore';

const STYLE_OPTIONS = [
  'Minimalist',
  'Smart Casual',
  'Classic Tailored',
  'Streetwear',
  'Relaxed Editorial',
  'Athleisure',
];

export const ProfileAndSettingsPage: React.FC<{ section: 'profile' | 'settings' }> = ({
  section,
}) => {
  const { user, profile, logout, navigate, pushToast } = useBestFit();

  const [displayName, setDisplayName] = useState('');
  const [preferredLocation, setPreferredLocation] = useState('');
  const [genderNeutralMode, setGenderNeutralMode] = useState(true);
  const [preferredTopSize, setPreferredTopSize] = useState('M');
  const [preferredBottomSize, setPreferredBottomSize] = useState('32');
  const [preferredShoeSize, setPreferredShoeSize] = useState('42');
  const [stylePreferences, setStylePreferences] = useState<string[]>([]);
  const [preferredColors, setPreferredColors] = useState('');
  const [saving, setSaving] = useState(false);
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    if (!profile) return;
    setDisplayName(profile.displayName || '');
    setPreferredLocation(profile.preferredLocation || '');
    setGenderNeutralMode(Boolean(profile.genderNeutralMode));
    setPreferredTopSize(profile.preferredTopSize || 'M');
    setPreferredBottomSize(profile.preferredBottomSize || '32');
    setPreferredShoeSize(profile.preferredShoeSize || '42');
    setStylePreferences(profile.stylePreferences || []);
    setPreferredColors((profile.preferredColors || []).join(', '));
  }, [profile]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user) return;
    setSaving(true);
    try {
      const colorsArr = preferredColors
        .split(',')
        .map((c) => c.trim())
        .filter(Boolean)
        .slice(0, 16);

      await updateUserProfile(user.uid, {
        displayName: displayName.trim() || 'BestFit Member',
        preferredLocation: preferredLocation.trim(),
        genderNeutralMode,
        preferredTopSize: preferredTopSize.trim(),
        preferredBottomSize: preferredBottomSize.trim(),
        preferredShoeSize: preferredShoeSize.trim(),
        stylePreferences,
        preferredColors: colorsArr,
      });
      pushToast('success', 'Profile and style preferences saved.');
    } catch {
      pushToast('error', 'Failed to update profile.');
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteAccount = async () => {
    if (!user) return;
    setDeleting(true);
    try {
      await deleteAllUserData(user.uid);
      try {
        await deleteUser(user);
      } catch {
        await logout();
      }
      pushToast('info', 'Your BestFit wardrobe data has been deleted.');
      navigate('/');
    } catch {
      pushToast('error', 'Could not complete account deletion. Please re-authenticate and retry.');
    } finally {
      setDeleting(false);
    }
  };

  const handleResetLearnedWeights = async () => {
    if (!user) return;
    try {
      await resetLearnedPreferences(user.uid);
      pushToast('info', 'Learned color, formality, and category weights have been reset.');
    } catch {
      pushToast('error', 'Failed to reset learned preference weights.');
    }
  };

  const learnedColors = Object.entries(profile?.learnedColorWeights ?? {}).sort(
    (a, b) => b[1] - a[1]
  );
  const learnedFormalities = Object.entries(profile?.learnedFormalityWeights ?? {}).sort(
    (a, b) => b[1] - a[1]
  );
  const learnedCategories = Object.entries(profile?.learnedCategoryWeights ?? {}).sort(
    (a, b) => b[1] - a[1]
  );

  return (
    <div className="space-y-6">
      {/* Header Tabs */}
      <div className="flex items-center gap-2">
        <button
          onClick={() => navigate('/profile')}
          className={`px-4 py-2 rounded-xl text-xs font-semibold cursor-pointer ${
            section === 'profile' ? 'bg-[#101329] text-white' : 'bg-white text-[#9292A2]'
          }`}
        >
          Profile & Sizes
        </button>
        <button
          onClick={() => navigate('/settings')}
          className={`px-4 py-2 rounded-xl text-xs font-semibold cursor-pointer ${
            section === 'settings' ? 'bg-[#101329] text-white' : 'bg-white text-[#9292A2]'
          }`}
        >
          Personalization & Privacy
        </button>
      </div>

      <form
        onSubmit={handleSave}
        className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-6"
      >
        <div className="flex items-center gap-4">
          {user?.photoURL ? (
            <img
              src={user.photoURL}
              alt={displayName || 'User'}
              referrerPolicy="no-referrer"
              className="w-16 h-16 rounded-2xl object-cover border border-[#101329]/10"
            />
          ) : (
            <div className="w-16 h-16 rounded-2xl bg-[#101329] text-[#C89BE8] flex items-center justify-center text-xl font-bold">
              {(displayName || 'B')[0].toUpperCase()}
            </div>
          )}
          <div>
            <h2 className="font-display text-xl font-bold">{displayName || 'BestFit User'}</h2>
            <p className="text-xs text-[#9292A2]">{user?.email}</p>
          </div>
        </div>

        <div className="grid sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">Display Name</label>
            <input
              type="text"
              required
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">
              Preferred City (Weather)
            </label>
            <input
              type="text"
              value={preferredLocation}
              onChange={(e) => setPreferredLocation(e.target.value)}
              placeholder="e.g. San Francisco"
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">
              Preferred Top Size
            </label>
            <input
              type="text"
              value={preferredTopSize}
              onChange={(e) => setPreferredTopSize(e.target.value)}
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">
              Preferred Bottom Size
            </label>
            <input
              type="text"
              value={preferredBottomSize}
              onChange={(e) => setPreferredBottomSize(e.target.value)}
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">
              Preferred Shoe Size
            </label>
            <input
              type="text"
              value={preferredShoeSize}
              onChange={(e) => setPreferredShoeSize(e.target.value)}
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[#9292A2] mb-1">
              Preferred Colors (comma-separated)
            </label>
            <input
              type="text"
              value={preferredColors}
              onChange={(e) => setPreferredColors(e.target.value)}
              placeholder="Midnight Navy, Cream, Sky Blue"
              className="w-full rounded-xl bg-[#F5F4F7] px-3.5 py-2.5 text-sm"
            />
          </div>

          <div className="sm:col-span-2 flex items-center justify-between p-4 rounded-2xl bg-[#F5F4F7]">
            <div>
              <p className="text-sm font-bold text-[#101329]">Gender-Neutral Style Preferences</p>
              <p className="text-xs text-[#9292A2]">
                Keep outfit recommendations inclusive across silhouettes and garment categories.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setGenderNeutralMode((v) => !v)}
              className={`px-4 py-2 rounded-xl text-xs font-semibold cursor-pointer ${
                genderNeutralMode ? 'bg-[#101329] text-white' : 'bg-white text-[#9292A2]'
              }`}
            >
              {genderNeutralMode ? 'Enabled' : 'Disabled'}
            </button>
          </div>

          <div className="sm:col-span-2 space-y-2">
            <label className="block text-xs font-medium text-[#9292A2]">Style Aesthetics</label>
            <div className="flex flex-wrap gap-2">
              {STYLE_OPTIONS.map((st) => {
                const active = stylePreferences.includes(st);
                return (
                  <button
                    type="button"
                    key={st}
                    onClick={() =>
                      setStylePreferences((prev) =>
                        prev.includes(st) ? prev.filter((x) => x !== st) : [...prev, st]
                      )
                    }
                    className={`px-3.5 py-2 rounded-xl text-xs font-medium cursor-pointer ${
                      active ? 'bg-[#101329] text-white' : 'bg-[#F5F4F7] text-[#9292A2]'
                    }`}
                  >
                    {st}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="flex justify-end pt-2 border-t border-[#101329]/8">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer disabled:opacity-50"
          >
            <Check className="w-4 h-4 text-[#C89BE8]" />
            {saving ? 'Saving…' : 'Save Profile'}
          </button>
        </div>
      </form>

      {/* Learned Preference Weights */}
      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[#101329]" />
            <h3 className="font-display text-base font-bold">Learned Preference Weights</h3>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => navigate('/ai-diagnostics')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#F5F4F7] text-xs font-semibold text-[#101329] hover:bg-[#E5D5F0]/40 cursor-pointer"
            >
              <Activity className="w-3.5 h-3.5" />
              AI Diagnostics & Benchmark
            </button>
            {(learnedColors.length > 0 ||
              learnedFormalities.length > 0 ||
              learnedCategories.length > 0) && (
              <button
                type="button"
                onClick={handleResetLearnedWeights}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#F5F4F7] text-xs font-semibold text-rose-600 hover:bg-rose-50 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset Weights
              </button>
            )}
          </div>
        </div>
        <p className="text-xs text-[#9292A2]">
          Bounded within [-5, +5] with a 30-day half-life time decay. Derived from outfits you
          select, save, rate, reject, or confirm wearing.
        </p>

        {learnedColors.length === 0 &&
        learnedFormalities.length === 0 &&
        learnedCategories.length === 0 ? (
          <p className="text-xs text-[#9292A2]">
            Interact with outfit recommendations in the Style Assistant to build preference
            weights.
          </p>
        ) : (
          <div className="space-y-4">
            {learnedColors.length > 0 && (
              <div className="space-y-2">
                <p className="text-xs font-semibold text-[#9292A2]">Colors</p>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {learnedColors.slice(0, 8).map(([color, weight]) => (
                    <div
                      key={color}
                      className="rounded-xl bg-[#F5F4F7] p-3 flex justify-between text-xs"
                    >
                      <span className="capitalize font-medium text-[#101329]">{color}</span>
                      <span className="font-mono-num font-bold text-[#101329]">
                        {weight > 0 ? `+${weight}` : weight}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {learnedFormalities.length > 0 && (
              <div className="space-y-2">
                <p className="text-xs font-semibold text-[#9292A2]">Formality Levels</p>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {learnedFormalities.map(([formality, weight]) => (
                    <div
                      key={formality}
                      className="rounded-xl bg-[#F5F4F7] p-3 flex justify-between text-xs"
                    >
                      <span className="font-medium text-[#101329]">{formality}</span>
                      <span className="font-mono-num font-bold text-[#101329]">
                        {weight > 0 ? `+${weight}` : weight}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {learnedCategories.length > 0 && (
              <div className="space-y-2">
                <p className="text-xs font-semibold text-[#9292A2]">Categories</p>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {learnedCategories.map(([cat, weight]) => (
                    <div
                      key={cat}
                      className="rounded-xl bg-[#F5F4F7] p-3 flex justify-between text-xs"
                    >
                      <span className="font-medium text-[#101329]">{cat}</span>
                      <span className="font-mono-num font-bold text-[#101329]">
                        {weight > 0 ? `+${weight}` : weight}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Session & Account Deletion */}
      <div className="bg-white rounded-3xl p-6 border border-rose-200 space-y-4">
        <div className="flex items-center gap-2 text-rose-700">
          <ShieldAlert className="w-5 h-5" />
          <h3 className="font-display text-base font-bold">Account & Data Controls</h3>
        </div>
        <p className="text-xs text-[#9292A2] leading-relaxed">
          You can sign out of this session or permanently delete your entire wardrobe, images,
          laundry history, and personalization records.
        </p>
        <div className="flex flex-wrap gap-3">
          <button
            onClick={logout}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#F5F4F7] text-xs font-semibold text-[#101329] cursor-pointer"
          >
            <LogOut className="w-4 h-4" />
            Sign Out
          </button>
          <button
            onClick={() => setConfirmDeleteOpen(true)}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-rose-600 text-white text-xs font-semibold hover:bg-rose-700 cursor-pointer"
          >
            <Trash2 className="w-4 h-4" />
            Delete Account & All Data
          </button>
        </div>
      </div>

      {confirmDeleteOpen && (
        <div className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white rounded-3xl p-6 max-w-sm w-full space-y-4 shadow-xl">
            <h3 className="font-display text-lg font-bold text-rose-700">
              Delete your entire BestFit account?
            </h3>
            <p className="text-sm text-[#9292A2]">
              All garments, images, outfit history, and personalization data will be permanently
              removed. This action cannot be undone.
            </p>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setConfirmDeleteOpen(false)}
                className="px-4 py-2 rounded-xl text-xs font-semibold text-[#9292A2] cursor-pointer"
              >
                Cancel
              </button>
              <button
                disabled={deleting}
                onClick={handleDeleteAccount}
                className="px-4 py-2 rounded-xl bg-rose-600 text-white text-xs font-semibold cursor-pointer disabled:opacity-50"
              >
                {deleting ? 'Deleting…' : 'Confirm Permanent Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
