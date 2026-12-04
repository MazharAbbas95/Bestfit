import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  CloudSun,
  Home,
  Layers,
  LogOut,
  Menu,
  Palette,
  Plus,
  Settings,
  Shirt,
  Smile,
  Sparkles,
  User as UserIcon,
  WashingMachine,
  X,
  AlertCircle,
  Info,
} from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { OfflineIndicator, PWAInstallButton } from './PWAInstallButton';

interface NavItem {
  label: string;
  path: string;
  icon: React.ComponentType<{ className?: string }>;
}

const PRIMARY_NAV: NavItem[] = [
  { label: 'Dashboard', path: '/dashboard', icon: Home },
  { label: 'Wardrobe', path: '/wardrobe', icon: Shirt },
  { label: 'Style Assistant', path: '/style-assistant', icon: Sparkles },
  { label: 'Laundry', path: '/laundry', icon: WashingMachine },
  { label: 'Outfits', path: '/outfits', icon: Layers },
  { label: 'Analytics', path: '/analytics', icon: BarChart3 },
];

const PERSONALIZATION_NAV: NavItem[] = [
  { label: 'Mood Check-In', path: '/mood', icon: Smile },
  { label: 'Skin Undertone', path: '/skin-analysis', icon: Palette },
  { label: 'AI Diagnostics', path: '/ai-diagnostics', icon: Activity },
  { label: 'Profile', path: '/profile', icon: UserIcon },
  { label: 'Settings', path: '/settings', icon: Settings },
];

export const BestFitLogoMark: React.FC<{ dark?: boolean }> = ({ dark = false }) => (
  <span className="inline-flex items-center gap-2.5 whitespace-nowrap shrink-0">
    <svg width="26" height="26" viewBox="0 0 512 512" fill="none" aria-hidden="true">
      <rect width="512" height="512" rx="120" fill={dark ? '#171A32' : '#101329'} />
      <path
        d="M256 146C256 128.327 270.327 114 288 114C305.673 114 320 128.327 320 146C320 160.2 310.75 172.24 297.95 176.43C285.85 180.39 276 190.1 276 202.8V216"
        stroke="#C89BE8"
        strokeWidth="28"
        strokeLinecap="round"
      />
      <path
        d="M256 216L108 312C96.5 319.4 101.7 338 115.4 338H396.6C410.3 338 415.5 319.4 404 312L256 216Z"
        stroke="#FFFFFF"
        strokeWidth="28"
        strokeLinejoin="round"
      />
      <path
        d="M372 132L379.5 152.5L400 160L379.5 167.5L372 188L364.5 167.5L344 160L364.5 152.5L372 132Z"
        fill="#C89BE8"
      />
    </svg>
    <span className="font-display text-lg font-bold tracking-tight">BestFit</span>
  </span>
);

export const ToastStack: React.FC = () => {
  const { toasts, dismissToast } = useBestFit();
  if (toasts.length === 0) return null;

  return (
    <div className="fixed top-4 right-4 z-[60] flex flex-col gap-2 max-w-sm w-[calc(100%-2rem)] sm:w-auto pointer-events-none">
      {toasts.map((t) => (
        <div
          key={t.id}
          role="status"
          className="pointer-events-auto flex items-start gap-2.5 rounded-2xl bg-[#101329] text-white px-4 py-3 text-sm shadow-xl border border-white/10"
        >
          {t.type === 'success' && <CheckCircle2 className="w-4 h-4 text-[#C89BE8] shrink-0 mt-0.5" />}
          {t.type === 'error' && <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />}
          {t.type === 'info' && <Info className="w-4 h-4 text-[#E5D5F0] shrink-0 mt-0.5" />}
          <span className="flex-1 leading-snug">{t.text}</span>
          <button
            onClick={() => dismissToast(t.id)}
            aria-label="Dismiss notification"
            className="text-[#9292A2] hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      ))}
    </div>
  );
};

export const AppShell: React.FC<{
  title: string;
  children: React.ReactNode;
}> = ({ title, children }) => {
  const { route, navigate, profile, user, logout, weather, weatherIndependent, garments } =
    useBestFit();
  const [moreOpen, setMoreOpen] = useState(false);

  const availableCount = garments.filter((g) => g.status === 'available').length;
  const laundryCount = garments.filter(
    (g) => g.status === 'in_wash' || g.status === 'in_cleaning'
  ).length;

  const isActive = (path: string) =>
    route === path || (path !== '/dashboard' && route.startsWith(`${path}/`));

  return (
    <div className="min-h-screen bg-[#F5F4F7] text-[#101329] flex flex-col lg:flex-row">
      {/* Desktop Midnight Navy Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:fixed lg:inset-y-0 bg-[#101329] text-white border-r border-white/10 z-30">
        <div className="h-16 px-6 flex items-center border-b border-white/10">
          <button
            onClick={() => navigate('/dashboard')}
            className="text-white hover:opacity-90 transition-opacity cursor-pointer"
          >
            <BestFitLogoMark dark />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-5 space-y-6">
          <nav aria-label="Primary navigation" className="space-y-1">
            {PRIMARY_NAV.map((item) => {
              const Icon = item.icon;
              const active = isActive(item.path);
              return (
                <button
                  key={item.path}
                  onClick={() => navigate(item.path)}
                  className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                    active
                      ? 'bg-[#C89BE8] text-[#101329] font-semibold'
                      : 'text-white/75 hover:text-white hover:bg-[#171A32]'
                  }`}
                >
                  <span className="flex items-center gap-3">
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </span>
                  {item.path === '/wardrobe' && garments.length > 0 && (
                    <span
                      className={`text-xs font-mono-num ${
                        active ? 'text-[#101329]/80' : 'text-[#9292A2]'
                      }`}
                    >
                      {availableCount}
                    </span>
                  )}
                  {item.path === '/laundry' && laundryCount > 0 && (
                    <span
                      className={`text-xs font-mono-num ${
                        active ? 'text-[#101329]/80' : 'text-[#C89BE8]'
                      }`}
                    >
                      {laundryCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="pt-4 border-t border-white/10">
            <p className="px-3.5 mb-2 text-xs font-medium text-[#9292A2]">Personalization</p>
            <nav aria-label="Personalization navigation" className="space-y-1">
              {PERSONALIZATION_NAV.map((item) => {
                const Icon = item.icon;
                const active = isActive(item.path);
                return (
                  <button
                    key={item.path}
                    onClick={() => navigate(item.path)}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                      active
                        ? 'bg-[#171A32] text-[#C89BE8]'
                        : 'text-white/70 hover:text-white hover:bg-[#171A32]'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>
        </div>

        <div className="p-4 border-t border-white/10 space-y-3">
          <PWAInstallButton variant="sidebar" />
          <div className="flex items-center justify-between gap-2 px-1">
            <button
              onClick={() => navigate('/profile')}
              className="flex items-center gap-2.5 min-w-0 text-left hover:opacity-85 cursor-pointer"
            >
              {user?.photoURL ? (
                <img
                  src={user.photoURL}
                  alt={profile?.displayName || 'Profile'}
                  referrerPolicy="no-referrer"
                  className="w-8 h-8 rounded-full object-cover border border-white/15 shrink-0"
                />
              ) : (
                <div className="w-8 h-8 rounded-full bg-[#171A32] text-[#C89BE8] flex items-center justify-center text-xs font-bold shrink-0">
                  {(profile?.displayName || user?.email || 'B')[0].toUpperCase()}
                </div>
              )}
              <div className="min-w-0">
                <p className="text-xs font-semibold text-white truncate">
                  {profile?.displayName || 'BestFit User'}
                </p>
                <p className="text-[11px] text-[#9292A2] truncate">{user?.email}</p>
              </div>
            </button>
            <button
              onClick={logout}
              title="Sign out"
              aria-label="Sign out"
              className="p-2 rounded-lg text-[#9292A2] hover:text-white hover:bg-[#171A32] transition-colors cursor-pointer shrink-0"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-64 flex flex-col min-h-screen pb-24 lg:pb-8">
        {/* Top Bar (3-zone contract) */}
        <header className="sticky top-0 z-20 h-14 lg:h-16 bg-white/90 backdrop-blur-md border-b border-[#101329]/8 px-4 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => navigate('/dashboard')}
              className="lg:hidden text-[#101329] shrink-0 cursor-pointer"
              aria-label="Go to Dashboard"
            >
              <BestFitLogoMark />
            </button>
            <span className="hidden lg:inline-block font-display text-lg font-bold text-[#101329] truncate">
              {title}
            </span>
          </div>

          <div className="hidden md:flex items-center gap-2 text-xs text-[#9292A2] whitespace-nowrap">
            <CloudSun className="w-4 h-4 text-[#101329]/60" />
            {weatherIndependent ? (
              <span>Weather-independent mode</span>
            ) : weather ? (
              <span className="tabular-nums">
                {weather.locationName} · {Math.round(weather.temperatureC)}°C · {weather.condition}
              </span>
            ) : (
              <span>Fetching local weather…</span>
            )}
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <div className="hidden sm:block">
              <PWAInstallButton variant="topbar" />
            </div>
            <button
              onClick={() => navigate('/wardrobe/add')}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#101329] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#171A32] transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5 text-[#C89BE8]" />
              <span>Add Garment</span>
            </button>
          </div>
        </header>

        <main className="flex-1 w-full max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="lg:hidden mb-4">
            <h1 className="font-display text-2xl font-bold text-[#101329]">{title}</h1>
          </div>
          {children}
        </main>
      </div>

      {/* Mobile Floating Midnight Navy Dock (Inspired by Reference Image, <=15% viewport height) */}
      <nav
        aria-label="Mobile bottom navigation"
        className="lg:hidden fixed bottom-3 left-1/2 -translate-x-1/2 z-40 w-[calc(100%-1.5rem)] max-w-md bg-[#101329]/95 backdrop-blur-md text-white rounded-full px-2 py-1.5 shadow-2xl border border-white/10"
      >
        <div className="grid grid-cols-5 items-center gap-1">
          {[
            { label: 'Home', path: '/dashboard', icon: Home },
            { label: 'Closet', path: '/wardrobe', icon: Shirt },
            { label: 'Stylist', path: '/style-assistant', icon: Sparkles },
            { label: 'Laundry', path: '/laundry', icon: WashingMachine },
          ].map((item) => {
            const Icon = item.icon;
            const active = isActive(item.path);
            return (
              <button
                key={item.path}
                onClick={() => {
                  setMoreOpen(false);
                  navigate(item.path);
                }}
                aria-label={item.label}
                className="flex flex-col items-center justify-center min-h-[44px] rounded-full transition-colors cursor-pointer"
              >
                <span
                  className={`w-9 h-9 rounded-full flex items-center justify-center transition-colors ${
                    active ? 'bg-[#C89BE8] text-[#101329]' : 'text-white/75'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                </span>
              </button>
            );
          })}
          <button
            onClick={() => setMoreOpen((v) => !v)}
            aria-label="More navigation"
            className="flex flex-col items-center justify-center min-h-[44px] rounded-full cursor-pointer"
          >
            <span
              className={`w-9 h-9 rounded-full flex items-center justify-center transition-colors ${
                moreOpen ? 'bg-[#C89BE8] text-[#101329]' : 'text-white/75'
              }`}
            >
              {moreOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </span>
          </button>
        </div>
      </nav>

      {/* Mobile "More" Bottom Sheet */}
      {moreOpen && (
        <div
          className="lg:hidden fixed inset-0 z-30 bg-black/50 backdrop-blur-sm flex items-end"
          onClick={() => setMoreOpen(false)}
        >
          <div
            className="w-full bg-white rounded-t-3xl p-5 pb-24 shadow-2xl space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="w-10 h-1.5 bg-[#9292A2]/30 rounded-full mx-auto" />
            <div className="grid grid-cols-2 gap-2.5">
              {[
                { label: 'Saved Outfits', path: '/outfits', icon: Layers },
                { label: 'Analytics', path: '/analytics', icon: BarChart3 },
                { label: 'Mood Check-In', path: '/mood', icon: Smile },
                { label: 'Skin Undertone', path: '/skin-analysis', icon: Palette },
                { label: 'AI Diagnostics', path: '/ai-diagnostics', icon: Activity },
                { label: 'Profile', path: '/profile', icon: UserIcon },
                { label: 'Settings', path: '/settings', icon: Settings },
              ].map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.path}
                    onClick={() => {
                      setMoreOpen(false);
                      navigate(item.path);
                    }}
                    className="flex items-center gap-3 p-3.5 rounded-2xl bg-[#F5F4F7] hover:bg-[#E5D5F0]/40 text-left text-sm font-medium text-[#101329] min-h-[48px] cursor-pointer"
                  >
                    <Icon className="w-4 h-4 text-[#101329]" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
            <div className="pt-2 border-t border-[#101329]/10 flex items-center justify-between">
              <PWAInstallButton variant="topbar" />
              <button
                onClick={logout}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-medium text-rose-600 hover:bg-rose-50 cursor-pointer"
              >
                <LogOut className="w-4 h-4" />
                Sign Out
              </button>
            </div>
          </div>
        </div>
      )}

      <OfflineIndicator />
    </div>
  );
};
