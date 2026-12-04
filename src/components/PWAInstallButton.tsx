import React, { useState } from 'react';
import { Download, Smartphone, WifiOff } from 'lucide-react';
import { useOnlineStatus, usePWAInstall } from '../hooks/usePWA';

export const PWAInstallButton: React.FC<{ variant?: 'sidebar' | 'topbar' }> = ({
  variant = 'topbar',
}) => {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showIOSGuide, setShowIOSGuide] = useState(false);

  if (isInstalled) {
    return null;
  }

  if (isInstallable) {
    return (
      <button
        onClick={install}
        className={
          variant === 'sidebar'
            ? 'w-full flex items-center justify-center gap-2 rounded-xl bg-[#C89BE8] px-4 py-2.5 text-xs font-semibold text-[#101329] hover:bg-[#E5D5F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer'
            : 'inline-flex items-center gap-2 rounded-xl border border-[#101329]/15 bg-white px-3.5 py-2 text-xs font-semibold text-[#101329] hover:bg-[#F5F4F7] transition-colors whitespace-nowrap shrink-0 cursor-pointer'
        }
      >
        <Download className="w-3.5 h-3.5" />
        Install App
      </button>
    );
  }

  if (isIOS) {
    return (
      <>
        <button
          onClick={() => setShowIOSGuide(true)}
          className={
            variant === 'sidebar'
              ? 'w-full flex items-center justify-center gap-2 rounded-xl border border-white/15 px-3 py-2 text-xs font-medium text-white hover:bg-white/10 transition-colors whitespace-nowrap shrink-0 cursor-pointer'
              : 'inline-flex items-center gap-1.5 rounded-xl border border-[#101329]/15 bg-white px-3 py-2 text-xs font-medium text-[#101329] hover:bg-[#F5F4F7] transition-colors whitespace-nowrap shrink-0 cursor-pointer'
          }
        >
          <Smartphone className="w-3.5 h-3.5" />
          Install iOS
        </button>

        {showIOSGuide && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm p-4">
            <div className="w-full max-w-sm rounded-3xl bg-white p-6 shadow-xl text-[#101329]">
              <h3 className="text-lg font-bold">Install BestFit on iOS</h3>
              <p className="mt-2 text-sm text-[#9292A2] leading-relaxed">
                1. Tap the <strong className="text-[#101329]">Share</strong> button in Safari.
                <br />
                2. Scroll down and tap{' '}
                <strong className="text-[#101329]">Add to Home Screen</strong>.
              </p>
              <button
                onClick={() => setShowIOSGuide(false)}
                className="mt-5 w-full rounded-xl bg-[#101329] py-2.5 text-sm font-semibold text-white hover:bg-[#171A32] cursor-pointer"
              >
                Got it
              </button>
            </div>
          </div>
        )}
      </>
    );
  }

  return null;
};

export const OfflineIndicator: React.FC = () => {
  const isOnline = useOnlineStatus();
  if (isOnline) return null;

  return (
    <div className="fixed bottom-20 lg:bottom-4 left-4 z-50 flex items-center gap-2 rounded-xl bg-[#101329] border border-[#C89BE8]/40 px-3.5 py-2 text-xs font-medium text-white shadow-lg">
      <WifiOff className="w-3.5 h-3.5 text-[#C89BE8]" />
      <span>Offline mode — cached wardrobe data active</span>
    </div>
  );
};
