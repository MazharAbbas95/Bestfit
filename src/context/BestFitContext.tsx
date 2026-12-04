import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { onAuthStateChanged, signInWithPopup, signOut, User } from 'firebase/auth';
import { auth, googleAuthProvider } from '../lib/firebase';
import {
  ensureUserProfile,
  saveWeatherSnapshot,
  subscribeGarmentImages,
  subscribeGarments,
  subscribeLaundryBatches,
  subscribeMoodCheckins,
  subscribeOutfits,
  subscribeSkinAnalyses,
  subscribeStatusHistory,
  subscribeUserProfile,
  subscribeWearHistory,
} from '../services/bestfitStore';
import { fetchWeatherApi } from '../services/apiClient';
import {
  Garment,
  GarmentImageDoc,
  LaundryBatchRecord,
  MoodCheckin,
  Outfit,
  SkinAnalysisRecord,
  StatusHistoryRecord,
  UserProfile,
  WearHistoryRecord,
  WeatherData,
} from '../types/bestfit';

interface ToastMessage {
  id: string;
  type: 'success' | 'error' | 'info';
  text: string;
}

interface BestFitContextValue {
  user: User | null;
  authReady: boolean;
  profile: UserProfile | null;
  garments: Garment[];
  garmentImages: Record<string, GarmentImageDoc>;
  outfits: Outfit[];
  wearHistory: WearHistoryRecord[];
  statusHistory: StatusHistoryRecord[];
  laundryBatches: LaundryBatchRecord[];
  moodCheckins: MoodCheckin[];
  skinAnalyses: SkinAnalysisRecord[];
  weather: WeatherData | null;
  weatherLoading: boolean;
  weatherError: string | null;
  weatherIndependent: boolean;
  setWeatherIndependent: (val: boolean) => void;
  refreshWeather: (opts?: { city?: string; useGeolocation?: boolean }) => Promise<void>;
  signInWithGoogle: () => Promise<void>;
  logout: () => Promise<void>;
  route: string;
  navigate: (to: string) => void;
  toasts: ToastMessage[];
  pushToast: (type: ToastMessage['type'], text: string) => void;
  dismissToast: (id: string) => void;
}

const BestFitContext = createContext<BestFitContextValue | null>(null);

export const BestFitProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [garments, setGarments] = useState<Garment[]>([]);
  const [garmentImages, setGarmentImages] = useState<Record<string, GarmentImageDoc>>({});
  const [outfits, setOutfits] = useState<Outfit[]>([]);
  const [wearHistory, setWearHistory] = useState<WearHistoryRecord[]>([]);
  const [statusHistory, setStatusHistory] = useState<StatusHistoryRecord[]>([]);
  const [laundryBatches, setLaundryBatches] = useState<LaundryBatchRecord[]>([]);
  const [moodCheckins, setMoodCheckins] = useState<MoodCheckin[]>([]);
  const [skinAnalyses, setSkinAnalyses] = useState<SkinAnalysisRecord[]>([]);
  const [weather, setWeather] = useState<WeatherData | null>(null);
  const [weatherLoading, setWeatherLoading] = useState(false);
  const [weatherError, setWeatherError] = useState<string | null>(null);
  const [weatherIndependent, setWeatherIndependent] = useState(false);
  const [route, setRoute] = useState<string>(() => window.location.pathname || '/');
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const pushToast = useCallback((type: ToastMessage['type'], text: string) => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    setToasts((prev) => [...prev.slice(-3), { id, type, text }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const navigate = useCallback((to: string) => {
    if (to === window.location.pathname) return;
    window.history.pushState({}, '', to);
    setRoute(to);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  useEffect(() => {
    const handlePop = () => setRoute(window.location.pathname || '/');
    window.addEventListener('popstate', handlePop);
    return () => window.removeEventListener('popstate', handlePop);
  }, []);

  useEffect(() => {
    const unsub = onAuthStateChanged(auth, async (firebaseUser) => {
      setUser(firebaseUser);
      setAuthReady(true);
      if (firebaseUser) {
        try {
          await ensureUserProfile(firebaseUser);
        } catch (err) {
          console.error('Failed to sync profile:', err);
        }
      } else {
        setProfile(null);
        setGarments([]);
        setGarmentImages({});
        setOutfits([]);
        setWearHistory([]);
        setStatusHistory([]);
        setLaundryBatches([]);
        setMoodCheckins([]);
        setSkinAnalyses([]);
      }
    });
    return () => unsub();
  }, []);

  useEffect(() => {
    if (!user) return;
    const uid = user.uid;
    const unsubs = [
      subscribeUserProfile(uid, setProfile),
      subscribeGarments(uid, setGarments),
      subscribeGarmentImages(uid, setGarmentImages),
      subscribeOutfits(uid, setOutfits),
      subscribeWearHistory(uid, setWearHistory),
      subscribeStatusHistory(uid, setStatusHistory),
      subscribeLaundryBatches(uid, setLaundryBatches),
      subscribeMoodCheckins(uid, setMoodCheckins),
      subscribeSkinAnalyses(uid, setSkinAnalyses),
    ];
    return () => {
      for (const u of unsubs) u();
    };
  }, [user]);

  const refreshWeather = useCallback(
    async (opts?: { city?: string; useGeolocation?: boolean }) => {
      setWeatherLoading(true);
      setWeatherError(null);
      try {
        let wx: WeatherData;
        if (opts?.useGeolocation && typeof navigator !== 'undefined' && navigator.geolocation) {
          const pos = await new Promise<GeolocationPosition>((resolve, reject) => {
            navigator.geolocation.getCurrentPosition(resolve, reject, {
              enableHighAccuracy: false,
              timeout: 7000,
            });
          });
          wx = await fetchWeatherApi({
            lat: pos.coords.latitude,
            lon: pos.coords.longitude,
          });
        } else {
          const targetCity = opts?.city || profile?.preferredLocation || 'San Francisco';
          wx = await fetchWeatherApi({ city: targetCity });
        }
        setWeather(wx);
        setWeatherIndependent(false);
        if (user) {
          saveWeatherSnapshot(user.uid, wx).catch(() => {});
        }
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to fetch live weather. You can switch to weather-independent styling.';
        setWeatherError(msg);
      } finally {
        setWeatherLoading(false);
      }
    },
    [profile?.preferredLocation, user]
  );

  // Initial weather load once profile is ready
  useEffect(() => {
    if (user && profile && !weather && !weatherLoading) {
      refreshWeather({ city: profile.preferredLocation || 'San Francisco' });
    }
  }, [user, profile, weather, weatherLoading, refreshWeather]);

  const signInWithGoogle = async () => {
    try {
      await signInWithPopup(auth, googleAuthProvider);
      pushToast('success', 'Signed in to BestFit.');
      if (route === '/' || route === '/login' || route === '/register' || route === '/forgot-password') {
        navigate('/dashboard');
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Sign-in was cancelled or failed.';
      pushToast('error', msg);
    }
  };

  const logout = async () => {
    await signOut(auth);
    pushToast('info', 'Signed out.');
    navigate('/');
  };

  return (
    <BestFitContext.Provider
      value={{
        user,
        authReady,
        profile,
        garments,
        garmentImages,
        outfits,
        wearHistory,
        statusHistory,
        laundryBatches,
        moodCheckins,
        skinAnalyses,
        weather,
        weatherLoading,
        weatherError,
        weatherIndependent,
        setWeatherIndependent,
        refreshWeather,
        signInWithGoogle,
        logout,
        route,
        navigate,
        toasts,
        pushToast,
        dismissToast,
      }}
    >
      {children}
    </BestFitContext.Provider>
  );
};

export function useBestFit() {
  const ctx = useContext(BestFitContext);
  if (!ctx) {
    throw new Error('useBestFit must be used inside BestFitProvider');
  }
  return ctx;
}
