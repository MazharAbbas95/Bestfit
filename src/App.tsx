import React, { useEffect } from 'react';
import { AppShell, ToastStack } from './components/AppShell';
import { ErrorBoundary } from './components/ErrorBoundary';
import { BestFitProvider, useBestFit } from './context/BestFitContext';
import { AddGarmentPage } from './pages/AddGarmentPage';
import { AIDiagnosticsPage } from './pages/AIDiagnosticsPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { AuthPage } from './pages/AuthPages';
import { DashboardPage } from './pages/DashboardPage';
import { GarmentDetailPage } from './pages/GarmentDetailPage';
import { LandingPage } from './pages/LandingPage';
import { LaundryPage } from './pages/LaundryPage';
import { MoodPage } from './pages/MoodPage';
import { OutfitDetailPage, OutfitsPage } from './pages/OutfitsPage';
import { ProfileAndSettingsPage } from './pages/ProfileAndSettingsPage';
import { SkinAnalysisPage } from './pages/SkinAnalysisPage';
import { StyleAssistantPage } from './pages/StyleAssistantPage';
import { WardrobePage } from './pages/WardrobePage';

const RouterView: React.FC = () => {
  const { user, authReady, route, navigate } = useBestFit();

  const isPublic =
    route === '/' ||
    route === '/login' ||
    route === '/register' ||
    route === '/forgot-password';

  useEffect(() => {
    if (authReady && !user && !isPublic) {
      navigate('/login');
    }
  }, [authReady, user, isPublic, navigate]);

  if (!authReady) {
    return (
      <div className="min-h-screen bg-[#F5F4F7] flex items-center justify-center">
        <div className="text-center space-y-2">
          <div className="w-8 h-8 rounded-full border-2 border-[#101329] border-t-[#C89BE8] animate-spin mx-auto" />
          <p className="text-xs text-[#9292A2]">Loading BestFit…</p>
        </div>
      </div>
    );
  }

  if (route === '/') return <LandingPage />;
  if (route === '/login') return <AuthPage mode="login" />;
  if (route === '/register') return <AuthPage mode="register" />;
  if (route === '/forgot-password') return <AuthPage mode="forgot-password" />;

  if (!user) {
    return <AuthPage mode="login" />;
  }

  if (route === '/dashboard') {
    return (
      <AppShell title="Dashboard">
        <DashboardPage />
      </AppShell>
    );
  }

  if (route === '/wardrobe') {
    return (
      <AppShell title="Smart Wardrobe">
        <WardrobePage />
      </AppShell>
    );
  }

  if (route === '/wardrobe/add') {
    return (
      <AppShell title="Add Garment">
        <AddGarmentPage />
      </AppShell>
    );
  }

  if (route.startsWith('/wardrobe/')) {
    const id = route.replace('/wardrobe/', '').split('/')[0];
    return (
      <AppShell title="Garment Detail">
        <GarmentDetailPage garmentId={id} />
      </AppShell>
    );
  }

  if (route === '/laundry') {
    return (
      <AppShell title="Laundry & Inventory">
        <LaundryPage />
      </AppShell>
    );
  }

  if (route === '/style-assistant') {
    return (
      <AppShell title="Style Assistant">
        <StyleAssistantPage />
      </AppShell>
    );
  }

  if (route === '/outfits') {
    return (
      <AppShell title="Outfits">
        <OutfitsPage />
      </AppShell>
    );
  }

  if (route.startsWith('/outfits/')) {
    const id = route.replace('/outfits/', '').split('/')[0];
    return (
      <AppShell title="Outfit Breakdown">
        <OutfitDetailPage outfitId={id} />
      </AppShell>
    );
  }

  if (route === '/mood') {
    return (
      <AppShell title="Daily Mood Check-In">
        <MoodPage />
      </AppShell>
    );
  }

  if (route === '/skin-analysis') {
    return (
      <AppShell title="Skin Undertone Studio">
        <SkinAnalysisPage />
      </AppShell>
    );
  }

  if (route === '/analytics') {
    return (
      <AppShell title="Wardrobe Analytics">
        <AnalyticsPage />
      </AppShell>
    );
  }

  if (route === '/profile') {
    return (
      <AppShell title="User Profile">
        <ProfileAndSettingsPage section="profile" />
      </AppShell>
    );
  }

  if (route === '/settings') {
    return (
      <AppShell title="Settings">
        <ProfileAndSettingsPage section="settings" />
      </AppShell>
    );
  }

  if (route === '/ai-diagnostics') {
    return (
      <AppShell title="AI Diagnostics">
        <AIDiagnosticsPage />
      </AppShell>
    );
  }

  return (
    <AppShell title="Dashboard">
      <DashboardPage />
    </AppShell>
  );
};

export default function App() {
  return (
    <ErrorBoundary>
      <BestFitProvider>
        <RouterView />
        <ToastStack />
      </BestFitProvider>
    </ErrorBoundary>
  );
}
