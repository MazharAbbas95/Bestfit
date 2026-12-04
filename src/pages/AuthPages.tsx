import React from 'react';
import { ArrowLeft, KeyRound, ShieldCheck, Sparkles } from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { BestFitLogoMark } from '../components/AppShell';

export const AuthPage: React.FC<{ mode: 'login' | 'register' | 'forgot-password' }> = ({
  mode,
}) => {
  const { signInWithGoogle, navigate, user } = useBestFit();

  if (user) {
    return (
      <div className="min-h-screen bg-[#F5F4F7] flex items-center justify-center p-6">
        <div className="max-w-md w-full bg-white rounded-3xl p-8 border border-[#101329]/10 text-center space-y-5">
          <BestFitLogoMark />
          <h1 className="font-display text-2xl font-bold text-[#101329]">
            You are signed in
          </h1>
          <p className="text-sm text-[#9292A2]">
            Signed in as {user.email}. Your personal wardrobe is synced.
          </p>
          <button
            onClick={() => navigate('/dashboard')}
            className="w-full py-3 rounded-xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] cursor-pointer"
          >
            Open Dashboard
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#F5F4F7] flex flex-col justify-between p-4 sm:p-8">
      <div className="max-w-5xl w-full mx-auto flex items-center justify-between">
        <button
          onClick={() => navigate('/')}
          className="inline-flex items-center gap-2 text-sm font-medium text-[#9292A2] hover:text-[#101329] cursor-pointer"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Home
        </button>
        <BestFitLogoMark />
      </div>

      <div className="max-w-md w-full mx-auto my-8 bg-white rounded-3xl p-8 border border-[#101329]/10 shadow-sm space-y-6">
        {mode === 'forgot-password' ? (
          <>
            <div className="w-12 h-12 rounded-2xl bg-[#E5D5F0] text-[#101329] flex items-center justify-center">
              <KeyRound className="w-6 h-6" />
            </div>
            <div>
              <h1 className="font-display text-2xl font-bold text-[#101329]">
                Account Recovery
              </h1>
              <p className="mt-2 text-sm text-[#9292A2] leading-relaxed">
                BestFit authenticates securely via your verified Google Account. To recover or
                reset your password, manage credentials directly through your Google Account
                security settings, then sign back in below.
              </p>
            </div>
            <button
              onClick={signInWithGoogle}
              className="w-full py-3.5 rounded-2xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] transition-colors cursor-pointer"
            >
              Sign In with Google
            </button>
            <button
              onClick={() => navigate('/login')}
              className="w-full py-2.5 text-sm font-medium text-[#9292A2] hover:text-[#101329] cursor-pointer"
            >
              Return to Sign In
            </button>
          </>
        ) : (
          <>
            <div className="w-12 h-12 rounded-2xl bg-[#101329] text-[#C89BE8] flex items-center justify-center">
              <Sparkles className="w-6 h-6" />
            </div>
            <div>
              <h1 className="font-display text-2xl font-bold text-[#101329]">
                {mode === 'register' ? 'Create your BestFit wardrobe' : 'Welcome back to BestFit'}
              </h1>
              <p className="mt-2 text-sm text-[#9292A2] leading-relaxed">
                {mode === 'register'
                  ? 'Sign in with Google to initialize your private wardrobe, laundry tracker, and AI outfit studio.'
                  : 'Sign in with your Google Account to access your saved garments, laundry queue, and outfit recommendations.'}
              </p>
            </div>

            <button
              onClick={signInWithGoogle}
              className="w-full flex items-center justify-center gap-3 py-3.5 px-4 rounded-2xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] transition-colors cursor-pointer"
            >
              <svg className="w-4 h-4" viewBox="0 0 24 24" aria-hidden="true">
                <path
                  fill="#FFFFFF"
                  d="M21.35 11.1h-9.17v2.73h6.51c-.33 3.81-3.5 5.44-6.5 5.44C8.36 19.27 5 16.25 5 12c0-4.1 3.2-7.27 7.2-7.27 3.09 0 4.9 1.97 4.9 1.97L19 4.72S16.56 2 12.1 2C6.42 2 2.03 6.8 2.03 12c0 5.05 4.13 10 10.22 10 5.35 0 9.25-3.67 9.25-9.09 0-1.15-.15-1.81-.15-1.81z"
                />
              </svg>
              <span>
                {mode === 'register' ? 'Continue with Google to Register' : 'Sign In with Google'}
              </span>
            </button>

            <div className="pt-4 border-t border-[#101329]/10 space-y-2 text-xs text-[#9292A2]">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-[#101329]" />
                <span>Strictly isolated per user — no cross-account access.</span>
              </div>
              <div className="flex items-center justify-between pt-2">
                {mode === 'register' ? (
                  <button
                    onClick={() => navigate('/login')}
                    className="text-[#101329] font-medium hover:underline cursor-pointer"
                  >
                    Already have an account? Sign in
                  </button>
                ) : (
                  <button
                    onClick={() => navigate('/register')}
                    className="text-[#101329] font-medium hover:underline cursor-pointer"
                  >
                    New to BestFit? Register
                  </button>
                )}
                <button
                  onClick={() => navigate('/forgot-password')}
                  className="hover:text-[#101329] cursor-pointer"
                >
                  Recovery help
                </button>
              </div>
            </div>
          </>
        )}
      </div>

      <div className="text-center text-xs text-[#9292A2]">
        BestFit Smart Wardrobe · Know what you own.
      </div>
    </div>
  );
};
