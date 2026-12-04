import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || 'An unexpected error occurred.',
    };
  }

  componentDidCatch(error: Error) {
    console.error('BestFit ErrorBoundary caught:', error);
  }

  render() {
    if (this.state.hasError) {
      let friendly = 'Something interrupted this view. Your wardrobe data remains safely stored.';
      if (this.state.message.includes('Missing or insufficient permissions')) {
        friendly = 'Access verification failed for this request. Please ensure you are signed in with a verified account.';
      }
      return (
        <div className="min-h-screen bg-[#F5F4F7] flex items-center justify-center p-6">
          <div className="max-w-md w-full bg-white rounded-3xl p-8 border border-[#101329]/10 shadow-sm text-center">
            <div className="w-12 h-12 rounded-2xl bg-[#E5D5F0] text-[#101329] flex items-center justify-center mx-auto mb-4">
              <AlertTriangle className="w-6 h-6" />
            </div>
            <h2 className="text-xl font-bold text-[#101329]">Unable to load this section</h2>
            <p className="mt-2 text-sm text-[#9292A2] leading-relaxed">{friendly}</p>
            <button
              onClick={() => window.location.reload()}
              className="mt-6 inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-[#101329] text-white text-sm font-medium hover:bg-[#171A32] transition-colors cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
              Reload BestFit
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
