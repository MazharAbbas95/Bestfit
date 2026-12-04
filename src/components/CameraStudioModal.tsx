import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, Check, RefreshCw, RotateCcw, SwitchCamera, X } from 'lucide-react';

interface CameraStudioModalProps {
  open: boolean;
  title?: string;
  subtitle?: string;
  defaultFacingMode?: 'environment' | 'user';
  onClose: () => void;
  onConfirmCapture: (file: File, dataUrl: string) => void;
}

export const CameraStudioModal: React.FC<CameraStudioModalProps> = ({
  open,
  title = 'Live Camera Capture',
  subtitle = 'Frame clearly in even lighting, capture, and review before processing.',
  defaultFacingMode = 'environment',
  onClose,
  onConfirmCapture,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [facingMode, setFacingMode] = useState<'environment' | 'user'>(defaultFacingMode);
  const [capturedUrl, setCapturedUrl] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startCamera = useCallback(
    async (mode: 'environment' | 'user') => {
      stopStream();
      setErrorMsg(null);
      setStarting(true);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setErrorMsg('Live browser camera API is not available in this browser. Use Upload Photo instead.');
        setStarting(false);
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: mode },
            width: { ideal: 1280 },
            height: { ideal: 960 },
          },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => undefined);
        }
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Camera permission denied or no camera device detected.';
        setErrorMsg(`Unable to access camera (${msg}). You can grant permission or upload a photo.`);
      } finally {
        setStarting(false);
      }
    },
    [stopStream]
  );

  useEffect(() => {
    if (!open) {
      stopStream();
      setCapturedUrl(null);
      setErrorMsg(null);
      return;
    }
    setFacingMode(defaultFacingMode);
    if (!capturedUrl) {
      void startCamera(defaultFacingMode);
    }
    return () => {
      stopStream();
    };
  }, [open, defaultFacingMode, startCamera, stopStream]);

  if (!open) return null;

  const handleToggleCamera = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(next);
    setCapturedUrl(null);
    void startCamera(next);
  };

  const handleCapture = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth < 16 || video.videoHeight < 16) return;

    const canvas = document.createElement('canvas');
    const maxDim = 1024;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
    setCapturedUrl(dataUrl);
    stopStream();
  };

  const handleRetake = () => {
    setCapturedUrl(null);
    void startCamera(facingMode);
  };

  const handleUsePhoto = async () => {
    if (!capturedUrl) return;
    const res = await fetch(capturedUrl);
    const blob = await res.blob();
    const file = new File([blob], `camera-capture-${Date.now()}.jpg`, { type: 'image/jpeg' });
    stopStream();
    onConfirmCapture(file, capturedUrl);
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-[#101329] text-white rounded-3xl w-full max-w-xl overflow-hidden border border-white/10 shadow-2xl">
        <div className="px-5 py-4 flex items-center justify-between border-b border-white/10">
          <div>
            <h3 className="font-display text-base font-bold">{title}</h3>
            <p className="text-xs text-white/65">{subtitle}</p>
          </div>
          <button
            type="button"
            onClick={() => {
              stopStream();
              onClose();
            }}
            aria-label="Close camera"
            className="p-2 rounded-xl bg-white/10 hover:bg-white/20 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div className="relative aspect-[4/3] rounded-2xl bg-black overflow-hidden flex items-center justify-center">
            {capturedUrl ? (
              <img src={capturedUrl} alt="Captured preview" className="w-full h-full object-contain" />
            ) : errorMsg ? (
              <div className="p-6 text-center space-y-3">
                <p className="text-xs text-rose-300 leading-relaxed">{errorMsg}</p>
                <button
                  type="button"
                  onClick={() => startCamera(facingMode)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white/10 text-xs font-semibold hover:bg-white/20 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Retry Camera
                </button>
              </div>
            ) : (
              <>
                <video
                  ref={videoRef}
                  playsInline
                  muted
                  autoPlay
                  className="w-full h-full object-cover"
                />
                {starting && (
                  <div className="absolute inset-0 bg-black/60 flex items-center justify-center text-xs text-white/80">
                    Starting camera…
                  </div>
                )}
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            {!capturedUrl ? (
              <>
                <button
                  type="button"
                  onClick={handleToggleCamera}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/10 text-xs font-semibold hover:bg-white/15 cursor-pointer"
                >
                  <SwitchCamera className="w-4 h-4 text-[#C89BE8]" />
                  {facingMode === 'environment' ? 'Switch to Front' : 'Switch to Rear'}
                </button>
                <button
                  type="button"
                  disabled={Boolean(errorMsg) || starting}
                  onClick={handleCapture}
                  className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-[#C89BE8] text-[#101329] text-xs font-bold hover:bg-[#E5D5F0] disabled:opacity-40 cursor-pointer"
                >
                  <Camera className="w-4 h-4" />
                  Capture Photo
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleRetake}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/10 text-xs font-semibold hover:bg-white/15 cursor-pointer"
                >
                  <RotateCcw className="w-4 h-4" />
                  Retake Photo
                </button>
                <button
                  type="button"
                  onClick={handleUsePhoto}
                  className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-[#C89BE8] text-[#101329] text-xs font-bold hover:bg-[#E5D5F0] cursor-pointer"
                >
                  <Check className="w-4 h-4" />
                  Process Photo
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
