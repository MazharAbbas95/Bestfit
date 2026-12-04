import React, { useRef, useState } from 'react';
import { Check, Crop, RotateCcw, X } from 'lucide-react';
import { CropBoxNormalized } from '../types/bestfit';

interface ManualCropModalProps {
  open: boolean;
  imageDataUrl: string;
  onClose: () => void;
  onApplyCrop: (cropBox: CropBoxNormalized) => void;
}

export const ManualCropModal: React.FC<ManualCropModalProps> = ({
  open,
  imageDataUrl,
  onClose,
  onApplyCrop,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [box, setBox] = useState<CropBoxNormalized>({ x: 0.12, y: 0.1, width: 0.76, height: 0.8 });
  const [dragging, setDragging] = useState(false);
  const [startPt, setStartPt] = useState<{ x: number; y: number } | null>(null);

  if (!open) return null;

  const getRelPoint = (clientX: number, clientY: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0 || rect.height === 0) return { x: 0.5, y: 0.5 };
    return {
      x: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const pt = getRelPoint(e.clientX, e.clientY);
    setDragging(true);
    setStartPt(pt);
    setBox({ x: pt.x, y: pt.y, width: 0.05, height: 0.05 });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging || !startPt) return;
    const pt = getRelPoint(e.clientX, e.clientY);
    const x = Math.min(startPt.x, pt.x);
    const y = Math.min(startPt.y, pt.y);
    const width = Math.max(0.1, Math.abs(pt.x - startPt.x));
    const height = Math.max(0.1, Math.abs(pt.y - startPt.y));
    setBox({
      x: Number(x.toFixed(3)),
      y: Number(y.toFixed(3)),
      width: Number(Math.min(1 - x, width).toFixed(3)),
      height: Number(Math.min(1 - y, height).toFixed(3)),
    });
  };

  const handlePointerUp = () => {
    setDragging(false);
    setStartPt(null);
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white rounded-3xl w-full max-w-lg overflow-hidden border border-[#101329]/15 shadow-2xl">
        <div className="px-5 py-4 flex items-center justify-between border-b border-[#101329]/10">
          <div className="flex items-center gap-2">
            <Crop className="w-4 h-4 text-[#101329]" />
            <div>
              <h3 className="font-display text-base font-bold text-[#101329]">Manual Garment Crop</h3>
              <p className="text-xs text-[#9292A2]">
                Drag a rectangle over the shirt/garment to separate it from cluttered backgrounds.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close crop modal"
            className="p-2 rounded-xl hover:bg-[#F5F4F7] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div
            ref={containerRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            className="relative aspect-square rounded-2xl bg-[#101329] overflow-hidden select-none touch-none cursor-crosshair"
          >
            <img
              src={imageDataUrl}
              alt="Manual crop target"
              className="w-full h-full object-contain pointer-events-none"
            />
            <div
              className="absolute border-2 border-[#C89BE8] bg-[#C89BE8]/15 shadow-[0_0_0_9999px_rgba(16,19,41,0.45)] pointer-events-none"
              style={{
                left: `${box.x * 100}%`,
                top: `${box.y * 100}%`,
                width: `${box.width * 100}%`,
                height: `${box.height * 100}%`,
              }}
            />
          </div>

          <div className="flex items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => setBox({ x: 0.1, y: 0.1, width: 0.8, height: 0.8 })}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#F5F4F7] text-xs font-semibold text-[#101329] cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Box
            </button>
            <button
              type="button"
              onClick={() => {
                onApplyCrop(box);
                onClose();
              }}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] cursor-pointer"
            >
              <Check className="w-4 h-4 text-[#C89BE8]" />
              Reprocess Selected Region
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
