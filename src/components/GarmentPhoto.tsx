import React, { useState } from 'react';
import { Shirt } from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';

interface GarmentPhotoProps {
  garmentId?: string;
  imageRef?: string;
  name: string;
  primaryColorHex?: string;
  preferOriginal?: boolean;
  className?: string;
}

export const GarmentPhoto: React.FC<GarmentPhotoProps> = ({
  garmentId,
  imageRef,
  name,
  primaryColorHex = '#C89BE8',
  preferOriginal = false,
  className = 'w-full h-full object-contain',
}) => {
  const { garmentImages } = useBestFit();
  const [errored, setErrored] = useState(false);

  let resolvedSrc = '';
  if (imageRef?.startsWith('firestore:') && garmentId) {
    const docImg = garmentImages[garmentId];
    if (docImg) {
      resolvedSrc = preferOriginal ? docImg.originalDataUrl : docImg.processedDataUrl;
    }
  } else if (imageRef && (imageRef.startsWith('/') || imageRef.startsWith('data:'))) {
    resolvedSrc = imageRef;
  }

  if (!resolvedSrc || errored) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center bg-[#F5F4F7] text-[#9292A2] p-4 select-none">
        <div
          className="w-12 h-12 rounded-2xl flex items-center justify-center mb-2 border border-[#101329]/10"
          style={{ backgroundColor: `${primaryColorHex}22` }}
        >
          <Shirt className="w-6 h-6" style={{ color: primaryColorHex }} />
        </div>
        <span className="text-xs font-medium text-center text-[#101329]/70 line-clamp-1">
          {name}
        </span>
      </div>
    );
  }

  return (
    <img
      src={resolvedSrc}
      alt={name}
      referrerPolicy="no-referrer"
      onError={() => setErrored(true)}
      className={className}
    />
  );
};
