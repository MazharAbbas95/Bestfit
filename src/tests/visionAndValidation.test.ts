import { describe, expect, it } from 'vitest';
import {
  ciede2000,
  ciede2000Hex,
  computeItaAngle,
  nearestNamedColorLab,
  rgbToLab,
} from '../lib/colorScience';
import {
  analyzeSkinFromPixels,
  assessImageQuality,
  extractDominantColorsFromPixels,
  segmentGarmentPixels,
} from '../lib/imageProcessing';
import {
  mapToControlledColor,
  validateGarmentPrediction,
  validateSkinPrediction,
} from '../lib/predictionValidator';
import { GARMENT_CATEGORIES, resolveCategoryWashThreshold } from '../types/bestfit';

function makeSolidBuffer(
  width: number,
  height: number,
  bg: [number, number, number],
  fg: [number, number, number],
  opts?: { stripe?: [number, number, number]; noisyBg?: boolean; touchEdges?: boolean }
): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4);
  const x0 = opts?.touchEdges ? 0 : Math.floor(width * 0.22);
  const x1 = opts?.touchEdges ? width : Math.floor(width * 0.78);
  const y0 = Math.floor(height * 0.18);
  const y1 = Math.floor(height * 0.85);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const inFg = x >= x0 && x < x1 && y >= y0 && y < y1;
      if (inFg) {
        const useStripe = opts?.stripe && y % 6 < 2;
        const c = useStripe ? opts.stripe! : fg;
        data[idx] = c[0];
        data[idx + 1] = c[1];
        data[idx + 2] = c[2];
      } else if (opts?.noisyBg) {
        const j = ((x * 41 + y * 67) % 160) - 80;
        data[idx] = Math.max(0, Math.min(255, bg[0] + j));
        data[idx + 1] = Math.max(0, Math.min(255, bg[1] - j));
        data[idx + 2] = Math.max(0, Math.min(255, bg[2] + Math.round(j * 0.5)));
      } else {
        data[idx] = bg[0];
        data[idx + 1] = bg[1];
        data[idx + 2] = bg[2];
      }
      data[idx + 3] = 255;
    }
  }
  return data;
}

describe('Perceptual Color Science & Computer Vision Pipeline', () => {
  it('computes exact CIEDE2000 = 0 for identical colors and small ΔE00 for perceptual neighbors', () => {
    expect(ciede2000Hex('#182040', '#182040')).toBe(0);
    const navyClose = ciede2000(rgbToLab(24, 32, 64), rgbToLab(28, 36, 70));
    const navyVsOrange = ciede2000Hex('#182040', '#B85A3F');
    expect(navyClose).toBeLessThan(4);
    expect(navyVsOrange).toBeGreaterThan(35);
  });

  it('maps raw RGB to nearest 18-color palette entry using CIEDE2000', () => {
    expect(nearestNamedColorLab(25, 34, 65).name).toBe('Midnight Navy');
    expect(nearestNamedColorLab(235, 226, 209).name).toBe('Cream');
    expect(nearestNamedColorLab(198, 152, 228).name).toBe('Lavender');
  });

  it('assesses low-light, low-resolution, and overexposed image quality accurately', () => {
    const dim = makeSolidBuffer(128, 128, [12, 12, 14], [22, 24, 20]);
    const dimReport = assessImageQuality(dim, 128, 128);
    expect(dimReport.meanLuminance).toBeLessThan(38);
    expect(dimReport.warnings.some((w) => w.toLowerCase().includes('low-light'))).toBe(true);

    const tiny = makeSolidBuffer(48, 48, [240, 240, 240], [20, 30, 60]);
    const tinyReport = assessImageQuality(tiny, 48, 48);
    expect(tinyReport.qualityOk).toBe(false);
  });

  it('handles normal studio scenes cleanly and refuses fake segmentation on white-on-white / black-on-dark / cluttered scenes', () => {
    const clean = makeSolidBuffer(64, 64, [245, 244, 247], [24, 32, 64]);
    const cleanSeg = segmentGarmentPixels(clean, 64, 64);
    expect(cleanSeg.segmentationStatus).toBe('success');
    expect(cleanSeg.removedRatio).toBeGreaterThan(0.3);

    const whiteOnWhite = makeSolidBuffer(64, 64, [255, 255, 255], [248, 248, 250]);
    const wowSeg = segmentGarmentPixels(whiteOnWhite, 64, 64);
    expect(wowSeg.segmentationStatus).toBe('failed');
    expect(wowSeg.failureReason).toBeTruthy();

    const blackOnDark = makeSolidBuffer(64, 64, [16, 17, 20], [21, 22, 27]);
    const bodSeg = segmentGarmentPixels(blackOnDark, 64, 64);
    expect(bodSeg.segmentationStatus).toBe('failed');

    const complexBg = makeSolidBuffer(64, 64, [145, 130, 120], [40, 76, 59], { noisyBg: true });
    const complexSeg = segmentGarmentPixels(complexBg, 64, 64);
    expect(complexSeg.segmentationStatus).toBe('failed');

    const edgeTouch = makeSolidBuffer(64, 64, [247, 247, 250], [136, 180, 227], {
      touchEdges: true,
    });
    const edgeSeg = segmentGarmentPixels(edgeTouch, 64, 64);
    expect(['failed', 'low_contrast_warning']).toContain(edgeSeg.segmentationStatus);
    expect(edgeSeg.failureReason).toBeTruthy();
  });

  it('extracts primary and secondary colors via CIELAB k-means clustering on striped multicolor garments', () => {
    const striped = makeSolidBuffer(64, 64, [245, 244, 247], [24, 32, 64], {
      stripe: [200, 155, 232],
    });
    const seg = segmentGarmentPixels(striped, 64, 64);
    const colors = extractDominantColorsFromPixels(striped, 64, 64, seg.bgMask, false);
    expect(colors.primaryColor.name).toBe('Midnight Navy');
    expect(colors.secondaryColorNames).toContain('Lavender');
    expect(colors.patternEntropyHint).toBeGreaterThan(0.5);
  });

  it('computes YCbCr + CIELAB skin undertone & flags strong ambient color cast', () => {
    const makeFace = (skin: [number, number, number], bg: [number, number, number]) =>
      makeSolidBuffer(48, 48, bg, skin);

    const warmRes = analyzeSkinFromPixels(makeFace([224, 178, 128], [235, 235, 235]), 48, 48);
    expect(warmRes.undertone).toBe('warm');
    expect(warmRes.lightingReport.lightingOk).toBe(true);

    const coolRes = analyzeSkinFromPixels(makeFace([225, 176, 178], [235, 235, 235]), 48, 48);
    expect(coolRes.undertone).toBe('cool');

    const tintedCast = analyzeSkinFromPixels(makeFace([222, 175, 174], [255, 175, 65]), 48, 48);
    expect(tintedCast.lightingReport.lightingOk).toBe(false);
    expect(tintedCast.lightingReport.uncertaintyReasons.length).toBeGreaterThan(0);
    expect(computeItaAngle({ L: 68, a: 8, b: 14 })).toBeGreaterThan(40);
  });
});

describe('Gemini Prediction Schema Validation & Controlled Taxonomy', () => {
  it('accepts and preserves every canonical garment category', () => {
    for (const category of GARMENT_CATEGORIES) {
      const result = validateGarmentPrediction({
        name: `${category} item`,
        category,
        primaryColor: 'Navy',
        primaryColorHex: '#182040',
        formality: 'Casual',
        seasons: ['All-Season'],
        confidence: 0.8,
      });

      expect(result.valid, category).toBe(true);
      expect(result.attributes?.category, category).toBe(category);
    }
  });

  it('rejects malformed or missing-field payloads cleanly', () => {
    expect(validateGarmentPrediction(null).valid).toBe(false);
    expect(validateGarmentPrediction([]).valid).toBe(false);
    expect(validateGarmentPrediction({ category: 'Shirts' }).valid).toBe(false);
    expect(validateGarmentPrediction({ name: 'Shirt' }).valid).toBe(false);
  });

  it('normalizes synonyms to controlled palette/patterns and preserves Unknown fabric without hallucination', () => {
    const res = validateGarmentPrediction({
      name: 'Tailored Oxford',
      category: 'Shirts',
      primaryColor: 'ivory',
      primaryColorHex: '#EDE4D3',
      pattern: 'classic plaid',
      fabricType: '',
      fabricWeight: 'unknown',
      formality: 'Smart Casual',
      seasons: ['Spring'],
      confidence: 0.88,
    });

    expect(res.valid).toBe(true);
    expect(res.validationStatus).toBe('corrected');
    expect(res.attributes?.primaryColor).toBe('Cream');
    expect(res.attributes?.pattern).toBe('Checked / Plaid');
    expect(res.attributes?.fabricType).toBe('Unknown');
    expect(res.attributes?.fabricWeight).toBe('unknown');
    expect(mapToControlledColor('dark blue', '').name).toBe('Midnight Navy');
  });

  it('keeps recognized model garment types as subcategories instead of replacing them with Other', () => {
    const blazer = validateGarmentPrediction({
      name: 'Navy Blazer',
      category: 'Blazer',
      primaryColor: 'Navy',
      primaryColorHex: '#182040',
      pattern: 'plain color',
      fabricType: 'Wool',
      fabricWeight: 'medium',
      formality: 'Business',
      seasons: ['Autumn'],
      confidence: 0.88,
    });
    const shorts = validateGarmentPrediction({
      name: 'Blue Shorts',
      category: 'Shorts',
      primaryColor: 'Blue',
      primaryColorHex: '#315B89',
      pattern: 'Solid',
      fabricType: 'Cotton',
      fabricWeight: 'light',
      formality: 'Casual',
      seasons: ['Summer'],
      confidence: 0.82,
    });

    expect(blazer.attributes?.category).toBe('Jackets');
    expect(blazer.attributes?.subcategory).toBe('Blazer');
    expect(blazer.attributes?.pattern).toBe('Solid');
    expect(shorts.attributes?.category).toBe('Trousers');
    expect(shorts.attributes?.subcategory).toBe('Shorts');
  });

  it('rejects invalid undertone labels and caps skin undertone confidence at 0.90', () => {
    expect(validateSkinPrediction({ undertone: 'olive-blue' }).valid).toBe(false);
    const valid = validateSkinPrediction({
      undertone: 'cool',
      contrastLevel: 'high',
      confidence: 0.99,
      recommendedColors: ['Midnight Navy', 'Lavender'],
      avoidColors: ['Mustard'],
      notes: 'Cool neutral skin tone observed.',
    });
    expect(valid.valid).toBe(true);
    expect(valid.data?.confidence).toBe(0.9);
    expect(valid.correctionsApplied.length).toBeGreaterThan(0);
  });

  it('preserves and sanitizes custom ML color metadata fields in validateGarmentPrediction', () => {
    const res = validateGarmentPrediction({
      name: 'Sky Blue Oxford Shirt',
      category: 'Shirts',
      subcategory: 'Casual Shirt',
      primaryColor: 'Sky Blue',
      primaryColorHex: '#7FB3E6',
      secondaryColors: ['White', 'Sky Blue'],
      pattern: 'Solid',
      fabricType: 'Unknown',
      fabricWeight: 'unknown',
      formality: 'Smart Casual',
      seasons: ['Spring', 'Summer'],
      confidence: 0.89,
      colorModelVersion: 'bestfit-color-classifier-v1',
      colorMethod: 'custom_ml',
      colorConfidence: 0.94,
      colorPredictedAt: '2026-11-29T07:00:00Z',
      colorReviewRequired: false,
      colorReviewReason: null,
      predictedCanonicalColor: 'Blue',
      classProbabilities: {
        Blue: 0.941234,
        White: 0.0412,
        Grey: 0.0175,
      },
      secondaryColorDetails: [
        {
          name: 'White',
          bestfitName: 'White',
          hex: '#ffffff',
          percentage: 14.56,
        },
      ],
    });

    expect(res.valid).toBe(true);
    expect(res.attributes?.colorModelVersion).toBe('bestfit-color-classifier-v1');
    expect(res.attributes?.colorMethod).toBe('custom_ml');
    expect(res.attributes?.colorConfidence).toBe(0.94);
    expect(res.attributes?.colorReviewRequired).toBe(false);
    expect(res.attributes?.colorReviewReason).toBeNull();
    expect(res.attributes?.predictedCanonicalColor).toBe('Blue');
    expect(res.attributes?.classProbabilities?.Blue).toBe(0.9412);
    expect(res.attributes?.secondaryColorDetails?.[0]?.hex).toBe('#FFFFFF');
    expect(res.attributes?.secondaryColorDetails?.[0]?.percentage).toBe(14.6);
    expect(res.attributes?.secondaryColors).toEqual(['White']);
  });

  it('keeps non-washable Shoes and Accessories at washAfterWears=0 and ignores legacy 20/15 defaults', () => {
    expect(resolveCategoryWashThreshold('Shoes', { Shoes: 20, Accessories: 15 })).toBe(0);
    expect(resolveCategoryWashThreshold('Accessories', { Shoes: 20, Accessories: 15 })).toBe(0);
    expect(resolveCategoryWashThreshold('Shirts', { Shirts: 2 })).toBe(2);

    const watchRes = validateGarmentPrediction({
      name: 'Silver Watch',
      category: 'Accessories',
      primaryColor: 'Slate Grey',
      primaryColorHex: '#6E7485',
      pattern: 'Solid',
      fabricType: 'Unknown',
      fabricWeight: 'unknown',
      formality: 'Business',
      seasons: ['All-Season'],
      confidence: 0.85,
      washAfterWears: 15,
    });
    expect(watchRes.valid).toBe(true);
    expect(watchRes.attributes?.category).toBe('Accessories');
    expect(watchRes.attributes?.washAfterWears).toBe(0);

    const shoeRes = validateGarmentPrediction({
      name: 'Leather Loafers',
      category: 'Shoes',
      primaryColor: 'Brown',
      primaryColorHex: '#6B4631',
      pattern: 'Solid',
      fabricType: 'Leather',
      fabricWeight: 'medium',
      formality: 'Business',
      seasons: ['All-Season'],
      confidence: 0.86,
      washAfterWears: 20,
    });
    expect(shoeRes.valid).toBe(true);
    expect(shoeRes.attributes?.category).toBe('Shoes');
    expect(shoeRes.attributes?.washAfterWears).toBe(0);
  });
});

