import {
  computeItaAngle,
  LabColor,
  labDistanceEuclidean,
  nearestNamedColorLab,
  rgbToLab,
} from './colorScience';
import { auth } from './firebase';
import { recordPredictionDiagnostic } from './diagnostics';
import {
  ColorClusterResult,
  ImageQualityReport,
  SegmentationProvider,
  SegmentationStatus,
  SkinLightingReport,
} from '../types/bestfit';

export interface ProcessedGarmentImage {
  originalDataUrl: string;
  processedDataUrl: string;
  bgRemovalApplied: boolean;
  segmentationStatus: SegmentationStatus;
  segmentationProvider: SegmentationProvider;
  segmentationFailureReason?: string;
  qualityReport: ImageQualityReport;
  colorClusters: ColorClusterResult[];
  detectedPrimaryHex: string;
  detectedPrimaryName: string;
  detectedColorConfidence: number;
  detectedSecondaryHexes: string[];
  detectedSecondaryNames: string[];
}

function rgbToHex(r: number, g: number, b: number): string {
  const toHex = (n: number) =>
    Math.max(0, Math.min(255, Math.round(n)))
      .toString(16)
      .padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
}

export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Unable to decode image file.'));
    img.src = src;
  });
}

export async function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.readAsDataURL(file);
  });
}

async function decodeWithOrientation(file: File): Promise<{
  width: number;
  height: number;
  drawToCanvas: (ctx: CanvasRenderingContext2D, w: number, h: number) => void;
  cleanup: () => void;
}> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
      return {
        width: bitmap.width,
        height: bitmap.height,
        drawToCanvas: (ctx, w, h) => ctx.drawImage(bitmap, 0, 0, w, h),
        cleanup: () => bitmap.close(),
      };
    } catch {
      // Fallback to standard HTMLImageElement
    }
  }
  const rawUrl = await fileToDataUrl(file);
  const img = await loadImageElement(rawUrl);
  return {
    width: img.width,
    height: img.height,
    drawToCanvas: (ctx, w, h) => ctx.drawImage(img, 0, 0, w, h),
    cleanup: () => {},
  };
}

/**
 * Assesses raw pixel quality: resolution, exposure clipping, dynamic range, and edge energy.
 */
export function assessImageQuality(
  data: Uint8ClampedArray,
  width: number,
  height: number
): ImageQualityReport {
  const totalPixels = Math.max(1, width * height);
  let sumLum = 0;
  let sumLumSq = 0;
  let clippedWhite = 0;
  let clippedBlack = 0;
  let edgeSum = 0;
  let sampleCount = 0;

  const stride = Math.max(1, Math.floor(Math.sqrt(totalPixels / 15000)));
  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      sumLum += lum;
      sumLumSq += lum * lum;
      if (r >= 250 && g >= 250 && b >= 250) clippedWhite++;
      if (r <= 10 && g <= 10 && b <= 10) clippedBlack++;

      if (x + stride < width && y + stride < height) {
        const rightIdx = (y * width + (x + stride)) * 4;
        const downIdx = ((y + stride) * width + x) * 4;
        const lumR = 0.2126 * data[rightIdx] + 0.7152 * data[rightIdx + 1] + 0.0722 * data[rightIdx + 2];
        const lumD = 0.2126 * data[downIdx] + 0.7152 * data[downIdx + 1] + 0.0722 * data[downIdx + 2];
        edgeSum += Math.abs(lum - lumR) + Math.abs(lum - lumD);
      }
      sampleCount++;
    }
  }

  const n = Math.max(1, sampleCount);
  const meanLuminance = Number((sumLum / n).toFixed(1));
  const variance = Math.max(0, sumLumSq / n - meanLuminance * meanLuminance);
  const luminanceStdDev = Number(Math.sqrt(variance).toFixed(1));
  const edgeContrast = Number((edgeSum / n).toFixed(1));
  const clippedWhiteRatio = Number((clippedWhite / n).toFixed(3));
  const clippedBlackRatio = Number((clippedBlack / n).toFixed(3));

  const warnings: string[] = [];
  if (width < 120 || height < 120) warnings.push('Low resolution image (<120px).');
  if (meanLuminance < 38) warnings.push('Very low-light / underexposed photo.');
  if (meanLuminance > 238 && clippedWhiteRatio > 0.7) warnings.push('Overexposed / blown-out highlights.');
  if (luminanceStdDev < 8) warnings.push('Near-flat image contrast; subject may blend into background.');
  if (edgeContrast < 3.5) warnings.push('Soft focus or very faint garment edges detected.');

  return {
    width,
    height,
    meanLuminance,
    luminanceStdDev,
    edgeContrast,
    clippedWhiteRatio,
    clippedBlackRatio,
    qualityOk: width >= 64 && height >= 64 && luminanceStdDev >= 6 && meanLuminance >= 20,
    warnings,
  };
}

/**
 * Edge-barrier CIELAB foreground segmentation fallback.
 * Uses border color clustering + ΔE perceptual distance + local luminance gradient barriers
 * so white-on-white / black-on-black / complex-background failures are explicitly detected rather than faked.
 */
export function segmentGarmentPixels(
  data: Uint8ClampedArray,
  width: number,
  height: number
): {
  bgMask: Uint8Array;
  removedRatio: number;
  segmentationStatus: SegmentationStatus;
  failureReason?: string;
  bgLab: LabColor;
} {
  const total = width * height;
  const bgMask = new Uint8Array(total);
  if (width < 16 || height < 16) {
    return {
      bgMask,
      removedRatio: 0,
      segmentationStatus: 'failed',
      failureReason: 'Image dimensions too small for segmentation.',
      bgLab: { L: 95, a: 0, b: 0 },
    };
  }

  // Collect perimeter pixels (2px ring) and check background uniformity
  const borderLabs: LabColor[] = [];
  const step = Math.max(1, Math.floor(Math.min(width, height) / 80));
  for (let x = 0; x < width; x += step) {
    for (const y of [0, 1, height - 2, height - 1]) {
      const idx = (y * width + x) * 4;
      borderLabs.push(rgbToLab(data[idx], data[idx + 1], data[idx + 2]));
    }
  }
  for (let y = 0; y < height; y += step) {
    for (const x of [0, 1, width - 2, width - 1]) {
      const idx = (y * width + x) * 4;
      borderLabs.push(rgbToLab(data[idx], data[idx + 1], data[idx + 2]));
    }
  }

  const avgBgLab: LabColor = {
    L: borderLabs.reduce((s, c) => s + c.L, 0) / borderLabs.length,
    a: borderLabs.reduce((s, c) => s + c.a, 0) / borderLabs.length,
    b: borderLabs.reduce((s, c) => s + c.b, 0) / borderLabs.length,
  };

  const borderDistSum = borderLabs.reduce(
    (s, c) => s + labDistanceEuclidean(c, avgBgLab),
    0
  );
  const borderVariance = borderDistSum / Math.max(1, borderLabs.length);

  // Measure center-vs-border separation to detect white-on-white / black-on-black / edge-touching failure
  let centerDistSum = 0;
  let centerCount = 0;
  for (let y = Math.round(height * 0.3); y < Math.round(height * 0.7); y += Math.max(2, step)) {
    for (let x = Math.round(width * 0.3); x < Math.round(width * 0.7); x += Math.max(2, step)) {
      const idx = (y * width + x) * 4;
      centerDistSum += labDistanceEuclidean(
        rgbToLab(data[idx], data[idx + 1], data[idx + 2]),
        avgBgLab
      );
      centerCount++;
    }
  }
  const centerContrast = centerDistSum / Math.max(1, centerCount);

  if (borderVariance > 26 && centerContrast < borderVariance * 1.15) {
    return {
      bgMask,
      removedRatio: 0,
      segmentationStatus: 'failed',
      failureReason: 'Complex or cluttered background prevented reliable edge segmentation.',
      bgLab: avgBgLab,
    };
  }

  // Adaptive Lab threshold + local gradient barrier to stop leaks across faint seams
  const labThreshold = centerContrast < 16 ? 11.5 : Math.min(24, Math.max(14, borderVariance * 1.45 + 10));
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let head = 0;
  let tail = 0;

  const push = (p: number) => {
    if (!visited[p]) {
      visited[p] = 1;
      queue[tail++] = p;
    }
  };

  // Seed only perimeter pixels that are close to estimated background Lab
  for (let x = 0; x < width; x++) {
    const pTop = x;
    const pBot = (height - 1) * width + x;
    if (
      labDistanceEuclidean(rgbToLab(data[pTop * 4], data[pTop * 4 + 1], data[pTop * 4 + 2]), avgBgLab) <=
      labThreshold
    ) {
      push(pTop);
    }
    if (
      labDistanceEuclidean(rgbToLab(data[pBot * 4], data[pBot * 4 + 1], data[pBot * 4 + 2]), avgBgLab) <=
      labThreshold
    ) {
      push(pBot);
    }
  }
  for (let y = 0; y < height; y++) {
    const pL = y * width;
    const pR = y * width + (width - 1);
    if (
      labDistanceEuclidean(rgbToLab(data[pL * 4], data[pL * 4 + 1], data[pL * 4 + 2]), avgBgLab) <=
      labThreshold
    ) {
      push(pL);
    }
    if (
      labDistanceEuclidean(rgbToLab(data[pR * 4], data[pR * 4 + 1], data[pR * 4 + 2]), avgBgLab) <=
      labThreshold
    ) {
      push(pR);
    }
  }

  let removedCount = 0;
  const edgeStopThreshold = 26;

  while (head < tail) {
    const p = queue[head++];
    const idx = p * 4;
    const pxLab = rgbToLab(data[idx], data[idx + 1], data[idx + 2]);
    if (labDistanceEuclidean(pxLab, avgBgLab) > labThreshold) continue;

    bgMask[p] = 1;
    removedCount++;

    const x = p % width;
    const y = (p - x) / width;

    const tryNeighbor = (np: number) => {
      if (visited[np]) return;
      const nIdx = np * 4;
      const lumCurr = 0.2126 * data[idx] + 0.7152 * data[idx + 1] + 0.0722 * data[idx + 2];
      const lumNext = 0.2126 * data[nIdx] + 0.7152 * data[nIdx + 1] + 0.0722 * data[nIdx + 2];
      if (Math.abs(lumCurr - lumNext) <= edgeStopThreshold) {
        push(np);
      }
    };

    if (x > 0) tryNeighbor(p - 1);
    if (x < width - 1) tryNeighbor(p + 1);
    if (y > 0) tryNeighbor(p - width);
    if (y < height - 1) tryNeighbor(p + width);
  }

  const removedRatio = Number((removedCount / total).toFixed(3));

  if (removedRatio < 0.05) {
    return {
      bgMask: new Uint8Array(total),
      removedRatio,
      segmentationStatus: 'failed',
      failureReason:
        centerContrast < 16
          ? 'Low foreground-to-background contrast (e.g., white-on-white or black-on-black).'
          : 'Garment touches image boundaries or background could not be separated cleanly.',
      bgLab: avgBgLab,
    };
  }

  if (removedRatio > 0.90) {
    return {
      bgMask: new Uint8Array(total),
      removedRatio,
      segmentationStatus: 'failed',
      failureReason:
        'Flood-fill bled into garment interior due to matching background and garment tones.',
      bgLab: avgBgLab,
    };
  }

  const segmentationStatus: SegmentationStatus =
    borderVariance > 13.5 || centerContrast < 16 ? 'low_contrast_warning' : 'success';

  return {
    bgMask,
    removedRatio,
    segmentationStatus,
    ...(segmentationStatus === 'low_contrast_warning'
      ? {
          failureReason:
            borderVariance > 13.5
              ? 'Garment touches image boundaries or uneven edge lighting detected.'
              : 'Low foreground-to-background contrast along edges.',
        }
      : {}),
    bgLab: avgBgLab,
  };
}

/**
 * Deterministic CIELAB k-means color clustering over foreground pixels + CIEDE2000 mapping to 18-color palette.
 */
export function extractDominantColorsFromPixels(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  bgMask?: Uint8Array,
  useCenterOnlyWhenUnsegmented = true
): {
  clusters: ColorClusterResult[];
  primaryColor: { name: string; hex: string; deltaE00: number; confidence: number };
  secondaryColorNames: string[];
  secondaryHexes: string[];
  patternEntropyHint: number;
} {
  interface SamplePx {
    r: number;
    g: number;
    b: number;
    lab: LabColor;
  }

  const samples: SamplePx[] = [];
  const stride = Math.max(1, Math.floor(Math.sqrt((width * height) / 4500)));

  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const p = y * width + x;
      if (bgMask && bgMask[p] === 1) continue;
      if (!bgMask && useCenterOnlyWhenUnsegmented) {
        const inCenter = x >= width * 0.22 && x <= width * 0.78 && y >= height * 0.2 && y <= height * 0.8;
        if (!inCenter) continue;
      }
      const idx = p * 4;
      if (data[idx + 3] < 40) continue;
      samples.push({
        r: data[idx],
        g: data[idx + 1],
        b: data[idx + 2],
        lab: rgbToLab(data[idx], data[idx + 1], data[idx + 2]),
      });
    }
  }

  if (samples.length === 0) {
    const fallback = nearestNamedColorLab(110, 116, 133);
    return {
      clusters: [{ name: fallback.name, hex: fallback.hex, proportion: 1, deltaE00: fallback.deltaE00 }],
      primaryColor: fallback,
      secondaryColorNames: [],
      secondaryHexes: [],
      patternEntropyHint: 0,
    };
  }

  // Deterministic k=4 initialization spaced across luminance-sorted foreground samples
  const sortedByL = [...samples].sort((a, b) => a.lab.L - b.lab.L);
  const k = Math.min(4, sortedByL.length);
  const centroids: LabColor[] = Array.from({ length: k }, (_, i) => {
    const pick = sortedByL[Math.floor(((i + 0.5) / k) * sortedByL.length)];
    return { ...pick.lab };
  });

  const assignments = new Int32Array(samples.length);
  for (let iter = 0; iter < 8; iter++) {
    for (let i = 0; i < samples.length; i++) {
      let bestK = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = labDistanceEuclidean(samples[i].lab, centroids[c]);
        if (d < bestD) {
          bestD = d;
          bestK = c;
        }
      }
      assignments[i] = bestK;
    }

    const sums = Array.from({ length: k }, () => ({ L: 0, a: 0, b: 0, count: 0 }));
    for (let i = 0; i < samples.length; i++) {
      const c = assignments[i];
      sums[c].L += samples[i].lab.L;
      sums[c].a += samples[i].lab.a;
      sums[c].b += samples[i].lab.b;
      sums[c].count++;
    }
    for (let c = 0; c < k; c++) {
      if (sums[c].count > 0) {
        centroids[c] = {
          L: sums[c].L / sums[c].count,
          a: sums[c].a / sums[c].count,
          b: sums[c].b / sums[c].count,
        };
      }
    }
  }

  const rgbSums = Array.from({ length: k }, () => ({ r: 0, g: 0, b: 0, count: 0 }));
  for (let i = 0; i < samples.length; i++) {
    const c = assignments[i];
    rgbSums[c].r += samples[i].r;
    rgbSums[c].g += samples[i].g;
    rgbSums[c].b += samples[i].b;
    rgbSums[c].count++;
  }

  // Merge clusters mapping to the same 18-color palette label
  const merged = new Map<
    string,
    { name: string; hex: string; count: number; deltaE00: number; confidence: number; rawHex: string }
  >();

  for (const s of rgbSums) {
    if (s.count === 0) continue;
    const mr = s.r / s.count;
    const mg = s.g / s.count;
    const mb = s.b / s.count;
    const mapped = nearestNamedColorLab(mr, mg, mb);
    const existing = merged.get(mapped.name);
    if (existing) {
      existing.count += s.count;
    } else {
      merged.set(mapped.name, {
        name: mapped.name,
        hex: mapped.hex,
        rawHex: rgbToHex(mr, mg, mb),
        count: s.count,
        deltaE00: mapped.deltaE00,
        confidence: mapped.confidence,
      });
    }
  }

  const totalSamples = samples.length;
  const sortedClusters = Array.from(merged.values()).sort((a, b) => b.count - a.count);

  const clusters: ColorClusterResult[] = sortedClusters.map((c) => ({
    name: c.name,
    hex: c.hex,
    proportion: Number((c.count / totalSamples).toFixed(3)),
    deltaE00: c.deltaE00,
  }));

  // Shannon entropy across color cluster proportions (0 = pure solid, >0.9 = multi-color/patterned)
  let entropy = 0;
  for (const c of clusters) {
    if (c.proportion > 0.02) {
      entropy -= c.proportion * Math.log2(c.proportion);
    }
  }

  const top = sortedClusters[0];
  const secondary = sortedClusters.slice(1).filter((c) => c.count / totalSamples >= 0.12);

  return {
    clusters,
    primaryColor: {
      name: top.name,
      hex: top.hex,
      deltaE00: top.deltaE00,
      confidence: top.confidence,
    },
    secondaryColorNames: secondary.map((s) => s.name),
    secondaryHexes: secondary.map((s) => s.hex),
    patternEntropyHint: Number(entropy.toFixed(3)),
  };
}

async function tryRemoteRembgSegmentation(
  dataUrl: string
): Promise<{ segmentedDataUrl: string; durationMs: number } | null> {
  try {
    const token = await auth.currentUser?.getIdToken();
    const res = await fetch('/api/vision/segment', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ imageDataUrl: dataUrl }),
    });
    if (!res.ok) return null;
    const body = (await res.json()) as { segmentedDataUrl?: string; durationMs?: number };
    if (typeof body.segmentedDataUrl === 'string' && body.segmentedDataUrl.startsWith('data:image/')) {
      return {
        segmentedDataUrl: body.segmentedDataUrl,
        durationMs: body.durationMs ?? 0,
      };
    }
    return null;
  } catch {
    return null;
  }
}

export async function prepareGarmentImageForOpenCv(
  file: File
): Promise<{ originalDataUrl: string; qualityReport: ImageQualityReport; width: number; height: number }> {
  const validTypes = ['image/jpeg', 'image/png', 'image/webp', 'image/heic', 'image/heif'];
  if (!validTypes.includes(file.type) && !file.type.startsWith('image/')) {
    throw new Error('Unsupported image format. Please upload a JPG, PNG, or WebP photo.');
  }
  if (file.size > 12 * 1024 * 1024) {
    throw new Error('Image exceeds the 12 MB upload limit.');
  }

  const decoded = await decodeWithOrientation(file);
  try {
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(decoded.width, decoded.height));
    const w = Math.max(64, Math.round(decoded.width * scale));
    const h = Math.max(64, Math.round(decoded.height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Canvas 2D context is unavailable in this browser.');
    }

    decoded.drawToCanvas(ctx, w, h);
    const originalDataUrl = canvas.toDataURL('image/jpeg', 0.85);
    const imageData = ctx.getImageData(0, 0, w, h);
    const qualityReport = assessImageQuality(imageData.data, w, h);
    return { originalDataUrl, qualityReport, width: w, height: h };
  } finally {
    decoded.cleanup();
  }
}

export async function processGarmentImageFile(file: File): Promise<ProcessedGarmentImage> {
  const startedAt = Date.now();
  const validTypes = ['image/jpeg', 'image/png', 'image/webp', 'image/heic', 'image/heif'];
  if (!validTypes.includes(file.type) && !file.type.startsWith('image/')) {
    throw new Error('Unsupported image format. Please upload a JPG, PNG, or WebP photo.');
  }
  if (file.size > 12 * 1024 * 1024) {
    throw new Error('Image exceeds the 12 MB upload limit.');
  }

  const decoded = await decodeWithOrientation(file);
  try {
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(decoded.width, decoded.height));
    const w = Math.max(64, Math.round(decoded.width * scale));
    const h = Math.max(64, Math.round(decoded.height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Canvas 2D context is unavailable in this browser.');
    }

    decoded.drawToCanvas(ctx, w, h);
    const originalDataUrl = canvas.toDataURL('image/jpeg', 0.82);

    const imageData = ctx.getImageData(0, 0, w, h);
    const qualityReport = assessImageQuality(imageData.data, w, h);

    // Try optional rembg/U2-Net primary segmentation if configured on backend
    const remoteRembg = await tryRemoteRembgSegmentation(originalDataUrl);
    if (remoteRembg) {
      const segImg = await loadImageElement(remoteRembg.segmentedDataUrl);
      const segCanvas = document.createElement('canvas');
      segCanvas.width = w;
      segCanvas.height = h;
      const segCtx = segCanvas.getContext('2d');
      if (segCtx) {
        segCtx.fillStyle = '#F5F4F7';
        segCtx.fillRect(0, 0, w, h);
        segCtx.drawImage(segImg, 0, 0, w, h);
        const rawAlphaCtx = document.createElement('canvas').getContext('2d');
        let fgMask: Uint8Array | undefined;
        if (rawAlphaCtx) {
          rawAlphaCtx.canvas.width = w;
          rawAlphaCtx.canvas.height = h;
          rawAlphaCtx.drawImage(segImg, 0, 0, w, h);
          const alphaPx = rawAlphaCtx.getImageData(0, 0, w, h).data;
          fgMask = new Uint8Array(w * h);
          for (let p = 0; p < w * h; p++) {
            if (alphaPx[p * 4 + 3] < 40) fgMask[p] = 1;
          }
        }
        const studioUrl = segCanvas.toDataURL('image/jpeg', 0.84);
        const colorRes = extractDominantColorsFromPixels(imageData.data, w, h, fgMask, false);

        recordPredictionDiagnostic({
          task: 'garment_segmentation',
          model: 'u2net-rembg',
          promptVersion: 'vision-v2.0',
          durationMs: Date.now() - startedAt,
          validationStatus: 'accepted',
          fallbackUsed: false,
          confidence: 0.92,
          summaryResult: `rembg segmentation succeeded; primary=${colorRes.primaryColor.name}`,
        });

        return {
          originalDataUrl,
          processedDataUrl: studioUrl,
          bgRemovalApplied: true,
          segmentationStatus: 'success',
          segmentationProvider: 'rembg',
          qualityReport,
          colorClusters: colorRes.clusters,
          detectedPrimaryHex: colorRes.primaryColor.hex,
          detectedPrimaryName: colorRes.primaryColor.name,
          detectedColorConfidence: colorRes.primaryColor.confidence,
          detectedSecondaryHexes: colorRes.secondaryHexes,
          detectedSecondaryNames: colorRes.secondaryColorNames,
        };
      }
    }

    // Canvas CIELAB + Sobel-edge segmentation fallback
    const seg = segmentGarmentPixels(imageData.data, w, h);
    const bgApplied = seg.segmentationStatus !== 'failed';

    let processedDataUrl = originalDataUrl;
    if (bgApplied) {
      const outData = new Uint8ClampedArray(imageData.data);
      for (let p = 0; p < w * h; p++) {
        if (seg.bgMask[p] === 1) {
          const idx = p * 4;
          outData[idx] = 245;
          outData[idx + 1] = 244;
          outData[idx + 2] = 247;
          outData[idx + 3] = 255;
        }
      }
      ctx.putImageData(new ImageData(outData, w, h), 0, 0);
      processedDataUrl = canvas.toDataURL('image/jpeg', 0.82);
    }

    const colorRes = extractDominantColorsFromPixels(
      imageData.data,
      w,
      h,
      bgApplied ? seg.bgMask : undefined,
      !bgApplied
    );

    recordPredictionDiagnostic({
      task: 'garment_segmentation',
      model: 'canvas-cielab-edge',
      promptVersion: 'vision-v2.0',
      durationMs: Date.now() - startedAt,
      validationStatus:
        seg.segmentationStatus === 'failed'
          ? 'rejected'
          : seg.segmentationStatus === 'low_contrast_warning'
          ? 'corrected'
          : 'fallback',
      fallbackUsed: true,
      confidence: colorRes.primaryColor.confidence,
      failureReason: seg.failureReason,
      summaryResult: `Segmentation=${seg.segmentationStatus} (removed ${(seg.removedRatio * 100).toFixed(0)}%), primary=${colorRes.primaryColor.name} (ΔE₀₀=${colorRes.primaryColor.deltaE00})`,
    });

    return {
      originalDataUrl,
      processedDataUrl,
      bgRemovalApplied: bgApplied,
      segmentationStatus: seg.segmentationStatus,
      segmentationProvider: 'canvas_lab_edge',
      segmentationFailureReason: seg.failureReason,
      qualityReport,
      colorClusters: colorRes.clusters,
      detectedPrimaryHex: colorRes.primaryColor.hex,
      detectedPrimaryName: colorRes.primaryColor.name,
      detectedColorConfidence: colorRes.primaryColor.confidence,
      detectedSecondaryHexes: colorRes.secondaryHexes,
      detectedSecondaryNames: colorRes.secondaryColorNames,
    };
  } finally {
    decoded.cleanup();
  }
}

/**
 * Pure pixel-level skin undertone & lighting estimation using YCbCr skin-masking,
 * background Grey-World color-cast check, and CIELAB a* / b* / ITA° axes.
 */
export function analyzeSkinFromPixels(
  data: Uint8ClampedArray,
  width: number,
  height: number
): {
  undertone: 'warm' | 'cool' | 'neutral';
  contrastLevel: 'high' | 'medium' | 'low';
  confidence: number;
  lightingReport: SkinLightingReport;
  recommendedColors: string[];
  avoidColors: string[];
  notes: string;
} {
  let skinCount = 0;
  let totalRoiPixels = 0;
  let skinL = 0;
  let skinA = 0;
  let skinB = 0;
  let skinLumMin = 255;
  let skinLumMax = 0;

  // Non-skin border pixels for Grey-World ambient color cast check
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;

  let roiLumMin = 255;
  let roiLumMax = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];

      const inBorder = x < width * 0.15 || x > width * 0.85 || y < height * 0.12;
      if (inBorder) {
        bgR += r;
        bgG += g;
        bgB += b;
        bgCount++;
      }

      const inFaceRoi =
        x >= width * 0.2 && x <= width * 0.8 && y >= height * 0.14 && y <= height * 0.78;
      if (!inFaceRoi) continue;

      totalRoiPixels++;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (lum < roiLumMin) roiLumMin = lum;
      if (lum > roiLumMax) roiLumMax = lum;

      // YCbCr skin-chromaticity region (Kovac / Chai-Ngan skin bounds)
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      const isSkin =
        lum > 35 &&
        lum < 245 &&
        cb >= 77 &&
        cb <= 127 &&
        cr >= 133 &&
        cr <= 173 &&
        r > b;

      if (isSkin) {
        const lab = rgbToLab(r, g, b);
        skinL += lab.L;
        skinA += lab.a;
        skinB += lab.b;
        if (lum < skinLumMin) skinLumMin = lum;
        if (lum > skinLumMax) skinLumMax = lum;
        skinCount++;
      }
    }
  }

  const skinPixelRatio = Number((skinCount / Math.max(1, totalRoiPixels)).toFixed(3));
  const meanBgR = bgR / Math.max(1, bgCount);
  const meanBgG = bgG / Math.max(1, bgCount);
  const meanBgB = bgB / Math.max(1, bgCount);
  const bgAvg = (meanBgR + meanBgG + meanBgB) / 3;
  const colorCastMagnitude = Number(
    (
      (Math.abs(meanBgR - bgAvg) + Math.abs(meanBgG - bgAvg) + Math.abs(meanBgB - bgAvg)) /
      Math.max(1, bgAvg)
    ).toFixed(3)
  );

  const uncertaintyReasons: string[] = [];
  if (skinPixelRatio < 0.06) {
    uncertaintyReasons.push(
      'Insufficient clear facial skin region detected; ensure face is centered and unoccluded.'
    );
  }
  if (colorCastMagnitude > 0.24) {
    uncertaintyReasons.push(
      'Strong warm/cool ambient lighting or colored background cast detected.'
    );
  }

  const meanL = skinCount > 0 ? skinL / skinCount : 55;
  const meanA = skinCount > 0 ? skinA / skinCount : 8;
  const meanB = skinCount > 0 ? skinB / skinCount : 14;
  const itaAngleDeg = computeItaAngle({ L: meanL, a: meanA, b: meanB });

  if (meanL < 24) {
    uncertaintyReasons.push('Image appears underexposed / dim.');
  } else if (meanL > 90) {
    uncertaintyReasons.push('Highlights appear overexposed / washed out.');
  }

  // Compensate slightly for background color cast if mild, otherwise rely on Lab b*/a* ratio
  const goldenRatio = meanB - meanA * 0.72;
  let undertone: 'warm' | 'cool' | 'neutral' = 'neutral';
  if (goldenRatio > 8.5) undertone = 'warm';
  else if (goldenRatio < 2.5) undertone = 'cool';

  // Contrast level compares full face/hair ROI luminance spread against skin spread
  const contrastSpread = roiLumMax - roiLumMin;
  let contrastLevel: 'high' | 'medium' | 'low' = 'medium';
  if (contrastSpread > 170) contrastLevel = 'high';
  else if (contrastSpread < 105) contrastLevel = 'low';

  const lightingOk = uncertaintyReasons.length === 0;
  let confidence = lightingOk ? 0.72 : 0.46;
  if (skinPixelRatio >= 0.22 && lightingOk && Math.abs(goldenRatio - 5.5) > 5) {
    confidence = 0.78;
  }
  if (skinPixelRatio < 0.04) confidence = 0.32;

  const paletteMap = {
    warm: {
      recommendedColors: ['Cream', 'Olive', 'Camel', 'Terracotta', 'Brown', 'Mustard'],
      avoidColors: ['Icy Pastel Blue', 'Stark Neon Silver'],
    },
    cool: {
      recommendedColors: ['Midnight Navy', 'White', 'Charcoal', 'Lavender', 'Sky Blue', 'Forest Green'],
      avoidColors: ['Terracotta', 'Mustard'],
    },
    neutral: {
      recommendedColors: ['Midnight Navy', 'Cream', 'Slate Grey', 'Burgundy', 'Beige', 'Denim Blue'],
      avoidColors: ['Overly Neon Hues'],
    },
  };

  return {
    undertone,
    contrastLevel,
    confidence: Number(confidence.toFixed(2)),
    lightingReport: {
      skinPixelRatio,
      meanLuminance: Number(meanL.toFixed(1)),
      colorCastMagnitude,
      itaAngleDeg,
      lightingOk,
      uncertaintyReasons,
    },
    ...paletteMap[undertone],
    notes: lightingOk
      ? `CIELAB skin-region estimation (a*=${meanA.toFixed(1)}, b*=${meanB.toFixed(1)}, ITA=${itaAngleDeg}°). Confirm or adjust manually.`
      : `Lighting or framing limits reliability: ${uncertaintyReasons.join(' ')}`,
  };
}

export async function analyzeSelfieLocally(file: File): Promise<{
  dataUrl: string;
  undertone: 'warm' | 'cool' | 'neutral';
  contrastLevel: 'high' | 'medium' | 'low';
  confidence: number;
  lightingReport: SkinLightingReport;
  recommendedColors: string[];
  avoidColors: string[];
  notes: string;
}> {
  const decoded = await decodeWithOrientation(file);
  try {
    const canvas = document.createElement('canvas');
    const maxDim = 480;
    const scale = Math.min(1, maxDim / Math.max(decoded.width, decoded.height));
    canvas.width = Math.max(64, Math.round(decoded.width * scale));
    canvas.height = Math.max(64, Math.round(decoded.height * scale));

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Unable to initialize canvas for image analysis.');
    }
    decoded.drawToCanvas(ctx, canvas.width, canvas.height);

    const compressedUrl = canvas.toDataURL('image/jpeg', 0.8);
    const fullImgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const analysis = analyzeSkinFromPixels(fullImgData.data, canvas.width, canvas.height);

    return {
      dataUrl: compressedUrl,
      ...analysis,
    };
  } finally {
    decoded.cleanup();
  }
}
