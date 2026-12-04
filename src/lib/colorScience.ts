// Perceptual color science: sRGB <-> CIELAB (D65), CIEDE2000 (ΔE00), ITA°, and 18-color palette mapping

export interface LabColor {
  L: number; // 0..100
  a: number; // -128..127
  b: number; // -128..127
}

export interface NamedPaletteEntry {
  name: string;
  hex: string;
  rgb: [number, number, number];
  lab: LabColor;
}

function srgbChannelToLinear(c: number): number {
  const v = Math.max(0, Math.min(1, c / 255));
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export function rgbToLab(r: number, g: number, b: number): LabColor {
  const lr = srgbChannelToLinear(r);
  const lg = srgbChannelToLinear(g);
  const lb = srgbChannelToLinear(b);

  // sRGB D65 -> CIE XYZ
  const x = (lr * 0.4124564 + lg * 0.3575761 + lb * 0.1804375) / 0.95047;
  const y = (lr * 0.2126729 + lg * 0.7151522 + lb * 0.0721750) / 1.0;
  const z = (lr * 0.0193339 + lg * 0.1191920 + lb * 0.9503041) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return {
    L: 116 * fy - 16,
    a: 500 * (fx - fy),
    b: 200 * (fy - fz),
  };
}

export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '').trim();
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean.padEnd(6, '0').slice(0, 6);
  const r = parseInt(full.slice(0, 2), 16);
  const g = parseInt(full.slice(2, 4), 16);
  const b = parseInt(full.slice(4, 6), 16);
  return [
    Number.isNaN(r) ? 0 : r,
    Number.isNaN(g) ? 0 : g,
    Number.isNaN(b) ? 0 : b,
  ];
}

export function hexToLab(hex: string): LabColor {
  const [r, g, b] = hexToRgb(hex);
  return rgbToLab(r, g, b);
}

export function labDistanceEuclidean(c1: LabColor, c2: LabColor): number {
  const dL = c1.L - c2.L;
  const da = c1.a - c2.a;
  const db = c1.b - c2.b;
  return Math.sqrt(dL * dL + da * da + db * db);
}

/**
 * Standard CIEDE2000 perceptual color difference (ΔE₀₀).
 * Reference: Sharma, Wu, Dalal (2005).
 */
export function ciede2000(lab1: LabColor, lab2: LabColor): number {
  const deg2rad = (deg: number) => (deg * Math.PI) / 180;
  const rad2deg = (rad: number) => (rad * 180) / Math.PI;

  const C1 = Math.sqrt(lab1.a * lab1.a + lab1.b * lab1.b);
  const C2 = Math.sqrt(lab2.a * lab2.a + lab2.b * lab2.b);
  const Cbar = (C1 + C2) / 2;
  const Cbar7 = Math.pow(Cbar, 7);
  const G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + Math.pow(25, 7))));

  const a1p = (1 + G) * lab1.a;
  const a2p = (1 + G) * lab2.a;
  const C1p = Math.sqrt(a1p * a1p + lab1.b * lab1.b);
  const C2p = Math.sqrt(a2p * a2p + lab2.b * lab2.b);

  const hp = (bVal: number, apVal: number) => {
    if (bVal === 0 && apVal === 0) return 0;
    const deg = rad2deg(Math.atan2(bVal, apVal));
    return deg >= 0 ? deg : deg + 360;
  };
  const h1p = hp(lab1.b, a1p);
  const h2p = hp(lab2.b, a2p);

  const dLp = lab2.L - lab1.L;
  const dCp = C2p - C1p;

  let dhp = 0;
  if (C1p * C2p !== 0) {
    if (Math.abs(h2p - h1p) <= 180) {
      dhp = h2p - h1p;
    } else if (h2p - h1p > 180) {
      dhp = h2p - h1p - 360;
    } else {
      dhp = h2p - h1p + 360;
    }
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin(deg2rad(dhp / 2));

  const Lbarp = (lab1.L + lab2.L) / 2;
  const Cbarp = (C1p + C2p) / 2;

  let hbarp = h1p + h2p;
  if (C1p * C2p !== 0) {
    if (Math.abs(h1p - h2p) <= 180) {
      hbarp = (h1p + h2p) / 2;
    } else if (h1p + h2p < 360) {
      hbarp = (h1p + h2p + 360) / 2;
    } else {
      hbarp = (h1p + h2p - 360) / 2;
    }
  }

  const T =
    1 -
    0.17 * Math.cos(deg2rad(hbarp - 30)) +
    0.24 * Math.cos(deg2rad(2 * hbarp)) +
    0.32 * Math.cos(deg2rad(3 * hbarp + 6)) -
    0.20 * Math.cos(deg2rad(4 * hbarp - 63));

  const dTheta = 30 * Math.exp(-Math.pow((hbarp - 275) / 25, 2));
  const Cbarp7 = Math.pow(Cbarp, 7);
  const RC = 2 * Math.sqrt(Cbarp7 / (Cbarp7 + Math.pow(25, 7)));
  const Lbarp50Sq = Math.pow(Lbarp - 50, 2);
  const SL = 1 + (0.015 * Lbarp50Sq) / Math.sqrt(20 + Lbarp50Sq);
  const SC = 1 + 0.045 * Cbarp;
  const SH = 1 + 0.015 * Cbarp * T;
  const RT = -Math.sin(deg2rad(2 * dTheta)) * RC;

  const dE = Math.sqrt(
    Math.pow(dLp / SL, 2) +
      Math.pow(dCp / SC, 2) +
      Math.pow(dHp / SH, 2) +
      RT * (dCp / SC) * (dHp / SH)
  );
  return Number(dE.toFixed(3));
}

export function ciede2000Hex(hex1: string, hex2: string): number {
  return ciede2000(hexToLab(hex1), hexToLab(hex2));
}

/**
 * Individual Typology Angle (ITA°) in degrees: arctan((L* - 50) / b*) * 180/PI.
 * Used as an objective lighting/melanin-depth signal alongside CIELAB a* and b*.
 */
export function computeItaAngle(lab: LabColor): number {
  const bSafe = Math.abs(lab.b) < 0.01 ? 0.01 : lab.b;
  return Number(((Math.atan((lab.L - 50) / bSafe) * 180) / Math.PI).toFixed(1));
}

const RAW_PALETTE_18: Array<{ name: string; hex: string; rgb: [number, number, number] }> = [
  { name: 'Black', hex: '#141418', rgb: [20, 20, 24] },
  { name: 'Charcoal', hex: '#3B3E47', rgb: [59, 62, 71] },
  { name: 'Slate Grey', hex: '#6E7485', rgb: [110, 116, 133] },
  { name: 'White', hex: '#F7F7FA', rgb: [247, 247, 250] },
  { name: 'Cream', hex: '#EDE4D3', rgb: [237, 228, 211] },
  { name: 'Beige', hex: '#D4C2A8', rgb: [212, 194, 168] },
  { name: 'Camel', hex: '#B68A5A', rgb: [182, 138, 90] },
  { name: 'Brown', hex: '#6B4631', rgb: [107, 70, 49] },
  { name: 'Midnight Navy', hex: '#182040', rgb: [24, 32, 64] },
  { name: 'Denim Blue', hex: '#395C8A', rgb: [57, 92, 138] },
  { name: 'Sky Blue', hex: '#88B4E3', rgb: [136, 180, 227] },
  { name: 'Olive', hex: '#5A6644', rgb: [90, 102, 68] },
  { name: 'Forest Green', hex: '#284C3B', rgb: [40, 76, 59] },
  { name: 'Burgundy', hex: '#6B2435', rgb: [107, 36, 53] },
  { name: 'Terracotta', hex: '#B85A3F', rgb: [184, 90, 63] },
  { name: 'Lavender', hex: '#C89BE8', rgb: [200, 155, 232] },
  { name: 'Blush Pink', hex: '#E3B4C2', rgb: [227, 180, 194] },
  { name: 'Mustard', hex: '#C89B3C', rgb: [200, 155, 60] },
];

export const NAMED_PALETTE_18: NamedPaletteEntry[] = RAW_PALETTE_18.map((entry) => ({
  ...entry,
  lab: rgbToLab(entry.rgb[0], entry.rgb[1], entry.rgb[2]),
}));

export function nearestNamedColorLab(
  r: number,
  g: number,
  b: number
): { name: string; hex: string; deltaE00: number; confidence: number } {
  const sampleLab = rgbToLab(r, g, b);
  let best = NAMED_PALETTE_18[0];
  let bestDist = Infinity;

  for (const entry of NAMED_PALETTE_18) {
    const dE = ciede2000(sampleLab, entry.lab);
    if (dE < bestDist) {
      bestDist = dE;
      best = entry;
    }
  }

  // Perceptual confidence decays smoothly as ΔE00 grows beyond 10
  const confidence = Number(Math.max(0.25, Math.min(0.99, 1 - bestDist / 45)).toFixed(2));
  return {
    name: best.name,
    hex: best.hex,
    deltaE00: bestDist,
    confidence,
  };
}
