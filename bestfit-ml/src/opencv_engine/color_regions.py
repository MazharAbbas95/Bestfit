"""OpenCV Color-Region Extraction inside Segmented Garment Core Mask."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import KMeans

from ..common.image_utils import rgb_to_hex


def extract_color_regions(
    rgb: np.ndarray,
    lab: np.ndarray,
    core_mask: np.ndarray,
    n_clusters: int = 4,
) -> Dict[str, Any]:
    """Cluster foreground pixels in CIELAB to extract dominant/secondary HEX values & proportions."""
    mask_bool = core_mask > 0
    n_px = int(np.count_nonzero(mask_bool))
    if n_px < 12:
        med_rgb = np.median(rgb.reshape(-1, 3), axis=0)
        hex_code = rgb_to_hex(float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2]))
        return {
            "dominant_hex": hex_code,
            "secondary_hexes": [],
            "color_regions": [{"hex": hex_code, "proportion": 1.0, "percentage": 100.0}],
            "is_multicolor_region": False,
        }

    rgb_px = rgb[mask_bool].astype(np.float32)
    lab_px = lab[mask_bool].astype(np.float32)

    if n_px > 3000:
        idx = np.linspace(0, n_px - 1, 3000, dtype=int)
        rgb_sub = rgb_px[idx]
        lab_sub = lab_px[idx]
    else:
        rgb_sub = rgb_px
        lab_sub = lab_px

    k = min(n_clusters, max(1, len(np.unique(lab_sub.round(1), axis=0))))
    if k == 1:
        m_rgb = rgb_sub.mean(axis=0)
        hex_code = rgb_to_hex(float(m_rgb[0]), float(m_rgb[1]), float(m_rgb[2]))
        return {
            "dominant_hex": hex_code,
            "secondary_hexes": [],
            "color_regions": [{"hex": hex_code, "proportion": 1.0, "percentage": 100.0}],
            "is_multicolor_region": False,
        }

    km = KMeans(n_clusters=k, n_init=3, max_iter=80, random_state=42)
    labels = km.fit_predict(lab_sub)
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)

    regions: List[Dict[str, Any]] = []
    total = float(len(labels))
    primary_lab = None

    for rank, cid in enumerate(order):
        m = labels == cid
        prop = float(counts[cid]) / total
        if prop < 0.03 and rank > 0:
            continue
        m_rgb = rgb_sub[m].mean(axis=0)
        m_lab = lab_sub[m].mean(axis=0)
        if primary_lab is None:
            primary_lab = m_lab
            de = 0.0
        else:
            de = float(np.linalg.norm(m_lab - primary_lab))
        regions.append(
            {
                "hex": rgb_to_hex(float(m_rgb[0]), float(m_rgb[1]), float(m_rgb[2])),
                "proportion": round(prop, 4),
                "percentage": round(prop * 100.0, 1),
                "delta_e_to_primary": round(de, 1),
            }
        )

    dominant_hex = regions[0]["hex"]
    secondary_hexes = [
        r["hex"] for r in regions[1:] if r["percentage"] >= 12.0 and r["delta_e_to_primary"] >= 12.0
    ]
    is_multi = len(secondary_hexes) > 0 and regions[0]["percentage"] < 84.0

    return {
        "dominant_hex": dominant_hex,
        "secondary_hexes": secondary_hexes,
        "color_regions": regions,
        "is_multicolor_region": is_multi,
    }
