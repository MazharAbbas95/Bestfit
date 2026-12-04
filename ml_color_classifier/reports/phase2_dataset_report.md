# Phase 2 — Kaggle Dataset Acquisition & Inspection Report

- **Dataset**: `paramaggarwal/fashion-product-images-small`
- **Source URL**: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
- **License**: MIT (Fashion Product Images Small)
- **Acquisition Method**: `kaggle_api_v1_public_stream`
- **Raw Archive (immutable)**: `fashion-product-images-small.zip` (565.16 MB, SHA256 `e223d09ba5fb5829...`)
- **Total Catalog Rows (`styles.csv`)**: 44,446 (malformed/short rows: 0)
- **Total Extracted Image Files**: 44,441

## Upper-Body Subset Summary
- **Included `articleType` Categories**: Blazers, Jackets, Kurtas, Shirts, Sweaters, Sweatshirts, Tops, Tshirts, Tunics
- **Total Upper-Body Rows**: 14,950
- **Present Images / Missing Images**: 14,947 / 3
- **Missing `baseColour` Labels**: 0

### Upper-Body Breakdown by `articleType`
| Article Type | Count |
|---|---|
| Tshirts | 7,070 |
| Shirts | 3,217 |
| Kurtas | 1,844 |
| Tops | 1,762 |
| Sweatshirts | 285 |
| Sweaters | 277 |
| Jackets | 258 |
| Tunics | 229 |
| Blazers | 8 |

### Raw `baseColour` Distribution (Upper-Body)
| Raw `baseColour` | Count |
|---|---|
| Blue | 2,393 |
| White | 2,211 |
| Black | 1,975 |
| Green | 1,225 |
| Red | 1,152 |
| Grey | 1,090 |
| Purple | 818 |
| Navy Blue | 795 |
| Pink | 750 |
| Yellow | 484 |
| Brown | 354 |
| Orange | 252 |
| Maroon | 244 |
| Beige | 167 |
| Cream | 159 |
| Multi | 127 |
| Olive | 107 |
| Off White | 100 |
| Peach | 100 |
| Magenta | 70 |
| Lavender | 67 |
| Charcoal | 60 |
| Teal | 52 |
| Mustard | 43 |
| Grey Melange | 36 |
| Rust | 33 |
| Turquoise Blue | 24 |
| Burgundy | 15 |
| Khaki | 13 |
| Sea Green | 12 |
| Gold | 5 |
| Coffee Brown | 4 |
| Tan | 4 |
| Lime Green | 3 |
| Mauve | 2 |
| Mushroom Brown | 1 |
| Silver | 1 |
| Fluorescent Green | 1 |
| Nude | 1 |

### Image Format & Resolution Sample Inspection
- Sampled images: 600 (corrupt in sample: 0)
- Formats: {'JPEG': 600}
- Color modes: {'RGB': 600}
- Width range (px): [60, 60]
- Height range (px): [80, 80]

### Documented Dataset Limitations
- Product catalog thumbnails are primarily studio photographs on uniform white/light backgrounds (~60x80 default small resolution).
- Lighting is relatively controlled compared to casual user smartphone wardrobe photos.
- Raw `baseColour` annotations contain overlapping/inconsistent labels (e.g., Navy Blue vs Blue, Charcoal vs Grey, Off White vs White, Multi, NA).
- Severe class imbalance: Black, Blue, and White dominate upper-body shirts/tops while Orange, Yellow, and Purple have far fewer samples.
