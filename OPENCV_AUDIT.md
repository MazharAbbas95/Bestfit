# OPENCV AUDIT

## Implemented pipeline

`src/opencv_engine/pipeline.py` performs:

- EXIF orientation decoding
- Manual normalized crop
- Resolution/quality analysis
- Resize to max 512 px
- CIELAB and edge preprocessing
- CIELAB border difference mask
- Edge saliency mask
- Morphological close/open
- Largest/primary connected-component selection
- Optional GrabCut
- Hole filling
- Bounding box and core-mask extraction
- K-means color regions
- Contour/texture/statistics

## Garment segmentation

`src/opencv_engine/segmentation.py` combines CIELAB border distance and edge evidence, with GrabCut invoked when contrast, foreground ratio or multiple-object risk crosses thresholds.

**VERIFIED:** synthetic uniform blue garment was segmented successfully with `hybrid_lab_edge`, 82.04% foreground and no quality warnings.

**NOT VERIFIED:** real hanger, bed, floor, white/dark, complex, shadow, occlusion and multi-garment cases. No ground-truth mask dataset is present, so IoU cannot be reported.

## Failure handling

Failed segmentation is represented in structured API output and the frontend falls back to original framing/manual crop. It does not fabricate a garment class.

## Camera

Camera capture and preview are implemented in `src/components/CameraStudioModal.tsx`.

**NOT VERIFIED:** browser permission and hardware behavior.
