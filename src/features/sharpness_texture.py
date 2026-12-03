"""
Sharpness, Depth-of-Field (DoF) and Texture Aesthetics Feature Extractor.

Features extracted:
- Laplacian variance (overall focus / sharpness measure)
- Central-to-peripheral sharpness ratio (Depth of Field / Bokeh proxy)
- GLCM (Gray-Level Co-occurrence Matrix) Texture Properties:
  - Contrast
  - Dissimilarity
  - Homogeneity
  - Energy
  - Correlation
"""

from __future__ import annotations

from typing import Dict
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extract_sharpness_texture_features(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Extract sharpness, depth of field and GLCM texture features from a BGR image array.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "sharpness_laplacian_var": 0.0,
            "sharpness_dof_ratio": 1.0,
            "texture_glcm_contrast": 0.0,
            "texture_glcm_dissimilarity": 0.0,
            "texture_glcm_homogeneity": 1.0,
            "texture_glcm_energy": 0.0,
            "texture_glcm_correlation": 1.0,
        }

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Overall Sharpness: Variance of Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())

    # 2. Central vs Peripheral Sharpness (DoF / Bokeh Estimation)
    # Natural subjects (birds, flowers, animals) are often sharply focused in the center
    # with soft, blurred backgrounds in the perimeter.
    y1, y2 = h // 4, 3 * (h // 4)
    x1, x2 = w // 4, 3 * (w // 4)

    central_lap = laplacian[y1:y2, x1:x2]
    central_var = float(central_lap.var()) if central_lap.size > 0 else lap_var

    # Compute peripheral mask
    periph_mask = np.ones((h, w), dtype=bool)
    periph_mask[y1:y2, x1:x2] = False
    periph_lap = laplacian[periph_mask]
    periph_var = float(periph_lap.var()) if periph_lap.size > 0 else 1.0

    dof_ratio = float((central_var + 1.0) / (periph_var + 1.0))

    # 3. GLCM Texture Analysis
    # Downsample gray image slightly if resolution is large to keep GLCM extraction fast
    max_glcm_dim = 256
    if max(h, w) > max_glcm_dim:
        scale = max_glcm_dim / float(max(h, w))
        glcm_gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        glcm_gray = gray

    # Quantize to 16 gray levels for robust, fast co-occurrence matrix calculation
    glcm_quantized = (glcm_gray // 16).astype(np.uint8)

    # Compute GLCM for distances [1, 3] and 4 standard angles [0, 45, 90, 135 deg]
    distances = [1, 3]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        glcm_quantized,
        distances=distances,
        angles=angles,
        levels=16,
        symmetric=True,
        normed=True,
    )

    contrast = float(np.mean(graycoprops(glcm, "contrast")))
    dissimilarity = float(np.mean(graycoprops(glcm, "dissimilarity")))
    homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    energy = float(np.mean(graycoprops(glcm, "energy")))
    correlation = float(np.mean(graycoprops(glcm, "correlation")))

    return {
        "sharpness_laplacian_var": round(lap_var, 5),
        "sharpness_dof_ratio": round(dof_ratio, 5),
        "texture_glcm_contrast": round(contrast, 5),
        "texture_glcm_dissimilarity": round(dissimilarity, 5),
        "texture_glcm_homogeneity": round(homogeneity, 5),
        "texture_glcm_energy": round(energy, 5),
        "texture_glcm_correlation": round(correlation, 5),
    }
