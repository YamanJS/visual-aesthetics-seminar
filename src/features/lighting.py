"""
Lighting and Dynamic Range Aesthetics Feature Extractor.

Features extracted:
- Normalized luminance mean and standard deviation
- Weber local contrast ratio
- Highlight clipping ratio (overexposed white blowout)
- Shadow clipping ratio (underexposed crushed blacks)
- Dynamic range 90% span ratio (P95 - P5)
"""

from __future__ import annotations

from typing import Dict
import cv2
import numpy as np


def extract_lighting_features(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Extract luminance, contrast and dynamic range features from a BGR image array.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "luminance_mean": 0.5,
            "luminance_std": 0.0,
            "weber_contrast": 0.0,
            "highlight_clipping_ratio": 0.0,
            "shadow_clipping_ratio": 0.0,
            "dynamic_range_ratio": 0.0,
        }

    # Extract luminance channel using standard standard sRGB to Luminance weights
    # Y = 0.299*R + 0.587*G + 0.114*B (OpenCV BGR2GRAY does this directly)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    lum_mean = float(np.mean(gray)) / 255.0
    lum_std = float(np.std(gray)) / 255.0

    # Weber Contrast: (L_max - L_min) / L_mean
    l_min = float(np.min(gray))
    l_max = float(np.max(gray))
    mean_raw = float(np.mean(gray))
    weber_contrast = float((l_max - l_min) / max(1.0, mean_raw))

    # Clipping ratios (Photographic exposure defects)
    # Highlights blown: Y >= 250
    # Shadows crushed: Y <= 5
    total_pixels = float(gray.size)
    highlight_clipped = float(np.sum(gray >= 250.0)) / total_pixels
    shadow_clipped = float(np.sum(gray <= 5.0)) / total_pixels

    # Effective Dynamic Range: spread between 95th percentile and 5th percentile
    p5 = float(np.percentile(gray, 5))
    p95 = float(np.percentile(gray, 95))
    dynamic_range_span = float((p95 - p5) / 255.0)

    return {
        "luminance_mean": round(lum_mean, 5),
        "luminance_std": round(lum_std, 5),
        "weber_contrast": round(weber_contrast, 5),
        "highlight_clipping_ratio": round(highlight_clipped, 5),
        "shadow_clipping_ratio": round(shadow_clipped, 5),
        "dynamic_range_ratio": round(dynamic_range_span, 5),
    }
