"""
Color and Chromatic Aesthetics Feature Extractor.

Features extracted:
- Saturation mean and standard deviation
- Value/Brightness mean and standard deviation
- Color temperature (warm vs. cool pixel ratio)
- Color palette Shannon entropy (variety vs. monochrome simplicity)
- Color harmony adherence score (Matsuda harmonic templates approximation)
"""

from __future__ import annotations

from typing import Dict
import cv2
import numpy as np


def extract_color_features(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Extract color-based photographic aesthetic features from a BGR image array.
    All outputs are float values rounded to 5 decimal places.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "color_saturation_mean": 0.0,
            "color_saturation_std": 0.0,
            "color_value_mean": 0.0,
            "color_value_std": 0.0,
            "color_temperature": 1.0,
            "color_entropy": 0.0,
            "color_harmony_score": 0.5,
        }

    # Convert to HSV color space (H: 0-179, S: 0-255, V: 0-255)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32) / 255.0  # Normalized to [0, 1]
    v = hsv[:, :, 2].astype(np.float32) / 255.0  # Normalized to [0, 1]

    # 1. Saturation statistics
    sat_mean = float(np.mean(s))
    sat_std = float(np.std(s))

    # 2. Value / Brightness statistics
    val_mean = float(np.mean(v))
    val_std = float(np.std(v))

    # 3. Color Temperature (Warm / Cool pixel ratio)
    # Warm hues in OpenCV (0-179): Red, Orange, Yellow ~ [0..30] & [150..179]
    # Cool hues in OpenCV: Green, Cyan, Blue ~ [45..135]
    # Filter for pixels with reasonable saturation and brightness to avoid grayscale noise
    chromatic_mask = (s > 0.15) & (v > 0.15)
    if np.sum(chromatic_mask) > 0:
        h_chromatic = h[chromatic_mask]
        warm_mask = (h_chromatic <= 30) | (h_chromatic >= 150)
        cool_mask = (h_chromatic >= 45) & (h_chromatic <= 135)
        warm_count = float(np.sum(warm_mask))
        cool_count = float(np.sum(cool_mask))
        # Warm to Cool ratio (bounded to avoid infinity)
        color_temp = float((warm_count + 1.0) / (cool_count + 1.0))
    else:
        color_temp = 1.0

    # 4. Color Shannon Entropy (2D Hue-Saturation distribution)
    # 18 hue bins x 8 saturation bins
    h_bins = 18
    s_bins = 8
    hist, _, _ = np.histogram2d(
        h.ravel(),
        s.ravel(),
        bins=[h_bins, s_bins],
        range=[[0, 180], [0, 1]],
    )
    hist_prob = hist.ravel() / float(hist.sum() + 1e-7)
    hist_prob = hist_prob[hist_prob > 0]
    # Shannon entropy normalized by maximum possible entropy (log2(18*8))
    max_entropy = np.log2(h_bins * s_bins)
    color_entropy = float(-np.sum(hist_prob * np.log2(hist_prob)) / max_entropy)

    # 5. Color Harmony Score (Hue distribution clustering)
    # Natural aesthetic photos often exhibit complementary (180 deg) or analogous (narrow band) palettes.
    # Convert H (0..179) to angles in radians [0..2*pi]
    h_rad = (h[chromatic_mask] * (2.0 * np.pi / 180.0)) if np.sum(chromatic_mask) > 10 else (h.ravel() * (2.0 * np.pi / 180.0))
    # Circular variance of hues: R = || sum(exp(i*theta)) || / N
    sin_sum = np.sum(np.sin(h_rad))
    cos_sum = np.sum(np.cos(h_rad))
    n_pts = max(1.0, float(len(h_rad)))
    r_bar = np.sqrt(sin_sum**2 + cos_sum**2) / n_pts
    # r_bar close to 1 indicates tightly clustered analogous hues (harmonious)
    # Also evaluate complementary harmony (doubling angle: 2*theta)
    sin_sum2 = np.sum(np.sin(2.0 * h_rad))
    cos_sum2 = np.sum(np.cos(2.0 * h_rad))
    r_bar2 = np.sqrt(sin_sum2**2 + cos_sum2**2) / n_pts
    # Combined harmony score: max of analogous or complementary adherence
    color_harmony_score = float(max(r_bar, r_bar2))

    return {
        "color_saturation_mean": round(sat_mean, 5),
        "color_saturation_std": round(sat_std, 5),
        "color_value_mean": round(val_mean, 5),
        "color_value_std": round(val_std, 5),
        "color_temperature": round(color_temp, 5),
        "color_entropy": round(color_entropy, 5),
        "color_harmony_score": round(color_harmony_score, 5),
    }
