"""
Composition and Geometric Aesthetics Feature Extractor.

Features extracted:
- Rule of Thirds grid energy ratio
- Rule of Thirds power points (intersections) localized energy
- Horizon line detection (normalized height and tilt angle)
- Visual balance (center-of-mass offset from geometrical center)
- Horizontal visual symmetry
"""

from __future__ import annotations

from typing import Dict
import cv2
import numpy as np


def extract_composition_features(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Extract composition and photographic geometric rules from a BGR image array.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "rule_of_thirds_energy": 0.0,
            "rule_of_thirds_power_points": 0.0,
            "horizon_height": 0.5,
            "horizon_tilt_angle": 0.0,
            "visual_balance_magnitude": 0.0,
            "visual_balance_x": 0.0,
            "visual_balance_y": 0.0,
            "symmetry_horizontal": 0.0,
        }

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Compute gradient edge map using Sobel
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = np.sqrt(grad_x**2 + grad_y**2)
    total_energy = float(np.sum(edge_energy)) + 1e-7

    # 1. Rule of Thirds Grid Lines Energy
    # Define vertical and horizontal bands (thickness = 5% of dimension)
    band_w = max(2, int(w * 0.05))
    band_h = max(2, int(h * 0.05))

    x1, x2 = int(w / 3.0), int(2.0 * w / 3.0)
    y1, y2 = int(h / 3.0), int(2.0 * h / 3.0)

    rot_mask = np.zeros((h, w), dtype=np.uint8)
    rot_mask[:, max(0, x1 - band_w) : min(w, x1 + band_w)] = 1
    rot_mask[:, max(0, x2 - band_w) : min(w, x2 + band_w)] = 1
    rot_mask[max(0, y1 - band_h) : min(h, y1 + band_h), :] = 1
    rot_mask[max(0, y2 - band_h) : min(h, y2 + band_h), :] = 1

    rot_energy = float(np.sum(edge_energy * rot_mask)) / total_energy

    # 2. Rule of Thirds 4 Power Points Energy
    pp_mask = np.zeros((h, w), dtype=np.uint8)
    radius = max(4, int(min(w, h) * 0.08))
    for px, py in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        cv2.circle(pp_mask, (px, py), radius, 1, thickness=-1)

    rot_power_points = float(np.sum(edge_energy * pp_mask)) / total_energy

    # 3. Horizon Line Detection (via Canny + HoughLinesP)
    canny = cv2.Canny(gray, 50, 150)
    min_line_len = int(w * 0.25)
    lines = cv2.HoughLinesP(canny, 1, np.pi / 180, threshold=40, minLineLength=min_line_len, maxLineGap=20)

    horizon_y_norm = 0.5
    horizon_tilt = 0.0

    if lines is not None and len(lines) > 0:
        horizontal_candidates = []
        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            dx = lx2 - lx1
            dy = ly2 - ly1
            angle = float(np.degrees(np.arctan2(dy, dx)))
            # Keep lines within +/- 20 degrees of horizontal
            if abs(angle) < 20.0:
                length = np.sqrt(dx**2 + dy**2)
                mid_y = (ly1 + ly2) / 2.0
                horizontal_candidates.append((length, mid_y, angle))

        if horizontal_candidates:
            # Pick the longest horizontal candidate line
            horizontal_candidates.sort(key=lambda item: item[0], reverse=True)
            best = horizontal_candidates[0]
            horizon_y_norm = float(best[1] / float(h))
            horizon_tilt = float(abs(best[2]))

    # 4. Visual Balance (Luminance Center of Mass)
    # Natural images with balanced compositions typically have a center of mass close to center or third-lines
    luminance = gray.astype(np.float32)
    sum_lum = float(np.sum(luminance)) + 1e-7

    # Coordinate grids
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    cx = float(np.sum(x_coords * luminance)) / sum_lum
    cy = float(np.sum(y_coords * luminance)) / sum_lum

    # Normalized deviation from geometric center (0.5, 0.5)
    balance_x = float((cx / float(w)) - 0.5)
    balance_y = float((cy / float(h)) - 0.5)
    balance_mag = float(np.sqrt(balance_x**2 + balance_y**2))

    # 5. Horizontal Visual Symmetry
    # Compare left half and mirrored right half
    half_w = w // 2
    left_half = gray[:, :half_w]
    right_half_flipped = cv2.flip(gray[:, w - half_w :], 1)

    # Normalized cross-correlation
    diff = np.abs(left_half.astype(np.float32) - right_half_flipped.astype(np.float32))
    symmetry_score = float(1.0 - (np.mean(diff) / 255.0))

    return {
        "rule_of_thirds_energy": round(rot_energy, 5),
        "rule_of_thirds_power_points": round(rot_power_points, 5),
        "horizon_height": round(horizon_y_norm, 5),
        "horizon_tilt_angle": round(horizon_tilt, 5),
        "visual_balance_magnitude": round(balance_mag, 5),
        "visual_balance_x": round(balance_x, 5),
        "visual_balance_y": round(balance_y, 5),
        "symmetry_horizontal": round(symmetry_score, 5),
    }
