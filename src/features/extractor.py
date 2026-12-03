"""
Master Visual Aesthetics Feature Extractor.

Aggregates all handcrafted features (Color, Composition, Sharpness/DoF, Texture, Lighting)
into a unified tabular schema.
Supports batch extraction over Parquet splits with progress tracking.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.features.color import extract_color_features
from src.features.composition import extract_composition_features
from src.features.sharpness_texture import extract_sharpness_texture_features
from src.features.lighting import extract_lighting_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class VisualFeatureExtractor:
    """
    Unified extractor combining all ~26 handcrafted photographic visual aesthetics features.
    """

    def __init__(self) -> None:
        self.feature_names: List[str] = [
            # Color
            "color_saturation_mean",
            "color_saturation_std",
            "color_value_mean",
            "color_value_std",
            "color_temperature",
            "color_entropy",
            "color_harmony_score",
            # Composition
            "rule_of_thirds_energy",
            "rule_of_thirds_power_points",
            "horizon_height",
            "horizon_tilt_angle",
            "visual_balance_magnitude",
            "visual_balance_x",
            "visual_balance_y",
            "symmetry_horizontal",
            # Sharpness & Texture
            "sharpness_laplacian_var",
            "sharpness_dof_ratio",
            "texture_glcm_contrast",
            "texture_glcm_dissimilarity",
            "texture_glcm_homogeneity",
            "texture_glcm_energy",
            "texture_glcm_correlation",
            # Lighting
            "luminance_mean",
            "luminance_std",
            "weber_contrast",
            "highlight_clipping_ratio",
            "shadow_clipping_ratio",
            "dynamic_range_ratio",
        ]

    def extract_from_bgr(self, img_bgr: np.ndarray) -> Dict[str, float]:
        """Extract all feature groups from a BGR numpy array."""
        feats: Dict[str, float] = {}
        try:
            feats.update(extract_color_features(img_bgr))
            feats.update(extract_composition_features(img_bgr))
            feats.update(extract_sharpness_texture_features(img_bgr))
            feats.update(extract_lighting_features(img_bgr))
        except Exception as err:
            logger.warning(f"Error during feature calculation: {err}. Filling neutral defaults.")
            for name in self.feature_names:
                if name not in feats:
                    feats[name] = 0.0

        return feats

    def extract_from_path(self, img_path: Union[str, Path]) -> Dict[str, float]:
        """Load image from disk and extract all features."""
        p = Path(img_path)
        if not p.exists():
            logger.warning(f"Image not found at {p}. Returning default features.")
            return {name: 0.0 for name in self.feature_names}

        # OpenCV imread in BGR
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning(f"Failed to decode image at {p}. Returning default features.")
            return {name: 0.0 for name in self.feature_names}

        return self.extract_from_bgr(img)

    def extract_from_dataset(
        self,
        parquet_path: Union[str, Path],
        root_dir: Optional[Union[str, Path]] = None,
        output_parquet: Optional[Union[str, Path]] = None,
        max_samples: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Batch extract features for each image in a Parquet split table and join them with metadata.
        """
        parquet_path = Path(parquet_path)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet split not found: {parquet_path}")

        df = pd.read_parquet(parquet_path)
        if max_samples is not None and max_samples > 0:
            df = df.iloc[:max_samples].copy()

        logger.info(f"Extracting features for {len(df)} images from {parquet_path}...")

        # Resolve image path candidate directories
        p_root = Path(root_dir) if root_dir else parquet_path.parent.parent

        feature_records: List[Dict[str, Any]] = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
            rel_path = Path(row["image_path"])

            # Find valid file location
            candidates = [
                p_root / rel_path,
                parquet_path.parent / rel_path,
                p_root / "images" / rel_path.name,
                p_root / rel_path.name,
                rel_path,
            ]
            valid_path = None
            for cand in candidates:
                if cand.exists():
                    valid_path = cand
                    break

            if valid_path is None:
                logger.warning(f"Could not locate image for ID {row['image_id']} (rel: {rel_path})")
                feats = {name: 0.0 for name in self.feature_names}
            else:
                feats = self.extract_from_path(valid_path)

            record = {"image_id": str(row["image_id"])}
            record.update(feats)
            feature_records.append(record)

        feat_df = pd.DataFrame(feature_records)
        # Merge features back into the metadata DataFrame on image_id
        merged_df = pd.merge(df, feat_df, on="image_id", how="left")

        if output_parquet is not None:
            out_p = Path(output_parquet)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            merged_df.to_parquet(out_p, index=False)
            logger.info(f"Saved extracted features ({len(merged_df)} rows, {len(self.feature_names)} features) to {out_p}")

        return merged_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract visual aesthetics features from Parquet split.")
    parser.add_argument("--input-parquet", type=str, required=True, help="Path to input parquet (e.g. data/processed/train.parquet)")
    parser.add_argument("--output-parquet", type=str, required=True, help="Path to save output parquet with features")
    parser.add_argument("--root-dir", type=str, default=None, help="Root directory holding the images folder")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples for rapid debugging")

    args = parser.parse_args()
    extractor = VisualFeatureExtractor()
    extractor.extract_from_dataset(
        parquet_path=args.input_parquet,
        root_dir=args.root_dir,
        output_parquet=args.output_parquet,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
