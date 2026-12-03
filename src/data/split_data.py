"""
Compute continuous score statistics and generate stratified train/val/test splits.

Produces:
- `data/processed/metadata.parquet`: Master dataset metadata table.
- `data/processed/train.parquet`: 70% training split.
- `data/processed/val.parquet`: 15% validation split.
- `data/processed/test.parquet`: 15% test split.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_score_statistics(votes: List[int]) -> tuple[float, float, int]:
    """
    Given a 10-bin histogram of votes for ratings [1..10], compute:
    - mean score (mu)
    - standard deviation (sigma)
    - total vote count (N)
    """
    ratings = np.arange(1, 11, dtype=np.float32)
    counts = np.array(votes, dtype=np.float32)
    total_votes = int(counts.sum())

    if total_votes == 0:
        return 5.0, 0.0, 0

    probs = counts / total_votes
    mean_score = float(np.sum(ratings * probs))
    variance = float(np.sum(probs * ((ratings - mean_score) ** 2)))
    std_score = float(np.sqrt(max(0.0, variance)))

    return round(mean_score, 4), round(std_score, 4), total_votes


def process_and_split(
    manifest_path: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Read raw manifest, calculate metrics, assign stratified splits, and save Parquet files.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        records: List[Dict[str, Any]] = json.load(f)

    if not records:
        raise ValueError(f"Manifest at {manifest_path} contains 0 records.")

    processed_rows = []
    for rec in records:
        votes = rec["votes"]
        mean_score, std_score, total_votes = compute_score_statistics(votes)
        label_binary = 1 if mean_score >= 5.0 else 0

        processed_rows.append(
            {
                "image_id": str(rec["image_id"]),
                "image_path": str(rec["image_path"]),
                "score_mean": np.float32(mean_score),
                "score_std": np.float32(std_score),
                "votes": votes,
                "total_votes": np.int32(total_votes),
                "label_binary": np.int8(label_binary),
                "semantic_tags": rec.get("semantic_tags", []),
            }
        )

    df = pd.DataFrame(processed_rows)

    # Stratified Train / Val / Test splitting
    def _can_stratify(series: pd.Series) -> bool:
        counts = series.value_counts()
        return len(counts) > 1 and int(counts.min()) >= 2

    # First split: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=val_test_ratio,
        random_state=random_state,
        stratify=df["label_binary"] if _can_stratify(df["label_binary"]) else None,
    )

    # Second split: val vs test
    relative_test_ratio = test_ratio / val_test_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=random_state,
        stratify=temp_df["label_binary"] if _can_stratify(temp_df["label_binary"]) else None,
    )

    df.loc[train_df.index, "split"] = "train"
    df.loc[val_df.index, "split"] = "val"
    df.loc[test_df.index, "split"] = "test"

    output_dir.mkdir(parents=True, exist_ok=True)
    master_parquet = output_dir / "metadata.parquet"
    train_parquet = output_dir / "train.parquet"
    val_parquet = output_dir / "val.parquet"
    test_parquet = output_dir / "test.parquet"

    df.to_parquet(master_parquet, index=False)
    df[df["split"] == "train"].to_parquet(train_parquet, index=False)
    df[df["split"] == "val"].to_parquet(val_parquet, index=False)
    df[df["split"] == "test"].to_parquet(test_parquet, index=False)

    logger.info(f"Processed dataset: total={len(df)} samples.")
    logger.info(f"Splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    logger.info(f"Score stats: mean={df['score_mean'].mean():.2f}, min={df['score_mean'].min():.2f}, max={df['score_mean'].max():.2f}")
    logger.info(f"Binary balance (High/Low): {dict(df['label_binary'].value_counts())}")
    logger.info(f"Saved Parquet files to {output_dir}")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute scores and generate train/val/test splits.")
    parser.add_argument("--input-dir", type=str, default="data/raw", help="Path containing raw_manifest.json.")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Path to save processed parquet splits.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    manifest_path = input_dir / "raw_manifest.json"
    output_dir = Path(args.output_dir)

    process_and_split(
        manifest_path=manifest_path,
        output_dir=output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
