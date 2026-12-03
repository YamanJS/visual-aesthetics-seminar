"""
Nature Aesthetics Dataset Loader.

Supports:
1. Fast loading from Parquet splits (`metadata.parquet`, `train.parquet`, etc.).
2. On-demand image loading with PIL or OpenCV.
3. Clean duck-typing compatibility with PyTorch `torch.utils.data.Dataset` without hard torch dependency.
4. Exporting as standard Pandas DataFrame or NumPy arrays for tabular classical feature extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image


class NatureAestheticsDataset:
    """
    Dataset class for Nature Aesthetics evaluation.
    Loads metadata from Parquet files and serves image + target values.
    """

    def __init__(
        self,
        parquet_path: Union[str, Path],
        root_dir: Optional[Union[str, Path]] = None,
        transform: Optional[Callable[[Image.Image], Any]] = None,
        target_type: str = "continuous",  # 'continuous' (mean score), 'binary', 'distribution' (votes)
    ) -> None:
        self.parquet_path = Path(parquet_path)
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Parquet file does not exist: {self.parquet_path}")

        self.df = pd.read_parquet(self.parquet_path)
        self.root_dir = Path(root_dir) if root_dir else self.parquet_path.parent.parent
        self.transform = transform
        self.target_type = target_type

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, img_rel_path: str) -> Path:
        """Robustly resolve image path against root_dir, parquet parent, or direct search."""
        path_obj = Path(img_rel_path)
        
        candidates = [
            self.root_dir / path_obj,
            self.parquet_path.parent.parent / path_obj,
            self.parquet_path.parent / path_obj,
            self.root_dir / "images" / path_obj.name,
            self.root_dir / path_obj.name,
            path_obj,
        ]
        
        for cand in candidates:
            if cand.exists():
                return cand.resolve()
                
        raise FileNotFoundError(
            f"Image '{img_rel_path}' could not be found. Checked candidate paths:\n"
            + "\n".join(f" - {c}" for c in candidates)
        )

    def __getitem__(self, idx: int) -> Tuple[Any, Union[float, int, np.ndarray]]:
        row = self.df.iloc[idx]
        img_rel_path = row["image_path"]
        img_full_path = self._resolve_image_path(img_rel_path)

        image = Image.open(img_full_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        # Target selection
        if self.target_type == "continuous":
            target = float(row["score_mean"])
        elif self.target_type == "binary":
            target = int(row["label_binary"])
        elif self.target_type == "distribution":
            # Normalized 10-bin probability distribution
            votes = np.array(row["votes"], dtype=np.float32)
            target = votes / max(1.0, votes.sum())
        else:
            raise ValueError(f"Unknown target_type: '{self.target_type}'. Choose continuous, binary, or distribution.")

        return image, target

    def get_metadata(self) -> pd.DataFrame:
        """Return the underlying metadata DataFrame."""
        return self.df

    def get_image_path(self, idx: int) -> Path:
        """Return absolute Path for the image at index."""
        row = self.df.iloc[idx]
        return self._resolve_image_path(row["image_path"])

    def to_tabular_records(self) -> List[Dict[str, Any]]:
        """Return list of dictionary records with paths and labels."""
        return self.df.to_dict(orient="records")
