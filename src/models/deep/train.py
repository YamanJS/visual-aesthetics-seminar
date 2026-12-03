"""
PyTorch Training and Evaluation Pipeline for Aesthetic Deep Backbones.

Optimized for:
- Free Google Colab T4 GPU or local GPU/CPU execution.
- Earth Mover's Distance (EMD) or Huber Regression loss.
- Early stopping & model checkpointing.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import pearsonr, spearmanr

logger = logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def train_model(
    train_parquet: str | Path,
    val_parquet: str | Path,
    output_checkpoint_dir: str | Path = "data/checkpoints",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-4,
    architecture: str = "resnet50",
    mode: str = "distribution",
    device_str: str = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu",
) -> None:
    if not HAS_TORCH:
        raise ImportError("PyTorch & Torchvision are required to train deep learning models.")

    from src.data.dataset import NatureAestheticsDataset
    from src.models.deep.backbone import AestheticResNet
    from src.models.deep.loss import AestheticHuberLoss, EarthMoversDistanceLoss

    device = torch.device(device_str)
    logger.info(f"Using compute device: {device}")

    # Standard ImageNet transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    target_type = "distribution" if mode == "distribution" else "continuous"
    train_ds = NatureAestheticsDataset(train_parquet, transform=train_transform, target_type=target_type)
    val_ds = NatureAestheticsDataset(val_parquet, transform=val_transform, target_type=target_type)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    logger.info(f"Loaded {len(train_ds)} train samples, {len(val_ds)} val samples.")

    # Model and Loss setup
    model = AestheticResNet(architecture=architecture, mode=mode, pretrained=True).to(device)
    criterion = EarthMoversDistanceLoss() if mode == "distribution" else AestheticHuberLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = Path(output_checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_ckpt_path = ckpt_dir / f"best_{architecture}_{mode}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            raw_out, scores = model(images)
            loss = criterion(raw_out, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(images)

        scheduler.step()
        train_loss /= max(1, len(train_ds))

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_trues = []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)

                raw_out, scores = model(images)
                loss = criterion(raw_out, targets)
                val_loss += loss.item() * len(images)

                all_preds.extend(scores.cpu().numpy().tolist())
                if mode == "distribution":
                    # True expected score
                    ratings = np.arange(1, 11)
                    true_scores = [np.sum(p * ratings) for p in targets.cpu().numpy()]
                else:
                    true_scores = targets.cpu().numpy().tolist()
                all_trues.extend(true_scores)

        val_loss /= max(1, len(val_ds))

        # Correlation metrics
        p_r = 0.0
        s_rho = 0.0
        if len(all_preds) > 1 and np.std(all_preds) > 1e-6:
            p_r, _ = pearsonr(all_trues, all_preds)
            s_rho, _ = spearmanr(all_trues, all_preds)

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Pearson r: {p_r:.4f} | Val Spearman rho: {s_rho:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_pearson_r": p_r,
                    "architecture": architecture,
                    "mode": mode,
                },
                best_ckpt_path,
            )
            logger.info(f" Saved new best model checkpoint to {best_ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Aesthetic ResNet model.")
    parser.add_argument("--train-parquet", type=str, default="data/processed/train.parquet")
    parser.add_argument("--val-parquet", type=str, default="data/processed/val.parquet")
    parser.add_argument("--output-dir", type=str, default="data/checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--architecture", type=str, default="resnet50")
    parser.add_argument("--mode", type=str, default="distribution")

    args = parser.parse_args()
    train_model(
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        output_checkpoint_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        architecture=args.architecture,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
