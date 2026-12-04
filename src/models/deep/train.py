"""
PyTorch Training and Evaluation Pipeline for Aesthetic Deep Backbones.

Optimized for:
- Free Google Colab T4 GPU or local GPU/CPU execution.
- Earth Mover's Distance (EMD) or Huber Regression loss.
- Early stopping & model checkpointing.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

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
    test_parquet: Optional[str | Path] = None,
    output_checkpoint_dir: str | Path = "data/checkpoints",
    output_metrics_json: Optional[str | Path] = "data/processed/deep_benchmark_results.json",
    epochs: int = 10,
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

    use_cuda = device.type == "cuda"
    workers = 2 if use_cuda else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=use_cuda)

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

    # Optional final Test-set evaluation using best checkpoint
    if test_parquet and Path(test_parquet).exists() and best_ckpt_path.exists():
        logger.info(f"Evaluating best checkpoint on test split: {test_parquet}")
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        test_ds = NatureAestheticsDataset(test_parquet, transform=val_transform, target_type=target_type)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=use_cuda)

        test_preds, test_trues = [], []
        with torch.no_grad():
            for images, targets in test_loader:
                images = images.to(device)
                _, scores = model(images)
                test_preds.extend(scores.cpu().numpy().tolist())
                if mode == "distribution":
                    ratings = np.arange(1, 11)
                    test_trues.extend([float(np.sum(p * ratings)) for p in targets.cpu().numpy()])
                else:
                    test_trues.extend(targets.cpu().numpy().tolist())

        y_true = np.array(test_trues, dtype=np.float32)
        y_pred = np.array(test_preds, dtype=np.float32)
        t_r, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)
        t_rho, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)
        t_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        t_mae = float(mean_absolute_error(y_true, y_pred))
        t_r2 = float(r2_score(y_true, y_pred))

        y_true_bin = (y_true >= 5.0).astype(int)
        y_pred_bin = (y_pred >= 5.0).astype(int)
        t_acc = float(accuracy_score(y_true_bin, y_pred_bin))
        t_auc = float(roc_auc_score(y_true_bin, y_pred)) if len(np.unique(y_true_bin)) > 1 else 0.5

        deep_metrics = {
            "model": f"{architecture}_{mode}",
            "best_epoch": int(ckpt["epoch"]),
            "test_samples": len(test_ds),
            "regression_results": {
                "Pearson_r": round(float(t_r), 4),
                "Spearman_rho": round(float(t_rho), 4),
                "RMSE": round(t_rmse, 4),
                "MAE": round(t_mae, 4),
                "R2": round(t_r2, 4),
            },
            "classification_results": {
                "Accuracy": round(t_acc, 4),
                "ROC_AUC": round(t_auc, 4),
            },
        }
        logger.info(f"[TEST {architecture}] Pearson r={t_r:.4f}, Spearman rho={t_rho:.4f}, RMSE={t_rmse:.4f}, Acc={t_acc:.4f}, AUC={t_auc:.4f}")

        if output_metrics_json:
            out_j = Path(output_metrics_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(deep_metrics, indent=2), encoding="utf-8")
            logger.info(f"Saved deep benchmark metrics to {out_j}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Aesthetic ResNet model.")
    parser.add_argument("--train-parquet", type=str, default="data/processed/train.parquet")
    parser.add_argument("--val-parquet", type=str, default="data/processed/val.parquet")
    parser.add_argument("--test-parquet", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="data/checkpoints")
    parser.add_argument("--output-json", type=str, default="data/processed/deep_benchmark_results.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--architecture", type=str, default="resnet50")
    parser.add_argument("--mode", type=str, default="distribution")

    args = parser.parse_args()
    train_model(
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        test_parquet=args.test_parquet,
        output_checkpoint_dir=args.output_dir,
        output_metrics_json=args.output_json,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        architecture=args.architecture,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
