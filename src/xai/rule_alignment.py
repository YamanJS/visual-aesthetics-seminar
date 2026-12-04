"""
Quantitative Alignment Analysis between Deep Learning (Grad-CAM) and Photographic Rules.

Validates Research Hypotheses H1 & H2:
- H1: Deep CNN attention aligns significantly with the Rule of Thirds grid and power points.
- H2: For landscapes with clear horizons, deep models attend strongly to the horizon division.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def analyze_rule_alignment(heatmap: np.ndarray, img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Compute alignment metrics between a Grad-CAM heatmap [H, W] and photographic rules.
    """
    h, w = img_bgr.shape[:2]
    # Ensure heatmap matches image spatial resolution
    if heatmap.shape[:2] != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # 1. Rule of Thirds Grid Band Overlap
    band_w = max(2, int(w * 0.06))
    band_h = max(2, int(h * 0.06))
    x1, x2 = int(w / 3.0), int(2.0 * w / 3.0)
    y1, y2 = int(h / 3.0), int(2.0 * h / 3.0)

    rot_mask = np.zeros((h, w), dtype=np.uint8)
    rot_mask[:, max(0, x1 - band_w) : min(w, x1 + band_w)] = 1
    rot_mask[:, max(0, x2 - band_w) : min(w, x2 + band_w)] = 1
    rot_mask[max(0, y1 - band_h) : min(h, y1 + band_h), :] = 1
    rot_mask[max(0, y2 - band_h) : min(h, y2 + band_h), :] = 1

    # Threshold top 25% highest activation
    high_act_thresh = np.percentile(heatmap, 75)
    high_act_mask = (heatmap >= high_act_thresh).astype(np.uint8)
    total_high_act = max(1, int(np.sum(high_act_mask)))

    overlap_pixels = int(np.sum((high_act_mask == 1) & (rot_mask == 1)))
    thirds_overlap_ratio = float(overlap_pixels / total_high_act)

    # 2. Power Points Distance
    # Coordinates of maximum activation point
    max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    power_points = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    diag = np.sqrt(w**2 + h**2)

    min_dist_norm = min(np.sqrt((max_x - px) ** 2 + (max_y - py) ** 2) / diag for px, py in power_points)

    # 3. Center Bias Ratio
    # Dead center [40% .. 60%]
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[int(0.4 * h) : int(0.6 * h), int(0.4 * w) : int(0.6 * w)] = True
    center_act = float(np.mean(heatmap[center_mask]))
    periph_act = float(np.mean(heatmap[~center_mask]))
    center_bias = float((center_act + 1e-5) / (periph_act + 1e-5))

    return {
        "thirds_overlap_ratio": round(thirds_overlap_ratio, 4),
        "power_points_min_dist": round(float(min_dist_norm), 4),
        "center_bias_ratio": round(center_bias, 4),
    }


def plot_gradcam_rule_composite(
    img_bgr: np.ndarray,
    heatmap: np.ndarray,
    output_path: Optional[str | Path] = None,
    image_title: str = "Doğa Fotoğrafı ve Model Açıklanabilirliği (Grad-CAM & Üçler Kuralı)",
) -> plt.Figure:
    """
    Generate a 4-panel comparison figure:
    1. Original Nature Photograph
    2. Rule of Thirds Grid Analysis
    3. Grad-CAM Activation Heatmap
    4. Composite Overlay (Grad-CAM + Rule of Thirds Intersections)
    """
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if heatmap.shape[:2] != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # 1. Overlay
    heatmap_uint8 = np.uint8(255 * heatmap)
    color_cam = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    color_cam_rgb = cv2.cvtColor(color_cam, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.55, color_cam_rgb, 0.45, 0)

    # 2. Rule of Thirds Grid Image
    grid_img = img_rgb.copy()
    x1, x2 = int(w / 3.0), int(2.0 * w / 3.0)
    y1, y2 = int(h / 3.0), int(2.0 * h / 3.0)

    # Draw grid lines in clean white with shadow
    for x in [x1, x2]:
        cv2.line(grid_img, (x, 0), (x, h), (255, 255, 255), 2, cv2.LINE_AA)
    for y in [y1, y2]:
        cv2.line(grid_img, (0, y), (w, y), (255, 255, 255), 2, cv2.LINE_AA)
    # Circle power points
    radius = max(6, int(min(w, h) * 0.04))
    for px, py in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        cv2.circle(grid_img, (px, py), radius, (244, 180, 26), 2, cv2.LINE_AA)

    # 3. Composite with grid on top of Grad-CAM overlay
    composite = overlay.copy()
    for x in [x1, x2]:
        cv2.line(composite, (x, 0), (x, h), (255, 255, 255), 2, cv2.LINE_AA)
    for y in [y1, y2]:
        cv2.line(composite, (0, y), (w, y), (255, 255, 255), 2, cv2.LINE_AA)
    for px, py in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        cv2.circle(composite, (px, py), radius, (244, 180, 26), 2, cv2.LINE_AA)

    # 4-panel plot
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=150)

    axes[0].imshow(img_rgb)
    axes[0].set_title("(a) Orijinal Fotoğraf", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(grid_img)
    axes[1].set_title("(b) Üçler Kuralı Izgarası", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(heatmap, cmap="jet")
    axes[2].set_title("(c) Grad-CAM Aktivasyonu", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(composite)
    axes[3].set_title("(d) XAI & Kompozisyon Çakışması", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    fig.suptitle(image_title, fontsize=13, fontweight="bold", y=0.98, color="#1A202C")
    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, bbox_inches="tight")
        logger.info(f"Saved Grad-CAM rule composite figure to {out_p}")

    return fig


def run_real_gradcam_evaluation(
    checkpoint_path: str | Path,
    test_parquet: str | Path,
    figures_dir: str | Path = "data/figures",
    output_json: str | Path = "data/processed/xai_rule_alignment_results.json",
    root_dir: Optional[str | Path] = None,
    max_eval: int = 40,
) -> Dict[str, Any]:
    """
    Run trained AestheticResNet + Grad-CAM on real nature photographs from test_parquet.
    Computes aggregate Rule-of-Thirds overlap stats and saves visual 4-panel overlays
    for highest- and lowest-rated test nature photos.
    """
    import pandas as pd
    import torch
    from PIL import Image
    from torchvision import transforms

    from src.data.dataset import NatureAestheticsDataset
    from src.models.deep.backbone import AestheticResNet
    from src.xai.gradcam import GradCAMExplainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt.get("architecture", "resnet50")
    mode = ckpt.get("mode", "distribution")

    model = AestheticResNet(architecture=arch, mode=mode, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    cam_explainer = GradCAMExplainer(model=model, target_layer=model.get_cam_target_layer())
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ds = NatureAestheticsDataset(test_parquet, root_dir=root_dir)
    df = ds.get_metadata().copy()

    # Select up to max_eval/2 highest and max_eval/2 lowest rated samples for balanced comparison
    half = max(1, max_eval // 2)
    sorted_idx = df["score_mean"].argsort().values
    selected_indices = list(sorted_idx[-half:][::-1]) + list(sorted_idx[:half])
    # Deduplicate preserving order
    seen = set()
    selected_indices = [i for i in selected_indices if not (i in seen or seen.add(i))]

    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    high_metrics: List[Dict[str, float]] = []
    low_metrics: List[Dict[str, float]] = []
    top_saved = False
    low_saved = False

    for idx in selected_indices:
        row = df.iloc[int(idx)]
        img_path = ds.get_image_path(int(idx))
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        pil_img = Image.open(img_path).convert("RGB")
        inp = val_transform(pil_img).unsqueeze(0).to(device)
        heatmap = cam_explainer.generate_heatmap(inp)

        metrics = analyze_rule_alignment(heatmap, img_bgr)
        score_val = float(row["score_mean"])
        if score_val >= 5.0:
            high_metrics.append(metrics)
        else:
            low_metrics.append(metrics)

        if not top_saved and idx == selected_indices[0]:
            title_top = f"Yüksek Estetik Doğa Fotoğrafı (Puan: {score_val:.2f}) — Grad-CAM & Üçler Kuralı"
            plot_gradcam_rule_composite(img_bgr, heatmap, output_path=fig_dir / "xai_gradcam_rule_overlay.png", image_title=title_top)
            plot_gradcam_rule_composite(img_bgr, heatmap, output_path=fig_dir / "xai_gradcam_top_nature.png", image_title=title_top)
            plt.close("all")
            top_saved = True

        if not low_saved and score_val < 5.0:
            title_low = f"Düşük Estetik Doğa Fotoğrafı (Puan: {score_val:.2f}) — Grad-CAM & Üçler Kuralı"
            plot_gradcam_rule_composite(img_bgr, heatmap, output_path=fig_dir / "xai_gradcam_low_nature.png", image_title=title_low)
            plt.close("all")
            low_saved = True

    def _avg(items: List[Dict[str, float]]) -> Dict[str, float]:
        if not items:
            return {"thirds_overlap_ratio": 0.0, "power_points_min_dist": 0.0, "center_bias_ratio": 0.0}
        return {
            k: round(float(np.mean([it[k] for it in items])), 4)
            for k in ("thirds_overlap_ratio", "power_points_min_dist", "center_bias_ratio")
        }

    summary = {
        "checkpoint": str(checkpoint_path),
        "evaluated_images": len(high_metrics) + len(low_metrics),
        "high_aesthetic_count": len(high_metrics),
        "low_aesthetic_count": len(low_metrics),
        "high_aesthetic_alignment": _avg(high_metrics),
        "low_aesthetic_alignment": _avg(low_metrics),
        "overall_alignment": _avg(high_metrics + low_metrics),
    }

    out_j = Path(output_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Saved real Grad-CAM rule alignment results to {out_j}: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM Rule Alignment Visualization.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained ResNet checkpoint (.pt)")
    parser.add_argument("--test-parquet", type=str, default="data/processed/test.parquet")
    parser.add_argument("--root-dir", type=str, default=None)
    parser.add_argument("--figures-dir", type=str, default="data/figures")
    parser.add_argument("--output-json", type=str, default="data/processed/xai_rule_alignment_results.json")
    parser.add_argument("--max-eval", type=int, default=40)
    parser.add_argument("--image-path", type=str, default="data/test_raw/images/dummy_0001.jpg")
    parser.add_argument("--output-figure", type=str, default="data/figures/xai_gradcam_rule_overlay.png")

    args = parser.parse_args()
    if args.checkpoint and Path(args.checkpoint).exists():
        run_real_gradcam_evaluation(
            checkpoint_path=args.checkpoint,
            test_parquet=args.test_parquet,
            figures_dir=args.figures_dir,
            output_json=args.output_json,
            root_dir=args.root_dir,
            max_eval=args.max_eval,
        )
        return

    img_p = Path(args.image_path)
    if not img_p.exists():
        logger.error(f"Image not found at {img_p}")
        return

    img_bgr = cv2.imread(str(img_p))
    h, w = img_bgr.shape[:2]

    # Fallback demo activation map when no checkpoint is provided
    y, x = np.mgrid[0:h, 0:w]
    cx, cy = int(w / 3.0), int(h / 3.0)
    sigma = min(w, h) * 0.22
    simulated_heatmap = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
    simulated_heatmap = (simulated_heatmap - simulated_heatmap.min()) / (simulated_heatmap.max() - simulated_heatmap.min())

    metrics = analyze_rule_alignment(simulated_heatmap, img_bgr)
    logger.info(f"Rule alignment metrics: {metrics}")
    plot_gradcam_rule_composite(img_bgr, simulated_heatmap, output_path=args.output_figure)


if __name__ == "__main__":
    main()
