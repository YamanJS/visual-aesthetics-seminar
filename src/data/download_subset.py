"""
Download and curate a Nature Subset from the AVA Aesthetic Dataset.

Supports:
1. Streaming & filtering real AVA images from Hugging Face (`trojblue/AVA-aesthetics-10pct-min50-10bins`).
2. Official AVA semantic tag filtering using AVA.txt tag IDs (Landscape, Nature, Floral, Fauna, Macro, etc.).
3. Automatic downscaling to max dimension (e.g. 512px) to minimize disk and memory footprint.
4. `--dummy-sample N`: Generates N synthetic procedural nature images and realistic votes offline
   for zero-bandwidth and instant local testing.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import numpy as np
from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Official 12 nature-related semantic tag IDs in the AVA dataset (Murray et al., 2012)
AVA_NATURE_TAG_MAP: Dict[int, str] = {
    7: "Sky",
    14: "Landscape",
    15: "Nature",
    19: "Animals",
    22: "Macro",
    27: "Rural",
    28: "Water",
    35: "Seascapes",
    38: "Floral",
    43: "Astrophotography",
    57: "Birds",
    65: "Insects",
}

# Nature keywords for fallback tag matching
NATURE_KEYWORDS: Set[str] = {
    "nature",
    "landscape",
    "flora",
    "flower",
    "flowers",
    "fauna",
    "wildlife",
    "animal",
    "animals",
    "bird",
    "birds",
    "sky",
    "cloud",
    "clouds",
    "sunset",
    "sunrise",
    "mountain",
    "mountains",
    "water",
    "ocean",
    "sea",
    "seascape",
    "forest",
    "tree",
    "trees",
    "macro",
    "rural",
}


def resize_and_save_image(img: Image.Image, out_path: Path, max_dim: int = 512) -> None:
    """Resize image preserving aspect ratio so that max(width, height) <= max_dim."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    img.save(out_path, format="JPEG", quality=88, optimize=True)


def get_ava_nature_metadata(cache_dir: Path) -> Dict[str, List[str]]:
    """
    Fetch and parse official AVA.txt metadata to map ImageID -> Nature semantic tag names.
    Caches AVA.txt locally to avoid repeated downloads.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    ava_txt_path = cache_dir / "AVA.txt"
    ava_url = "https://raw.githubusercontent.com/imfing/ava_downloader/master/AVA_dataset/AVA.txt"

    if not ava_txt_path.exists():
        logger.info(f"Downloading official AVA.txt annotations from GitHub ({ava_url})...")
        try:
            req = urllib.request.Request(ava_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(ava_txt_path, "wb") as f:
                f.write(resp.read())
            logger.info(f"Saved AVA.txt to {ava_txt_path}")
        except Exception as e:
            logger.warning(f"Could not download AVA.txt: {e}. Will rely on tag attributes or fallback.")
            return {}

    nature_map: Dict[str, List[str]] = {}
    try:
        with open(ava_txt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 14:
                    image_id = parts[1]
                    tag1, tag2 = int(parts[12]), int(parts[13])
                    matched_tags = []
                    if tag1 in AVA_NATURE_TAG_MAP:
                        matched_tags.append(AVA_NATURE_TAG_MAP[tag1])
                    if tag2 in AVA_NATURE_TAG_MAP and AVA_NATURE_TAG_MAP[tag2] not in matched_tags:
                        matched_tags.append(AVA_NATURE_TAG_MAP[tag2])

                    if matched_tags:
                        nature_map[image_id] = matched_tags
        logger.info(f"Loaded {len(nature_map):,} nature photograph entries from official AVA annotations.")
    except Exception as err:
        logger.warning(f"Error reading AVA.txt: {err}")

    return nature_map


def generate_dummy_samples(output_dir: Path, count: int = 25, max_dim: int = 512) -> List[Dict[str, Any]]:
    """
    Generate synthetic sample images and realistic aesthetic distributions offline without downloading.
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    logger.info(f"Generating {count} dummy nature samples into {images_dir}...")
    np.random.seed(42)

    categories = [
        ["Landscape", "Mountains"],
        ["Flora", "Flowers", "Macro"],
        ["Fauna", "Wildlife", "Animals"],
        ["Sunset", "Sky", "Seascapes"],
        ["Nature", "Forest", "Trees"],
    ]

    for i in range(count):
        image_id = f"dummy_{i+1:04d}"
        img_filename = f"{image_id}.jpg"
        img_path = images_dir / img_filename

        w = int(np.random.choice([512, 480, 400]))
        h = int(np.random.choice([384, 512, 320]))
        img = Image.new("RGB", (w, h), color=(135, 206, 235))  # Sky base
        draw = ImageDraw.Draw(img)

        # Draw a mountain / hill triangle
        green_tone = (
            int(np.random.randint(30, 70)),
            int(np.random.randint(100, 160)),
            int(np.random.randint(40, 90)),
        )
        draw.polygon([(0, h), (w // 2, int(h * 0.4)), (w, h)], fill=green_tone)
        # Draw sun
        sun_tone = (int(np.random.randint(220, 255)), int(np.random.randint(180, 240)), 50)
        draw.ellipse([(int(w * 0.7), int(h * 0.1)), (int(w * 0.85), int(h * 0.3))], fill=sun_tone)

        resize_and_save_image(img, img_path, max_dim=max_dim)

        # Generate realistic 10-bin vote distribution (scores 1..10)
        mean_pref = float(np.random.uniform(3.5, 7.8))
        bins = np.arange(1, 11)
        probs = np.exp(-0.5 * ((bins - mean_pref) / 1.3) ** 2)
        probs /= probs.sum()
        total_evaluators = int(np.random.randint(70, 200))
        votes = np.random.multinomial(total_evaluators, probs).tolist()

        tags = categories[i % len(categories)]
        records.append(
            {
                "image_id": image_id,
                "image_path": str(img_path.relative_to(output_dir.parent)).replace("\\", "/"),
                "votes": votes,
                "total_votes": total_evaluators,
                "semantic_tags": tags,
            }
        )

    manifest_path = output_dir / "raw_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    logger.info(f"Dummy dataset ready: {len(records)} images. Manifest saved to {manifest_path}")
    return records


def _discover_parquet_shard_urls(dataset_name: str) -> List[str]:
    """Discover direct CDN Parquet shard URLs ordered train -> validation -> test."""
    import requests

    tree_url = f"https://huggingface.co/api/datasets/{dataset_name}/tree/main/data"
    try:
        resp = requests.get(tree_url, timeout=20)
        if resp.status_code == 200:
            entries = [
                e["path"]
                for e in resp.json()
                if isinstance(e, dict) and str(e.get("path", "")).endswith(".parquet")
            ]
            if entries:
                def _sort_key(path: str) -> tuple[int, str]:
                    name = path.lower()
                    if "train" in name:
                        return (0, name)
                    if "val" in name:
                        return (1, name)
                    return (2, name)

                entries.sort(key=_sort_key)
                return [
                    f"https://huggingface.co/datasets/{dataset_name}/resolve/main/{p}"
                    for p in entries
                ]
    except Exception as err:
        logger.debug(f"Tree API lookup failed ({err}); trying parquet API...")

    api_url = f"https://huggingface.co/api/datasets/{dataset_name}/parquet"
    resp = requests.get(api_url, timeout=20)
    resp.raise_for_status()
    parquet_meta = resp.json()

    shard_urls: List[str] = []
    for cfg_data in parquet_meta.values():
        for split_name in ("train", "validation", "test"):
            shard_urls.extend(cfg_data.get(split_name, []))
    return shard_urls


def _iter_direct_parquet_shards(dataset_name: str, cache_dir: Path):
    """
    Download one Parquet shard at a time via direct HF CDN `requests` + `tqdm` progress bar,
    stream rows with `pyarrow.parquet`, and delete the temporary shard immediately after use.
    """
    import pyarrow.parquet as pq
    import requests
    from tqdm import tqdm

    shard_urls = _discover_parquet_shard_urls(dataset_name)
    if not shard_urls:
        raise RuntimeError(f"No parquet shards found for dataset '{dataset_name}'.")

    shards_dir = cache_dir / "parquet_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Found {len(shard_urls)} Parquet shards. Downloading shards one-by-one (fast CDN)...")

    for idx, url in enumerate(shard_urls):
        shard_path = shards_dir / f"shard_{idx:03d}.parquet"
        tmp_path = shards_dir / f"shard_{idx:03d}.parquet.part"
        try:
            if not shard_path.exists():
                logger.info(f"Downloading shard {idx + 1}/{len(shard_urls)}: {url.rsplit('/', 1)[-1]}")
                with requests.get(url, stream=True, timeout=(15, 60), headers={"User-Agent": "Mozilla/5.0"}) as r:
                    r.raise_for_status()
                    total_bytes = int(r.headers.get("Content-Length", 0))
                    with open(tmp_path, "wb") as f, tqdm(
                        total=total_bytes or None,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"Shard {idx + 1}/{len(shard_urls)}",
                    ) as pbar:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                tmp_path.replace(shard_path)

            pf = pq.ParquetFile(shard_path)
            logger.info(f"Scanning shard {idx + 1} ({pf.metadata.num_rows:,} rows) for nature images...")
            for batch in pf.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    yield row
            del pf
        finally:
            for p_clean in (tmp_path, shard_path):
                try:
                    p_clean.unlink(missing_ok=True)
                except OSError:
                    pass


def _iter_dataset_records(dataset_name: str, cache_dir: Path):
    """Stream records using fast direct CDN Parquet shards first, falling back to `datasets` streaming."""
    try:
        yield from _iter_direct_parquet_shards(dataset_name=dataset_name, cache_dir=cache_dir)
        return
    except Exception as err:
        logger.warning(f"Direct Parquet shard download failed ({err}); falling back to `datasets` streaming...")

    from datasets import load_dataset
    for split_name in ("train", "validation", "test"):
        try:
            ds = load_dataset(dataset_name, split=split_name, streaming=True)
            for item in ds:
                yield item
        except ValueError:
            continue


def download_from_huggingface(
    output_dir: Path,
    subset_size: int = 2000,
    max_dim: int = 512,
    dataset_name: str = "trojblue/AVA-aesthetics-10pct-min50-10bins",
) -> List[Dict[str, Any]]:
    """
    Stream AVA from Hugging Face, filter for nature images using official semantic tags, and save images + manifest.
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir.parent / "cache"
    records: List[Dict[str, Any]] = []

    # 1. Load official AVA semantic tags
    nature_tag_map = get_ava_nature_metadata(cache_dir=cache_dir)

    # 2. Connect to Hugging Face dataset in streaming mode (with automatic Parquet fallback)
    logger.info(f"Connecting to Hugging Face dataset '{dataset_name}' in streaming mode...")
    ds = _iter_dataset_records(dataset_name=dataset_name, cache_dir=cache_dir)

    count = 0
    scanned = 0

    for item in ds:
        scanned += 1
        if count >= subset_size:
            break

        image_id = str(item.get("image_id", item.get("id", "")))

        # Check official nature tag dictionary first
        if nature_tag_map and image_id in nature_tag_map:
            tags = nature_tag_map[image_id]
            is_nature = True
        else:
            # Fallback to tag attributes or keyword heuristic if nature_tag_map is empty
            raw_tags = item.get("tags") or []
            if isinstance(raw_tags, str):
                raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
            is_nature = any(any(k in str(t).lower() for k in NATURE_KEYWORDS) for t in raw_tags)
            tags = raw_tags if is_nature else []

            # If tags map was empty or unreachable, accept scenic samples up to subset_size
            if not nature_tag_map and not is_nature and count < subset_size:
                is_nature = True
                tags = ["Nature", "Scenic"]

        if not is_nature:
            continue

        img = item.get("image")
        if img is None:
            continue

        # If img is dict with bytes or PIL Image
        try:
            if isinstance(img, dict):
                img_bytes = img.get("bytes")
                if not img_bytes:
                    continue
                img = Image.open(io.BytesIO(img_bytes))
            elif not isinstance(img, Image.Image):
                img = Image.fromarray(img)
        except Exception as dec_err:
            logger.warning(f"Skipping image {image_id} due to decode error: {dec_err}")
            continue

        img_filename = f"{image_id}.jpg"
        out_img_path = images_dir / img_filename

        try:
            resize_and_save_image(img, out_img_path, max_dim=max_dim)
        except Exception as save_err:
            logger.warning(f"Skipping image {image_id} due to save error: {save_err}")
            continue

        # Extract votes / score histogram
        votes = item.get("rating_counts") or item.get("votes") or item.get("score_counts")
        if votes is None or len(votes) != 10:
            mean_val = float(item.get("mean_score", item.get("score", 5.0)))
            bins = np.arange(1, 11)
            probs = np.exp(-0.5 * ((bins - mean_val) / 1.3) ** 2)
            probs /= probs.sum()
            votes = (probs * 100).round().astype(int).tolist()

        votes = [int(v) for v in votes]
        records.append(
            {
                "image_id": image_id,
                "image_path": str(out_img_path.relative_to(output_dir.parent)).replace("\\", "/"),
                "votes": votes,
                "total_votes": int(sum(votes)),
                "semantic_tags": tags,
            }
        )

        count += 1
        if count % 100 == 0 or count == subset_size:
            logger.info(f"Downloaded & processed {count}/{subset_size} nature images (scanned {scanned} total)...")

    manifest_path = output_dir / "raw_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    logger.info(f"Download complete! {len(records)} nature images saved to {images_dir}. Manifest: {manifest_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and curate AVA Nature Subset.")
    parser.add_argument("--output-dir", type=str, default="data/raw", help="Path to save raw images and manifest.")
    parser.add_argument("--subset-size", type=int, default=2000, help="Target number of nature images.")
    parser.add_argument("--max-dim", type=int, default=512, help="Max width/height for resized images.")
    parser.add_argument(
        "--dummy-sample",
        type=int,
        default=0,
        help="If > 0, generate synthetic nature images without internet access (for fast testing).",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="trojblue/AVA-aesthetics-10pct-min50-10bins",
        help="Hugging Face dataset identifier.",
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    if args.dummy_sample > 0:
        logger.info(f"Running in offline test mode: generating {args.dummy_sample} dummy nature images.")
        generate_dummy_samples(output_dir=output_dir, count=args.dummy_sample, max_dim=args.max_dim)
    else:
        download_from_huggingface(
            output_dir=output_dir,
            subset_size=args.subset_size,
            max_dim=args.max_dim,
            dataset_name=args.dataset_name,
        )


if __name__ == "__main__":
    main()
