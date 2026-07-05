# prepare_kaggle.py
"""
Convert Kaggle Statoil/C-CORE Iceberg dataset (train.json)
into PNG images + labels.csv that our training pipeline can use.

Usage (from project root):
    python prepare_kaggle.py \
        --input data/train.json \
        --out-images data/images \
        --out-csv data/labels.csv
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def normalize_image(arr: np.ndarray) -> np.ndarray:
    """
    Normalize a (H, W, C) float32 array to uint8 [0, 255] per-image.
    """
    arr = arr.astype(np.float32)
    min_v = arr.min()
    max_v = arr.max()

    if max_v - min_v < 1e-6:
        # Avoid division by zero – image is essentially constant
        return np.zeros_like(arr, dtype=np.uint8)

    arr = (arr - min_v) / (max_v - min_v)
    arr = (arr * 255.0).clip(0, 255)
    return arr.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(
        description="Convert Kaggle iceberg train.json to PNGs + labels.csv"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/train.json",
        help="Path to Kaggle train.json",
    )
    parser.add_argument(
        "--out-images",
        type=str,
        default="data/images",
        help="Output directory for PNG images",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="data/labels.csv",
        help="Output CSV file with columns: image_path,label",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_img_dir = Path(args.out_images)
    out_csv_path = Path(args.out_csv)

    if not input_path.exists():
        raise FileNotFoundError(f"Input JSON not found: {input_path}")

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading JSON from {input_path} ...")
    with open(input_path, "r") as f:
        data = json.load(f)

    rows = []
    num_samples = len(data)
    print(f"Found {num_samples} samples in train.json")

    for idx, sample in enumerate(data):
        # Kaggle format: band_1, band_2 are flat 75*75 lists
        band1 = np.array(sample["band_1"]).reshape(75, 75)
        band2 = np.array(sample["band_2"]).reshape(75, 75)

        # Create a 3rd channel (here: simple average of band1 & band2)
        band3 = (band1 + band2) / 2.0

        # Stack into (H, W, C)
        img_stack = np.stack([band1, band2, band3], axis=-1)

        # Normalize to uint8 [0, 255]
        img_uint8 = normalize_image(img_stack)

        # Convert to PIL image and save as PNG
        filename = f"img_{idx:05d}.png"
        out_path = out_img_dir / filename
        Image.fromarray(img_uint8).save(out_path)

        label = int(sample["is_iceberg"])  # 1 = iceberg, 0 = ship
        rows.append({"image_path": filename, "label": label})

        if (idx + 1) % 100 == 0 or (idx + 1) == num_samples:
            print(f"Processed {idx + 1}/{num_samples} images", end="\r")

    print()  # newline after progress

    # Save labels.csv
    df = pd.DataFrame(rows)
    df.to_csv(out_csv_path, index=False)
    print(f"Saved {len(df)} rows to {out_csv_path}")
    print(f"Images saved to {out_img_dir.resolve()}")


if __name__ == "__main__":
    main()
