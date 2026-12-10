"""
Write a small, fully synthetic sample dataset to data/sample/ in the folder format
that run_pipeline.py expects:

    data/sample/images/img_000.png ...   8-bit grayscale degraded images
    data/sample/masks/img_000.png  ...   8-bit instance masks (0 = background, k = particle k)

The images are simulated (no real microscope data), so they can be shared freely.
They imitate the degradations the project targets: uneven lighting, blur, noise and
(optionally) periodic stripes. The fixed seed makes the files reproducible.

Usage:  python scripts/make_sample_data.py [--n 12] [--seed 2026]
"""
import argparse
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from synthetic_data import make_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="number of images to write")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sample"))
    args = ap.parse_args()

    img_dir, mask_dir = os.path.join(args.out, "images"), os.path.join(args.out, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for i, item in enumerate(make_dataset(args.n, seed=args.seed)):
        cv2.imwrite(os.path.join(img_dir, f"img_{i:03d}.png"), item["raw"])
        # particle ids stay below 255 here, so uint8 is enough for the instance mask
        cv2.imwrite(os.path.join(mask_dir, f"img_{i:03d}.png"), item["mask"].astype("uint8"))
    print(f"wrote {args.n} image/mask pairs to {args.out}")


if __name__ == "__main__":
    main()
