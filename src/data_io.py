"""
Data loading for the pipeline. Every loader returns a list of dicts:
    {"raw": uint8 HxW grayscale image, "mask": int32 HxW instance mask (0 = background, k = particle k), "name": str}

Two input layouts are supported:

1. load_folders  - <root>/images/<name>.png and <root>/masks/<name>.png (the bundled sample format)
2. load_coco     - image files plus one COCO-format JSON with polygon annotations. This is the format the
                   OpenCrystalData paper (Barhate et al., 2024) documents for Dataset-3 (polystyrene
                   microspheres): "annotations stored in the provided JSON file, following the COCO format ...
                   in the form of a bounding contour". Only polygon segmentations are read; the exact file
                   names/layout on Kaggle have not been inspected, so check the first run's printed summary.
"""
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def _resize_pair(img, mask, max_side):
    """Downscale so the longer side equals max_side (no upscaling); masks use nearest-neighbour."""
    if not max_side or max(img.shape) <= max_side:
        return img, mask
    s = max_side / max(img.shape)
    size = (int(round(img.shape[1] * s)), int(round(img.shape[0] * s)))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))


def load_folders(root, max_images=None, max_side=None):
    img_dir, mask_dir = os.path.join(root, "images"), os.path.join(root, "masks")
    items = []
    for fn in sorted(os.listdir(img_dir)):
        stem = os.path.splitext(fn)[0]
        mpath = next((os.path.join(mask_dir, stem + e) for e in (".png", ".tif", ".tiff")
                      if os.path.exists(os.path.join(mask_dir, stem + e))), None)
        if mpath is None:
            continue
        img = cv2.imread(os.path.join(img_dir, fn), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mpath, cv2.IMREAD_UNCHANGED).astype(np.int32)
        img, mask = _resize_pair(img, mask, max_side)
        items.append({"raw": img, "mask": mask, "name": stem})
        if max_images and len(items) >= max_images:
            break
    if not items:
        raise SystemExit(f"No image/mask pairs found under {root} (expected images/ and masks/ folders)")
    return items


def load_coco(image_root, json_path, max_images=None, max_side=None):
    """Read images found anywhere under image_root and rasterize COCO polygons into instance masks."""
    with open(json_path) as f:
        coco = json.load(f)

    # Index files by base name so the JSON's file_name may include folder prefixes.
    index = {}
    for dirpath, _, files in os.walk(image_root):
        for fn in files:
            index.setdefault(fn, os.path.join(dirpath, fn))

    anns_by_image = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_image[a["image_id"]].append(a)

    items, missing, non_polygon = [], 0, 0
    for info in coco["images"]:
        path = index.get(os.path.basename(info["file_name"]))
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
        if img is None:
            missing += 1
            continue
        mask = np.zeros(img.shape, dtype=np.int32)
        k = 0
        for a in anns_by_image.get(info["id"], []):
            seg = a.get("segmentation")
            if not isinstance(seg, list) or not seg or a.get("iscrowd", 0):
                non_polygon += 1          # RLE / missing polygons are not supported
                continue
            k += 1
            for poly in seg:              # one particle may have several polygon parts
                pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                if len(pts) >= 3:
                    # Later annotations overwrite earlier ones where polygons overlap.
                    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], k)
        img, mask = _resize_pair(img, mask, max_side)
        items.append({"raw": img, "mask": mask, "name": os.path.basename(info["file_name"])})
        if max_images and len(items) >= max_images:
            break

    print(f"[data] COCO: {len(items)} images loaded, {missing} listed in JSON but not found on disk, "
          f"{non_polygon} annotations skipped (not polygons)")
    if not items:
        raise SystemExit("No images could be matched to the COCO file; check --data and --coco-json")
    return items
