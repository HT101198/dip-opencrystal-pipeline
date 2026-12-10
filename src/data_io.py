"""
Data loading for the pipeline. Every loader returns a list of dicts:
    {"raw": uint8 HxW grayscale image, "mask": int32 HxW instance mask (0 = background, k = particle k), "name": str}

Two input layouts are supported:

1. load_folders  - <root>/images/<name>.png and <root>/masks/<name>.png (the bundled sample format)
2. load_coco     - image files plus one COCO-format JSON with polygon annotations (OpenCrystalData
                   Dataset-3, polystyrene microspheres, file PolyS.json). In that file "segmentation" is a
                   list of polygons ([[x1, y1, x2, y2, ...], ...]); the "area" field is the bounding-box area
                   and is never used here. Only polygon segmentations are read.
"""
import json
import os
import random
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


def _build_path_index(image_root):
    """Map every trailing path suffix (e.g. 'a.png', 'PS150_0.01wt/a.png', ...) to the files that end with it."""
    index = defaultdict(list)
    for dirpath, _, files in os.walk(image_root):
        for fn in files:
            full = os.path.join(dirpath, fn)
            parts = os.path.relpath(full, image_root).replace("\\", "/").split("/")
            for k in range(1, len(parts) + 1):
                index["/".join(parts[-k:])].append(full)
    return index


def _resolve(index, file_name):
    """
    Find the file for a JSON file_name. Base names repeat across folders in PolyS.json (1602 of 2300),
    so match the longest path suffix that exists and accept it only if it is unique.
    """
    parts = file_name.replace("\\", "/").split("/")
    # Never fall back to the bare file name when the JSON gives a folder: the same name exists in other
    # folders and would silently pair the annotations with the wrong picture. Keep at least parent/name.
    for k in range(len(parts), min(2, len(parts)) - 1, -1):
        hits = index.get("/".join(parts[-k:]), [])
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None        # ambiguous: refuse to guess
    return None


def load_coco(image_root, json_path, max_images=None, max_side=None, only_annotated=True, sample_seed=None):
    """
    Read images found under image_root and rasterize COCO polygons into instance masks (uint16).

    only_annotated: skip images that have no polygon annotation (about half of PolyS.json); they would
                    otherwise count every particle found as a false positive.
    sample_seed:    with max_images, pick a random subset (reproducible) instead of the first N, so the
                    subset covers many bead sizes and concentrations rather than one folder.
    """
    with open(json_path) as f:
        coco = json.load(f)
    index = _build_path_index(image_root)

    anns_by_image = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_image[a["image_id"]].append(a)

    infos = list(coco["images"])
    if only_annotated:
        infos = [i for i in infos if anns_by_image.get(i["id"])]
    # Work only with images that exist on disk (a partial download is fine); say how many were absent.
    paths = {i["id"]: _resolve(index, i["file_name"]) for i in infos}
    missing = sum(p is None for p in paths.values())
    infos = [i for i in infos if paths[i["id"]] is not None]
    if sample_seed is not None:
        random.Random(sample_seed).shuffle(infos)

    items, non_polygon, unreadable = [], 0, 0
    for info in infos:
        if max_images and len(items) >= max_images:
            break
        path = paths[info["id"]]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            unreadable += 1
            continue
        mask = np.zeros(img.shape, dtype=np.uint16)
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
                    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], int(k))
        img, mask = _resize_pair(img, mask, max_side)
        items.append({"raw": img, "mask": mask, "name": info["file_name"]})

    print(f"[data] COCO: {len(items)} images loaded; {missing} listed in the JSON but not on disk (ignored), "
          f"{unreadable} unreadable, {non_polygon} annotations skipped (not polygons)")
    if not items:
        raise SystemExit("No images could be matched to the COCO file; check --data and --coco-json")
    return items
