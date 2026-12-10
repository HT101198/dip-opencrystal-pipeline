"""
Aim 2: segment particles and validate size/shape against ground truth.

Method (matching the proposal):
  - Otsu thresholding as a naive baseline (assumes bright particles on a dark background, which is NOT
    how the PolyS beads look: they are dark rings with bright centres on a light background)
  - Dark-ring segmentation: subtract the background, keep unusually dark pixels (the bead outline), close
    gaps in the ring, fill the holes, and filter by size and solidity. Built for the real PolyS images.
  - Watershed (on the distance transform) to split touching beads (applied to the dark-ring mask)
  - Metrics: mean absolute error of particle size (equivalent diameter, px)
             and IoU between matched predicted / ground-truth particles
"""
import numpy as np
import cv2
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import regionprops, label


def otsu_mask(img, min_area=40):
    blur = cv2.GaussianBlur(img, (0, 0), 1.0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lab = label(binary > 0)
    # drop tiny specks
    for r in regionprops(lab):
        if r.area < min_area:
            lab[lab == r.label] = 0
    return lab > 0


def segment_otsu(img, min_area=40):
    """Baseline: connected components of the Otsu mask (touching particles merge)."""
    return label(otsu_mask(img, min_area=min_area))


def _background(img):
    """Smooth background estimate: a large median filter on a quarter-size copy (fast), resized back."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(3, (min(small.shape) // 8) | 1)          # odd kernel, about 1/8 of the shorter side
    bg = cv2.medianBlur(small, min(k, 99))
    return cv2.resize(bg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def dark_ring_mask(img, k=6.0, close=9, min_area=300, min_solidity=0.8):
    """
    Bead mask for light-background images in which particles have a dark outline.
    k: how many robust standard deviations darker than the background a pixel must be (higher = stricter)
    close: size (px) of the closing that joins gaps in the outline before holes are filled
    min_area (px), min_solidity: drop specks and ragged shapes (smears, cut-off fragments)
    Defaults were tuned on 512-px-wide PolyS images (150 um beads, about 65 px across).
    """
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    d = _background(img) - sm                                   # positive where darker than the background
    mad = np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6
    ring = (d > k * mad + 8).astype(np.uint8)
    ring = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    filled = ndimage.binary_fill_holes(ring).astype(np.uint8)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    lab = label(filled > 0)
    for r in regionprops(lab):
        if r.area < min_area or r.solidity < min_solidity:
            lab[lab == r.label] = 0
    return lab > 0


def segment_dark_ring(img, k=6.0, close=9, min_area=300):
    """Connected components of the dark-ring mask (touching beads merge)."""
    return label(dark_ring_mask(img, k=k, close=close, min_area=min_area))


def segment_dark_ring_watershed(img, k=6.0, close=9, min_area=300, min_distance=20):
    """Dark-ring mask followed by a distance-transform watershed to split touching beads."""
    mask = dark_ring_mask(img, k=k, close=close, min_area=min_area, min_solidity=0.6)
    dist = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=label(mask), exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    return watershed(-dist, markers, mask=mask)


# ---------------------------------------------------------------- evaluation
def _relabel(lab):
    """Map arbitrary ids to 1..N (0 stays background); return relabelled array and N."""
    ids = np.unique(lab)
    ids = ids[ids != 0]
    out = np.zeros(lab.shape, dtype=np.int64)
    nz = lab != 0
    out[nz] = np.searchsorted(ids, lab[nz]) + 1
    return out, len(ids)


def evaluate(pred_lab, gt_lab, iou_thresh=0.3):
    """
    One-to-one matching of ground-truth and predicted particles by IoU (greedy, highest IoU first).
    All pairwise overlaps come from a single bincount, so cost does not grow with particles x image size.
    Returns per-matched-particle size errors (equivalent-diameter difference, px) and IoUs, plus TP/FP/FN.
    """
    g, n_g = _relabel(gt_lab)
    p, n_p = _relabel(pred_lab)
    if n_g == 0 or n_p == 0:
        return {"size_err": [], "iou": [], "tp": 0, "fp": n_p, "fn": n_g}

    counts = np.bincount((g * (n_p + 1) + p).ravel(), minlength=(n_g + 1) * (n_p + 1)).reshape(n_g + 1, n_p + 1)
    inter = counts[1:, 1:].astype(np.float64)
    area_g = counts[1:, :].sum(axis=1).astype(np.float64)
    area_p = counts[:, 1:].sum(axis=0).astype(np.float64)
    iou = inter / (area_g[:, None] + area_p[None, :] - inter)

    size_err, ious, used_g, used_p = [], [], set(), set()
    for flat in np.argsort(iou, axis=None)[::-1]:
        gi, pi = divmod(int(flat), n_p)
        if iou[gi, pi] < iou_thresh:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi)
        ious.append(float(iou[gi, pi]))
        size_err.append(abs(np.sqrt(4 * area_g[gi] / np.pi) - np.sqrt(4 * area_p[pi] / np.pi)))
    tp = len(used_g)
    return {"size_err": size_err, "iou": ious, "tp": tp, "fp": n_p - tp, "fn": n_g - tp}


def summarize(results):
    """Aggregate per-image evaluate() outputs into dataset-level metrics."""
    size_err = np.concatenate([r["size_err"] for r in results]) if results else np.array([])
    ious = np.concatenate([r["iou"] for r in results]) if results else np.array([])
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "size_MAE_px": float(size_err.mean()) if size_err.size else float("nan"),
        "mean_IoU": float(ious.mean()) if ious.size else float("nan"),
        "precision": precision, "recall": recall, "F1": f1,
    }
