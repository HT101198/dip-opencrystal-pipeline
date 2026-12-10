"""
Aim 2: segment particles and validate size/shape against ground truth.

Method (matching the proposal):
  - Otsu thresholding as an interpretable baseline
  - Watershed (on the distance transform) to split touching particles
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


def segment_otsu(img):
    """Baseline: connected components of the Otsu mask (touching particles merge)."""
    return label(otsu_mask(img))


def segment_watershed(img, min_distance=7):
    """Otsu mask + distance-transform watershed to separate touching particles."""
    mask = otsu_mask(img)
    dist = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=label(mask), exclude_border=False)
    markers = np.zeros_like(mask, dtype=np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    return watershed(-dist, markers, mask=mask)


# ---------------------------------------------------------------- evaluation
def _iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def evaluate(pred_lab, gt_lab, iou_thresh=0.3):
    """
    Greedy match each GT particle to its best-overlapping prediction.
    Returns dict with per-particle size errors and IoUs, plus detection counts.
    """
    gt_ids = [i for i in np.unique(gt_lab) if i != 0]
    pr_ids = [i for i in np.unique(pred_lab) if i != 0]
    used = set()
    size_err, ious = [], []
    tp = 0
    for g in gt_ids:
        gmask = gt_lab == g
        best, best_iou = None, 0.0
        for p in pr_ids:
            if p in used:
                continue
            v = _iou(gmask, pred_lab == p)
            if v > best_iou:
                best, best_iou = p, v
        if best is not None and best_iou >= iou_thresh:
            used.add(best)
            tp += 1
            ious.append(best_iou)
            d_gt = np.sqrt(4 * gmask.sum() / np.pi)
            d_pr = np.sqrt(4 * (pred_lab == best).sum() / np.pi)
            size_err.append(abs(d_gt - d_pr))
    fp = len(pr_ids) - tp
    fn = len(gt_ids) - tp
    return {"size_err": size_err, "iou": ious, "tp": tp, "fp": fp, "fn": fn}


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
