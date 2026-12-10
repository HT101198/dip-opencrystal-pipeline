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


def segment_otsu(img, min_area=40):
    """Baseline: connected components of the Otsu mask (touching particles merge)."""
    return label(otsu_mask(img, min_area=min_area))


def segment_watershed(img, min_distance=7, min_area=40):
    """
    Otsu mask + distance-transform watershed to separate touching particles.
    min_distance (px) is the smallest allowed spacing between particle centres; min_area (px) drops specks.
    Both defaults were tuned on 256-px synthetic images and must be rescaled for real image resolutions.
    """
    mask = otsu_mask(img, min_area=min_area)
    dist = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=label(mask), exclude_border=False)
    markers = np.zeros_like(mask, dtype=np.int32)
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
