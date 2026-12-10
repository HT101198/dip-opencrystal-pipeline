"""
Run with:  python -m pytest tests/    (or simply:  python tests/test_data_and_eval.py)

These tests need no dataset. They build tiny throw-away images and a PolyS-style COCO file in a temporary
folder, so the loader, the metrics and the bead segmenter can be checked without downloading anything.
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data_io import load_coco                                                   # noqa: E402
from aim2_segmentation import evaluate, segment_dark_ring, segment_dark_ring_watershed  # noqa: E402


def _beads(centres, radius=30, shape=(256, 320)):
    """Light background with dark-ringed, bright-centred discs (the look of the PolyS beads) and exact masks."""
    img = np.full(shape, 200, np.uint8)
    mask = np.zeros(shape, np.uint16)
    for k, (cy, cx) in enumerate(centres, start=1):
        cv2.circle(img, (cx, cy), radius, 60, 5)             # dark outline
        cv2.circle(img, (cx, cy), radius - 4, 215, -1)       # bright centre
        cv2.circle(mask, (cx, cy), radius, k, -1)
    return cv2.GaussianBlur(img, (0, 0), 1.0), mask


def _poly(mask, k):
    cnts, _ = cv2.findContours((mask == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=cv2.contourArea).reshape(-1).tolist()


def _write_coco(tmp, entries):
    """entries: list of (file_name, image, mask or None). Returns the JSON path."""
    images, anns = [], []
    for i, (fn, img, mask) in enumerate(entries, start=1):
        os.makedirs(os.path.dirname(os.path.join(tmp, fn)), exist_ok=True)
        cv2.imwrite(os.path.join(tmp, fn), img)
        images.append({"id": i, "file_name": fn, "width": img.shape[1], "height": img.shape[0]})
        if mask is not None:
            for k in [k for k in np.unique(mask) if k != 0]:
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1,
                             "segmentation": [_poly(mask, k)], "iscrowd": 0})
    path = os.path.join(tmp, "PolyS.json")
    json.dump({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "Spherical"}]}, open(path, "w"))
    return path


def test_coco_roundtrip():
    img, mask = _beads([(80, 90), (160, 220)])
    with tempfile.TemporaryDirectory() as tmp:
        j = _write_coco(tmp, [("PolyS/PS150_1wt/a.png", img, mask)])
        got = load_coco(tmp, j)
        assert len(got) == 1 and got[0]["mask"].dtype == np.uint16
        res = evaluate(got[0]["mask"], mask, iou_thresh=0.5)
        assert res["tp"] == 2 and np.mean(res["iou"]) > 0.9


def test_coco_real_format_quirks():
    """PolyS.json quirks: repeated base names across folders, unannotated images, polygon list per particle."""
    img, mask = _beads([(80, 90)])
    with tempfile.TemporaryDirectory() as tmp:
        entries = []
        for i, folder in enumerate(["PolyS/PS150_0.01wt", "PolyS/PS300_0.01wt", "PolyS/PS300_0.02wt"]):
            im = np.full((256, 320), 40 * (i + 1), np.uint8)               # distinguishable by brightness
            entries.append((folder + "/same_name.png", im, mask if i != 1 else None))   # image 2 unannotated
        j = _write_coco(tmp, entries)
        got = load_coco(tmp, j)
        assert [g["name"] for g in got] == ["PolyS/PS150_0.01wt/same_name.png", "PolyS/PS300_0.02wt/same_name.png"]
        assert got[0]["raw"][0, 0] == 40 and got[1]["raw"][0, 0] == 120    # each got its own folder's image
        assert len(load_coco(tmp, j, only_annotated=False)) == 3
        a = [g["name"] for g in load_coco(tmp, j, only_annotated=False, max_images=2, sample_seed=1)]
        b = [g["name"] for g in load_coco(tmp, j, only_annotated=False, max_images=2, sample_seed=1)]
        assert a == b and len(a) == 2                                       # seeded sampling is reproducible


def test_coco_never_pairs_with_other_folder():
    """If PS500/x.png is absent but PS150/x.png exists, the PS500 entry must be skipped, not mis-paired."""
    img, mask = _beads([(80, 90)])
    with tempfile.TemporaryDirectory() as tmp:
        j = _write_coco(tmp, [("PolyS/PS150_1wt/x.png", img, None), ("PolyS/PS500_1wt/x.png", img, mask)])
        os.remove(os.path.join(tmp, "PolyS", "PS500_1wt", "x.png"))
        try:
            load_coco(tmp, j)                     # only the PS500 entry is annotated and its file is gone
            raise AssertionError("should have refused to pair with the PS150 image")
        except SystemExit:
            pass


def test_dark_ring_segmenter_finds_beads():
    img, mask = _beads([(80, 90), (170, 230)])
    for seg in (segment_dark_ring, segment_dark_ring_watershed):
        r = evaluate(seg(img, min_area=300), mask, iou_thresh=0.5)
        assert r["tp"] == 2 and r["fp"] == 0 and np.mean(r["iou"]) > 0.6, seg.__name__


def test_watershed_splits_touching_beads():
    img, mask = _beads([(120, 100), (120, 152)], radius=30)       # 52 px apart: rings touch
    r = evaluate(segment_dark_ring_watershed(img, min_area=300, min_distance=15), mask, iou_thresh=0.5)
    assert r["tp"] == 2


def test_evaluate_perfect_and_empty():
    _, m = _beads([(80, 90), (170, 230)])
    perfect = evaluate(m, m)
    assert perfect["fp"] == 0 and perfect["fn"] == 0
    assert np.allclose(perfect["iou"], 1.0) and np.allclose(perfect["size_err"], 0.0)
    empty = evaluate(np.zeros_like(m), m)
    assert empty["tp"] == 0 and empty["fn"] == 2


def test_evaluate_counts_false_positive_and_shift():
    gt = np.zeros((60, 60), dtype=np.int32)
    gt[10:30, 10:30] = 1
    pred = np.zeros_like(gt)
    pred[10:30, 12:32] = 1          # same particle, shifted 2 px -> IoU = 18*20 / (20*20+20*20-18*20) = 360/440
    pred[45:55, 45:55] = 2          # extra particle with no ground truth
    r = evaluate(pred, gt)
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 0
    assert abs(r["iou"][0] - 360 / 440) < 1e-9 and abs(r["size_err"][0]) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
