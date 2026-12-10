"""
Run with:  python -m pytest tests/    (or simply:  python tests/test_data_and_eval.py)

These tests do not need the real dataset. The COCO test writes a COCO-style JSON from synthetic
ground-truth masks and checks that load_coco() rebuilds equivalent masks, which verifies the polygon
parsing against the COCO structure described in the OpenCrystalData paper.
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from synthetic_data import make_dataset          # noqa: E402
from data_io import load_coco, load_folders      # noqa: E402
from aim2_segmentation import evaluate           # noqa: E402


def _iou(a, b):
    return np.logical_and(a, b).sum() / np.logical_or(a, b).sum()


def test_coco_roundtrip():
    data = make_dataset(3, seed=11)
    with tempfile.TemporaryDirectory() as tmp:
        images, annotations, ann_id = [], [], 1
        for i, d in enumerate(data):
            name = f"sub/img_{i}.png"
            os.makedirs(os.path.join(tmp, "sub"), exist_ok=True)   # JSON file_name carries a folder prefix
            cv2.imwrite(os.path.join(tmp, name), d["raw"])
            images.append({"id": i + 1, "file_name": name, "width": 256, "height": 256})
            for pid in [k for k in np.unique(d["mask"]) if k != 0]:
                cnts, _ = cv2.findContours((d["mask"] == pid).astype(np.uint8),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                poly = max(cnts, key=cv2.contourArea).reshape(-1).tolist()
                annotations.append({"id": ann_id, "image_id": i + 1, "category_id": 1,
                                    "segmentation": [poly], "iscrowd": 0})
                ann_id += 1
        jpath = os.path.join(tmp, "annotations.json")
        json.dump({"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "particle"}]},
                  open(jpath, "w"))

        loaded = load_coco(tmp, jpath)
        assert len(loaded) == 3
        for d, l in zip(data, loaded):
            gt_ids = [k for k in np.unique(d["mask"]) if k != 0]
            new_ids = [k for k in np.unique(l["mask"]) if k != 0]
            assert len(gt_ids) == len(new_ids)
            # rebuilt particles overlap the originals almost perfectly
            res = evaluate(l["mask"], d["mask"], iou_thresh=0.5)
            assert res["tp"] == len(gt_ids) and np.mean(res["iou"]) > 0.9


def test_coco_real_format_quirks():
    """PolyS.json quirks: repeated base names across folders, unannotated images, polygon list per particle."""
    with tempfile.TemporaryDirectory() as tmp:
        images, annotations = [], []
        for i, folder in enumerate(["PolyS/PS150_0.01wt", "PolyS/PS300_0.01wt", "PolyS/PS300_0.02wt"]):
            os.makedirs(os.path.join(tmp, folder))
            im = np.full((100, 120), 40 * (i + 1), np.uint8)
            cv2.imwrite(os.path.join(tmp, folder, "same_name.png"), im)       # identical base name
            images.append({"id": i + 1, "file_name": folder + "/same_name.png", "width": 120, "height": 100})
        # annotate images 1 and 3 only; image 2 stays unannotated
        for img_id, x0 in [(1, 10), (3, 50)]:
            poly = [x0, 10, x0 + 30, 10, x0 + 30, 40, x0, 40]
            annotations.append({"id": img_id, "image_id": img_id, "category_id": 1,
                                "segmentation": [poly], "iscrowd": 0})
        jpath = os.path.join(tmp, "PolyS.json")
        json.dump({"images": images, "annotations": annotations}, open(jpath, "w"))

        got = load_coco(tmp, jpath)
        assert [g["name"] for g in got] == ["PolyS/PS150_0.01wt/same_name.png", "PolyS/PS300_0.02wt/same_name.png"]
        assert got[0]["raw"][0, 0] == 40 and got[1]["raw"][0, 0] == 120       # each got its own folder's image
        assert got[0]["mask"].dtype == np.uint16 and len(np.unique(got[0]["mask"])) == 2
        assert len(load_coco(tmp, jpath, only_annotated=False)) == 3
        a = [g["name"] for g in load_coco(tmp, jpath, only_annotated=False, max_images=2, sample_seed=1)]
        b = [g["name"] for g in load_coco(tmp, jpath, only_annotated=False, max_images=2, sample_seed=1)]
        assert a == b and len(a) == 2                                           # seeded sampling is reproducible


def test_coco_never_pairs_with_other_folder():
    """If PS500/x.png is absent but PS150/x.png exists, the PS500 entry must be skipped, not mis-paired."""
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "PolyS", "PS150_1wt"))
        cv2.imwrite(os.path.join(tmp, "PolyS", "PS150_1wt", "x.png"), np.zeros((50, 50), np.uint8))
        poly = [5, 5, 30, 5, 30, 30, 5, 30]
        images = [{"id": 1, "file_name": "PolyS/PS500_1wt/x.png"}]
        anns = [{"id": 1, "image_id": 1, "category_id": 1, "segmentation": [poly], "iscrowd": 0}]
        jpath = os.path.join(tmp, "a.json")
        json.dump({"images": images, "annotations": anns}, open(jpath, "w"))
        try:
            load_coco(tmp, jpath)
            raise AssertionError("should have refused to pair with the PS150 image")
        except SystemExit:
            pass


def test_folder_loader_on_sample():
    items = load_folders(os.path.join(ROOT, "data", "sample"), max_images=2)
    assert len(items) == 2 and items[0]["raw"].shape == items[0]["mask"].shape


def test_evaluate_perfect_and_empty():
    m = make_dataset(1, seed=3)[0]["mask"]
    perfect = evaluate(m, m)
    assert perfect["fp"] == 0 and perfect["fn"] == 0
    assert np.allclose(perfect["iou"], 1.0) and np.allclose(perfect["size_err"], 0.0)
    empty = evaluate(np.zeros_like(m), m)
    assert empty["tp"] == 0 and empty["fn"] == len([k for k in np.unique(m) if k != 0])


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
