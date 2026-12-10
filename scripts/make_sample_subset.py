"""
Copy a few annotated PolyS images and a matching small annotation file into a folder, so the repository can
carry a tiny runnable sample next to the instructions for the full download.

    python scripts/make_sample_subset.py --data data/raw/polystyrene --coco-json data/raw/polystyrene/PolyS.json \
        --out data/sample --n 3

Only commit the result if the dataset's license (shown on its Kaggle page) allows redistribution; this script
does not check that. The images keep their folder layout (PolyS/PS150_.../<id>.png) and full resolution.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from data_io import _build_path_index, _resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--coco-json", required=True)
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    coco = json.load(open(args.coco_json))
    index = _build_path_index(args.data)
    annotated = {a["image_id"] for a in coco["annotations"]}
    cands = [i for i in coco["images"] if i["id"] in annotated and _resolve(index, i["file_name"])]
    cands.sort(key=lambda i: i["file_name"])
    step = max(1, len(cands) // args.n)          # evenly spaced, deterministic choice
    picked = cands[::step][:args.n]
    if not picked:
        raise SystemExit("No annotated images found on disk under --data")

    ids = {i["id"] for i in picked}
    for i in picked:
        dst = os.path.join(args.out, i["file_name"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(_resolve(index, i["file_name"]), dst)
    sub = {"images": picked,
           "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
           "categories": coco.get("categories", [])}
    with open(os.path.join(args.out, "PolyS_sample.json"), "w") as f:
        json.dump(sub, f)
    print(f"wrote {len(picked)} images and {len(sub['annotations'])} annotations to {args.out}")


if __name__ == "__main__":
    main()
