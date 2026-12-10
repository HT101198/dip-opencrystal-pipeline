"""
Run the project pipeline (Aims 1-3) on OpenCrystalData Dataset-3 (polystyrene microspheres, PolyS).

  python run_pipeline.py                      # uses data/raw/polystyrene and data/raw/polystyrene/PolyS.json
  python run_pipeline.py --data D --coco-json D/PolyS.json --max-images 60 --out outputs/run1

Outputs go to --out (default outputs/): aim1_ranking.csv, aim2_per_pipeline.csv,
figure_pipeline_comparison.png, and (if torch is installed) aim3_data_efficiency.csv/.png
"""
import argparse, csv, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from aim1_preprocessing import evaluate_pipelines, apply_best, candidate_pipelines, diagnose
from aim2_segmentation import segment_otsu, segment_dark_ring, segment_dark_ring_watershed, evaluate, summarize
from data_io import load_coco


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.join(here, "data", "raw", "polystyrene")
    ap.add_argument("--data", default=default_dir,
                    help="folder holding the PolyS image folders (searched recursively)")
    ap.add_argument("--coco-json", default=os.path.join(default_dir, "PolyS.json"),
                    help="COCO polygon annotation file (PolyS.json)")
    ap.add_argument("--max-images", type=int, default=30, help="number of annotated images to use (runtime control)")
    ap.add_argument("--sample-seed", type=int, default=1,
                    help="seed for choosing the --max-images subset at random; use -1 to take the first N instead")
    ap.add_argument("--include-unannotated", action="store_true",
                    help="keep images with no annotations (default skips them; they count every detected bead "
                         "as a false positive)")
    ap.add_argument("--max-side", type=int, default=512,
                    help="downscale so the longer image side is at most this many pixels (0 = full size)")
    ap.add_argument("--min-area", type=int, default=300,
                    help="smallest bead area (px) kept; the default suits 150 um beads at --max-side 512")
    ap.add_argument("--min-distance", type=int, default=20,
                    help="watershed: minimum spacing (px) between bead centres; rescale with bead size")
    ap.add_argument("--out", default="outputs", help="folder for results (created if missing)")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)

    if not os.path.exists(args.coco_json):
        raise SystemExit(f"Annotation file not found: {args.coco_json}\nSee the README, section 'Data', for where to put PolyS.json.")
    data = load_coco(args.data, args.coco_json, max_images=args.max_images, max_side=args.max_side or None,
                     only_annotated=not args.include_unannotated,
                     sample_seed=None if args.sample_seed < 0 else args.sample_seed)
    print("[note] Only some in-focus beads are annotated in this dataset, so correct but unannotated detections count as "
          "false positives: precision and F1 are pessimistic; recall, size error and IoU are more reliable.")
    raw = [d["raw"] for d in data]
    gts = [d["mask"] for d in data]
    n_part = [len(np.unique(g)) - 1 for g in gts]
    print(f"[data] {len(raw)} images, image size {raw[0].shape[1]}x{raw[0].shape[0]}, "
          f"{int(np.sum(n_part))} annotated particles (median {int(np.median(n_part))}/image) from {args.data}")

    segmenters = [
        ("otsu (naive baseline)", lambda im: segment_otsu(im, min_area=args.min_area)),
        ("dark ring", lambda im: segment_dark_ring(im, min_area=args.min_area)),
        ("dark ring + watershed", lambda im: segment_dark_ring_watershed(
            im, min_area=args.min_area, min_distance=args.min_distance)),
    ]
    primary = "dark ring + watershed"

    # ---------------- Aim 1
    d = diagnose(raw[0])
    print(f"[aim1] illumination unevenness (first image): {d['unevenness']:.3f}")
    ranked = evaluate_pipelines(raw)
    write_csv(os.path.join(out, "aim1_ranking.csv"), ranked)
    best_name, processed = apply_best(raw, ranked)
    print(f"[aim1] best by contrast/sharpness/noise score: {best_name}")

    # ---------------- Aim 2: every candidate evaluated on the downstream task
    names = list(candidate_pipelines(raw[0]).keys())
    rows = []
    for n in names:
        outs = [candidate_pipelines(im)[n](im) for im in raw]
        for seg_name, seg in segmenters:
            s = summarize([evaluate(seg(o), g) for o, g in zip(outs, gts)])
            rows.append({"pipeline": n, "segmentation": seg_name, **{k: round(v, 4) for k, v in s.items()}})
    write_csv(os.path.join(out, "aim2_per_pipeline.csv"), rows)

    print(f"[aim2] {primary} results per pipeline (recall | size MAE px | IoU | F1):")
    for r in rows:
        if r["segmentation"] == primary:
            print(f"   {r['pipeline']:<38} recall={r['recall']:.2f}  MAE={r['size_MAE_px']:.2f}  "
                  f"IoU={r['mean_IoU']:.3f}  F1={r['F1']:.2f}")

    # ---------------- figure
    ws = {r["pipeline"]: r for r in rows if r["segmentation"] == primary}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    k = 0
    ax[0].imshow(raw[k], cmap="gray"); ax[0].set_title("Raw"); ax[0].axis("off")
    ax[1].imshow(processed[k], cmap="gray"); ax[1].set_title(f"Aim 1 best\n({best_name})", fontsize=9); ax[1].axis("off")
    labels = list(ws.keys())
    iou = [ws[l]["mean_IoU"] for l in labels]
    ax[2].barh(range(len(labels)), iou, color=["#8FB7C9" if "raw" in l else "#1C7293" for l in labels])
    ax[2].set_yticks(range(len(labels))); ax[2].set_yticklabels(labels, fontsize=8)
    ax[2].set_xlim(0, 1); ax[2].set_xlabel("Mean IoU of matched beads"); ax[2].invert_yaxis()
    ax[2].set_title("Does each pipeline help segmentation?\n(dark ring + watershed)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "figure_pipeline_comparison.png"), dpi=140)
    print(f"[fig] saved {out}/figure_pipeline_comparison.png")

    # ---------------- Aim 3 (needs torch)
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[aim3] torch not installed -> skipped. Run `pip install torch` and re-run on your machine.")
        return
    from aim3_cnn_compare import data_efficiency
    res = data_efficiency(raw, processed, gts)
    rows3, fr = [], sorted(res["raw"].keys())
    fig, a = plt.subplots(figsize=(6, 4))
    for name, c in [("raw", "#8FB7C9"), ("processed", "#21295C")]:
        mu = [np.mean(res[name][f]) for f in fr]; sd = [np.std(res[name][f]) for f in fr]
        a.errorbar(fr, mu, yerr=sd, label=name, color=c, marker="o", capsize=3)
        rows3 += [{"input": name, "train_fraction": f, "acc_mean": round(m, 4), "acc_sd": round(s, 4)}
                  for f, m, s in zip(fr, mu, sd)]
    a.set_xlabel("fraction of training patches"); a.set_ylabel("test accuracy"); a.legend(); a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, "aim3_data_efficiency.png"), dpi=140)
    write_csv(os.path.join(out, "aim3_data_efficiency.csv"), rows3)
    print(f"[aim3] saved {out}/aim3_data_efficiency.csv/.png")


if __name__ == "__main__":
    main()
