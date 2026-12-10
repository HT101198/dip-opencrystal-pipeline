"""
Run the project pipeline.

  python run_pipeline.py                         # bundled sample data (data/sample)
  python run_pipeline.py --data data/raw/ocd     # your own data: images/ and masks/ folders
  python run_pipeline.py --data synthetic        # generate synthetic images in memory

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
from synthetic_data import make_dataset
from aim1_preprocessing import evaluate_pipelines, apply_best, candidate_pipelines, diagnose
from aim2_segmentation import segment_otsu, segment_watershed, evaluate, summarize


def load_real(folder, size=None):
    """
    Generic loader for real data. Expects:
        <folder>/images/<name>.png|jpg|tif   grayscale or colour microscope images
        <folder>/masks/<name>.png            integer instance mask, 0 = background, k = particle k
    ADAPT THIS to the actual OpenCrystalData layout you download from Kaggle.
    """
    img_dir, mask_dir = os.path.join(folder, "images"), os.path.join(folder, "masks")
    items = []
    for fn in sorted(os.listdir(img_dir)):
        stem = os.path.splitext(fn)[0]
        mpath = next((os.path.join(mask_dir, stem + e) for e in (".png", ".tif", ".tiff")
                      if os.path.exists(os.path.join(mask_dir, stem + e))), None)
        if mpath is None:
            continue
        img = cv2.imread(os.path.join(img_dir, fn), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(mpath, cv2.IMREAD_UNCHANGED).astype(np.int32)
        if size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
        items.append({"raw": img, "mask": m})
    if not items:
        raise SystemExit(f"No image/mask pairs found under {folder}")
    return items


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample"),
                    help="folder with images/ and masks/, or the word 'synthetic'")
    ap.add_argument("--n", type=int, default=40, help="synthetic images to generate")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="outputs", help="folder for results (created if missing)")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)

    data = make_dataset(args.n, seed=args.seed) if args.data == "synthetic" else load_real(args.data)
    raw = [d["raw"] for d in data]
    gts = [d["mask"] for d in data]
    print(f"[data] {len(raw)} images ({'synthetic stand-in' if args.data == 'synthetic' else args.data})")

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
        for seg_name, seg in [("otsu", segment_otsu), ("watershed", segment_watershed)]:
            s = summarize([evaluate(seg(o), g) for o, g in zip(outs, gts)])
            rows.append({"pipeline": n, "segmentation": seg_name, **{k: round(v, 4) for k, v in s.items()}})
    write_csv(os.path.join(out, "aim2_per_pipeline.csv"), rows)

    print("[aim2] watershed results per pipeline (F1 | size MAE px | IoU):")
    for r in rows:
        if r["segmentation"] == "watershed":
            print(f"   {r['pipeline']:<38} F1={r['F1']:.2f}  MAE={r['size_MAE_px']:.2f}  IoU={r['mean_IoU']:.3f}")

    # ---------------- figure
    ws = {r["pipeline"]: r for r in rows if r["segmentation"] == "watershed"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    k = 0
    ax[0].imshow(raw[k], cmap="gray"); ax[0].set_title("Raw"); ax[0].axis("off")
    ax[1].imshow(processed[k], cmap="gray"); ax[1].set_title(f"Aim 1 best\n({best_name})", fontsize=9); ax[1].axis("off")
    labels = list(ws.keys())
    f1 = [ws[l]["F1"] for l in labels]
    ax[2].barh(range(len(labels)), f1, color=["#8FB7C9" if "raw" in l else "#1C7293" for l in labels])
    ax[2].set_yticks(range(len(labels))); ax[2].set_yticklabels(labels, fontsize=8)
    ax[2].set_xlim(0, 1); ax[2].set_xlabel("Watershed segmentation F1"); ax[2].invert_yaxis()
    ax[2].set_title("Does each pipeline help segmentation?")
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
