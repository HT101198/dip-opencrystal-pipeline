# Classical and Deep Learning Pipelines for Particle Characterization in Crystallization Imaging

Course project for Digital Image Processing (MSc, University of Winnipeg), by Hardik Tanti.

## Research objective

Microscope images of growing crystals are degraded by uneven lighting, blur, noise and overlapping
particles, which makes particle size and shape hard to measure. This project asks whether a classical
preprocessing pipeline (histogram/FFT diagnosis, illumination correction, CLAHE, filtering, restoration)
improves (a) particle segmentation accuracy and (b) a small CNN's accuracy and data efficiency, compared
with using raw images. The target dataset is OpenCrystalData (Barhate et al., 2024).

Three aims, one module each:

| Aim | What it does                                                                                  | Code                        |
| --- | --------------------------------------------------------------------------------------------- | --------------------------- |
| 1   | Diagnose degradation and score candidate preprocessing pipelines                              | `src/aim1_preprocessing.py` |
| 2   | Segment beads (Otsu baseline, dark ring, dark ring + watershed) and compare with ground truth | `src/aim2_segmentation.py`  |
| 3   | Train a small CNN on raw vs processed patches; accuracy vs training-set size                  | `src/aim3_cnn_compare.py`   |

## Important status note

- The pipeline **has been run on real PolyS photographs**: 359 annotated images (all 150 um bead folders that were
  available in the download used for development) with 1219 annotated beads. Results are in `docs/results/`.
- **Aim 3 (CNN training) has not been run end to end.** PyTorch could not be installed in the environment where the
  code was written. The patch-building and train/test-split code is tested; the CNN training code is syntax-checked only.
  `run_pipeline.py` skips Aim 3 automatically if PyTorch is missing. Install `torch` and re-run to produce it.
- No synthetic data is used anywhere in this repository. No real images are committed either (see "Data").

## Repository structure

    .
    ├── README.md
    ├── requirements.txt
    ├── .gitignore                 also ignores local folders such as .venv, .venv-1 and .vs
    ├── run_pipeline.py            main entry point (Aims 1-3)
    ├── src/
    │   ├── data_io.py             PolyS.json (COCO polygons) loader
    │   ├── aim1_preprocessing.py
    │   ├── aim2_segmentation.py
    │   └── aim3_cnn_compare.py
    ├── tests/
    │   └── test_data_and_eval.py  loader, segmenter and metric tests (build tiny images on the fly, no download needed)
    ├── scripts/
    │   └── make_sample_subset.py  optional: copy 3 annotated images + a small JSON into data/sample/
    ├── data/
    │   ├── README.md              where the data goes and what it looks like
    │   └── raw/polystyrene/       real data goes here (not tracked)
    │       ├── PolyS.json             annotation file
    │       └── PolyS/PS150_1wt/...    image folders
    └── docs/results/              results of the run reported below (CSVs, figure, log)

## Requirements

- Python 3.10+ (tested with 3.12)
- numpy, scipy, opencv-python, scikit-image, matplotlib (see `requirements.txt`)
- Optional, Aim 3 only: PyTorch (`torch`). Install the build for your system from https://pytorch.org/get-started/locally/

## Installation

    git clone <this-repository-url>
    cd <repository-folder>           # the folder that contains requirements.txt
    python -m venv .venv
    source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\activate
    pip install -r requirements.txt

Local folders such as `.venv`, `.venv-1` (extra virtual environments) and `.vs` (Visual Studio) are listed in
`.gitignore` and are never committed. Run all commands from the folder that contains `requirements.txt`. # optional, for Aim 3:
pip install torch

## Data

**OpenCrystalData (real data, not included in this repository).** Barhate et al. (2024), _Digital Chemical Engineering_, 11, 100150,
https://doi.org/10.1016/j.dche.2024.100150; hosted on Kaggle: https://www.kaggle.com/opencrystaldata/datasets.
The paper describes four datasets (Table 1 of the paper):

| Dataset                                    | Images                 | Ground truth                                                                            | Usable here?                  |
| ------------------------------------------ | ---------------------- | --------------------------------------------------------------------------------------- | ----------------------------- |
| 1. Impurity in cephalexin crystallization  | 400 raw + 6000 cropped | class folders (cephalexin / phenylglycine), boxes around impurities                     | No (classification, no masks) |
| 2. AgCrystal (needle-like crystals)        | 3888                   | offline particle size distributions (spreadsheet)                                       | No (no per-particle masks)    |
| **3. Standard polystyrene microspheres**   | **2300**               | **polygon outlines per particle in a COCO-format JSON; manufacturer size distribution** | **Yes, used for Aims 2-3**    |
| 4. VANSIL wollastonite and L-glutamic acid | 120                    | particle size and chord-length distributions                                            | No (no per-particle masks)    |

Dataset-3 is the only one with per-particle annotations, so it is the one this project uses; this matches the proposal's
rule of including only data with complete size/shape ground truth. From the paper: beads of 150, 300, 400 and 500 um at several solids
concentrations were imaged with a Mettler-Toledo PVM v819 probe; particles were annotated as polygons (machine-assisted, then
human-checked); out-of-focus particles were **not** annotated; particles cut by the image edge **were** annotated.
Kaggle DOIs listed in the paper: Dataset-1 10.34740/kaggle/dsv/6581298, Dataset-2 10.34740/kaggle/dsv/6743111,
Dataset-3 10.34740/kaggle/dsv/6376944, Dataset-4 10.34740/kaggle/dsv/7414048 (resolve at https://doi.org/).

How to get Dataset-3:

1.  Sign in to Kaggle (free account) and open the dataset page (search "OpenCrystalData" or follow its DOI).
2.  Check the dataset's license on its Kaggle page. This repository does not redistribute any real data (the license was not verified when it was written).
3.  Download (website button, or the Kaggle CLI using your own token in `~/.kaggle/kaggle.json`, never inside this repo) and unzip into
    `data/raw/polystyrene/` (this folder is git-ignored).
4.  Put `PolyS.json` (the annotation file) and the `PolyS` image folder side by side inside `data/raw/polystyrene/`,
    so you end up with exactly these two paths:

        data/raw/polystyrene/PolyS.json
        data/raw/polystyrene/PolyS/PS150_1wt/<id>.png      (and the other PS... folders)

    Do not nest a second `PolyS` folder (for example `PolyS/PolyS/PS150_1wt`) unless you pass `--data` accordingly;
    the loader searches below `--data` recursively, so extra nesting still works, but the JSON must be found at `--coco-json`. The JSON's `file_name` values are relative paths such as
    `PolyS/PS500_3.3wt/1586.png`, and the loader matches on that folder path. If your download is laid out
    differently, the first run prints how many images were not found.

What `PolyS.json` contains (checked directly in the file):

| Item             | Value                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------- |
| Images           | 2300, all 1360 x 1024 px, in 23 folders `PolyS/PS<size>_<conc>wt`, 100 images each    |
| Annotated images | 1087 (the other 1213 have no polygons and are skipped by default)                     |
| Polygons         | 2152 (median 1, maximum 10 per annotated image); `segmentation` is a list of polygons |
| Classes used     | Spherical 2140, Regular 4, Elongated 4, Impurity 4 (all treated as "particle")        |
| File names       | only 698 distinct base names for 2300 images, so the loader matches by folder path    |
| `area` field     | equals the bounding-box area, so it is never used; masks come from the polygons       |

Bead size in pixels (equivalent diameter from the polygons; median, with 10th to 90th percentile). Use it to set
`--min-area` and `--min-distance`; the pixel size in micrometres is not in the JSON:

| Nominal bead | Polygons | Median px | 10th-90th percentile px |
| ------------ | -------- | --------- | ----------------------- |
| 150 um       | 1219     | 179       | 87-189                  |
| 300 um       | 270      | 332       | 125-384                 |
| 400 um       | 496      | 382       | 162-514                 |
| 500 um       | 167      | 420       | 155-621                 |

The development download contained only the five 150 um folders (`PS150_1wt`, `PS150_2wt`, `PS150_2.5wt`,
`PS150_3.3wt`, `PS150_5wt`; 500 images, 359 of them annotated, 1219 beads). The loader ignores JSON entries whose
image is not on disk and prints how many, so a partial download works. The full dataset has not been run.

Optional tiny sample: `python scripts/make_sample_subset.py --data data/raw/polystyrene --coco-json data/raw/polystyrene/PolyS.json --out data/sample`
copies 3 annotated images (about 2 MB) and a small JSON to `data/sample/`, which `run_pipeline.py` can read via
`--data data/sample --coco-json data/sample/PolyS_sample.json`. Commit it only if the dataset license allows redistribution.

## Running

1. Check the tests (no data needed): `python tests/test_data_and_eval.py` (prints seven "passed" lines)
2. Run on the data, with the defaults (30 random annotated images, downscaled to 512 px wide):
   `python run_pipeline.py`
   This expects `data/raw/polystyrene/PolyS.json` and the image folders below it. For other locations:
   `python run_pipeline.py --data <image folder> --coco-json <PolyS.json>`
   Reproduce the reported results with `python run_pipeline.py --max-images 359 --out outputs/all` (roughly 10 to 15 minutes on one CPU core).
3. Look in the output folder (default `outputs/`, git-ignored) for the files listed below.

Arguments:

| Argument                | Default                           | Meaning                                                                                           |
| ----------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------- |
| `--data`                | `data/raw/polystyrene`            | Folder holding the PolyS image folders (searched recursively)                                     |
| `--coco-json`           | `data/raw/polystyrene/PolyS.json` | Annotation file                                                                                   |
| `--max-images`          | 30                                | Number of annotated images to use                                                                 |
| `--sample-seed`         | 1                                 | Pick those images at random with this seed (so they span several folders); `-1` takes the first N |
| `--include-unannotated` | off                               | Keep images without annotations (they inflate false positives)                                    |
| `--max-side`            | 512                               | Downscale so the longer side is at most this many pixels (`0` = full size, about 20 s per image)  |
| `--min-area`            | 300                               | Smallest kept bead area in px; **rescale with image size and bead size**                          |
| `--min-distance`        | 20                                | Watershed: minimum spacing between bead centres in px; **rescale with bead size**                 |
| `--out`                 | `outputs`                         | Output folder (created if missing)                                                                |

Other parameters live in the source: dark-ring threshold `k=6` and closing size 9 (`aim2_segmentation.dark_ring_mask`),
FFT spike threshold `z_thresh=3.0` (`aim1_preprocessing.find_periodic_peaks`), CLAHE `clip=2.0, tile=8`, Wiener assumed PSF
sigma 1.5 px, IoU match threshold 0.3 (`aim2_segmentation.evaluate`), CNN patch 32 px, 25 epochs, seeds 0-4 (`aim3_cnn_compare`).
The segmentation defaults were chosen by trying a small grid on 30 randomly drawn annotated 150 um images (sampling seed 5)
before the final run; the final run uses all 359 available images, so about 8% of them were also seen during that choice.
The settings have not been checked on the 300, 400 and 500 um beads, which are larger in pixels (see the size table above).

Outputs:

| File                             | Content                                                                                          |
| -------------------------------- | ------------------------------------------------------------------------------------------------ |
| `aim1_ranking.csv`               | Each candidate pipeline's mean local contrast, edge sharpness, noise estimate and combined score |
| `aim2_per_pipeline.csv`          | Size MAE (px), mean IoU, precision, recall, F1 for every pipeline and each of three segmenters   |
| `figure_pipeline_comparison.png` | Raw vs. top-scored image, and mean IoU per pipeline                                              |
| `aim3_data_efficiency.csv/.png`  | Test accuracy vs. training fraction, raw vs processed (only if PyTorch is installed)             |

## Results (359 annotated PolyS images, 150 um beads, 1219 annotated beads, 512 px wide)

From `docs/results/`. Metrics are computed per bead after one-to-one matching with the annotation (IoU of at least 0.3).
Size error is the mean absolute difference of equivalent diameter in pixels (beads are about 60 px wide at this scale).

| Segmenter             | Preprocessing                      | Size MAE (px) | Mean IoU | Recall | F1   |
| --------------------- | ---------------------------------- | ------------- | -------- | ------ | ---- |
| Otsu (naive baseline) | raw                                | 23.2          | 0.419    | 0.62   | 0.46 |
| Dark ring             | raw                                | 8.9           | 0.756    | 0.56   | 0.51 |
| Dark ring + watershed | raw                                | 7.1           | 0.724    | 0.74   | 0.49 |
| Dark ring + watershed | illum. correct + CLAHE             | 6.3           | 0.765    | 0.63   | 0.44 |
| Dark ring + watershed | notch + illum. + Gaussian + Wiener | 6.8           | 0.736    | 0.74   | 0.49 |

What this shows, with its limits:

- Otsu assumes bright particles on a dark background; PolyS beads are dark rings on a light background, so it is a poor
  baseline (size error about 23 px). The dark-ring segmenter cuts size error by about two thirds.
- Preprocessing gives a **mixed** result for the dark-ring + watershed segmenter. CLAHE-based pipelines lower size error
  (7.1 to about 6.2 px) and raise IoU, but also lower recall (0.74 to about 0.63). The Wiener pipeline keeps recall and lowers size error slightly (6.8 px).
  The full table, including the other pipelines and segmenters, is `docs/results/aim2_per_pipeline.csv`.
- The segmentation parameters were set on raw images, which may favour the raw input. No confidence intervals or significance tests
  were computed, and a single parameter setting was used, so differences of a few hundredths in IoU should not be over-read.
- Precision and F1 are pessimistic because only some in-focus beads are annotated; recall, size error and IoU are more reliable.
- The Aim 1 combined score ranks "notch + illum. + median + CLAHE" first. That pipeline's segmentation is not the best on every metric, so the score is only a rough guide.

![Pipeline comparison](docs/results/figure_pipeline_comparison.png)

## Known limitations

1. Only the 150 um bead folders were available for testing. The 300-500 um beads (and the other 1800 images) are untested, and the pixel thresholds will need rescaling.
2. The dark-ring segmenter is a hand-built classical method with fixed parameters; it is tuned to this bead appearance (dark outline, light background) and would not transfer to other crystal images without changes.
3. Dataset-3 leaves out-of-focus and many in-focus beads unannotated, so precision/F1 are too pessimistic; Aim 3 negative patches may also contain such beads.
4. Size is measured in pixels. Comparing with the manufacturer's size distribution needs a micrometre-per-pixel scale, which is not in the dataset files.
5. Overlapping annotated polygons overwrite each other in the rebuilt masks; RLE-encoded annotations are skipped (a count is printed).
6. Wiener restoration assumes a Gaussian blur; the real blur is unknown.
7. One parameter setting and one pass over the data; no confidence intervals.
8. The Aim 1 score does not reliably predict segmentation quality; selecting pipelines by downstream error on a validation split is not implemented.
9. No license has been chosen; add one before making the repository public if you want others to reuse the code.

## Author and acknowledgments

Hardik Tanti. Thanks to the OpenCrystalData authors (Barhate, Boyle, Salami, Wu, Taherimakhsousi, Rabinowitz, Bommarius,
Cardona, Nagy, Rousseau, Grover) for releasing the dataset. Related work informing the design: Cardona et al. (2018),
Lins et al. (2022), Wu et al. (2023), Daus et al. (2024); full references are in the project proposal.
