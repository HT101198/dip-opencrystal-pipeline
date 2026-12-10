# Classical and Deep Learning Pipelines for Particle Characterization in Crystallization Imaging

Course project for Digital Image Processing (MSc, University of Winnipeg), by Hardik Tanti.

## Research objective
Microscope images of growing crystals are degraded by uneven lighting, blur, noise and overlapping
particles, which makes particle size and shape hard to measure. This project asks whether a classical
preprocessing pipeline (histogram/FFT diagnosis, illumination correction, CLAHE, filtering, restoration)
improves (a) particle segmentation accuracy and (b) a small CNN's accuracy and data efficiency, compared
with using raw images. The target dataset is OpenCrystalData (Barhate et al., 2024).

Three aims, one module each:

| Aim | What it does | Code |
|---|---|---|
| 1 | Diagnose degradation and score candidate preprocessing pipelines | `src/aim1_preprocessing.py` |
| 2 | Segment particles (Otsu, watershed) and compare with ground truth | `src/aim2_segmentation.py` |
| 3 | Train a small CNN on raw vs processed patches; accuracy vs training-set size | `src/aim3_cnn_compare.py` |

## Important status note
- The pipeline has been **run only on synthetic images**. The real photographs could not be downloaded in the
  environment where the code was written. The COCO loader **was** checked against the real `PolyS.json`
  (Dataset-3 annotations): all 1087 annotated entries load with the right number of particles when paired with
  blank placeholder images. Segmentation quality on the real photographs has **not** been measured.
  Numbers in this README come from the synthetic sample, **not** from real crystallization data, and are not
  evidence for or against the hypothesis.
- **Aim 3 (CNN training) has not been run end to end**: PyTorch could not be installed in the environment where the
  code was written. The patch-building and train/test-split code is tested; the CNN training code is syntax-checked only.
  `run_pipeline.py` skips Aim 3 automatically if PyTorch is missing.

## Repository structure
    .
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── run_pipeline.py            main entry point (Aims 1-3)
    ├── src/
    │   ├── data_io.py             loaders: images/masks folders and COCO-polygon annotations
    │   ├── synthetic_data.py      simulated degraded crystal images with exact ground-truth masks
    │   ├── aim1_preprocessing.py
    │   ├── aim2_segmentation.py
    │   └── aim3_cnn_compare.py
    ├── tests/
    │   └── test_data_and_eval.py  loader and metric tests (no real data needed)
    ├── scripts/
    │   └── make_sample_data.py    regenerates data/sample/ (fixed seed)
    ├── data/
    │   ├── README.md              expected data format
    │   ├── sample/                small synthetic images + masks (tracked)
    │   └── raw/                   real data goes here (not tracked)
    └── docs/example_output/       example results from the sample data

## Requirements
- Python 3.10+ (tested with 3.12)
- numpy, scipy, opencv-python, scikit-image, matplotlib (see `requirements.txt`)
- Optional, Aim 3 only: PyTorch (`torch`). Install the build for your system from https://pytorch.org/get-started/locally/

## Installation
    git clone <this-repository-url>
    cd <repository-folder>
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    # optional, for Aim 3:
    pip install torch

## Data
**Bundled sample (works out of the box):** `data/sample/`, 12 synthetic 256x256 image/mask pairs. Regenerate with
`python scripts/make_sample_data.py --n 12 --seed 2026`.

**OpenCrystalData (real data, not included).** Barhate et al. (2024), *Digital Chemical Engineering*, 11, 100150,
https://doi.org/10.1016/j.dche.2024.100150; hosted on Kaggle: https://www.kaggle.com/opencrystaldata/datasets.
The paper describes four datasets (Table 1 of the paper):

| Dataset | Images | Ground truth | Usable here? |
|---|---|---|---|
| 1. Impurity in cephalexin crystallization | 400 raw + 6000 cropped | class folders (cephalexin / phenylglycine), boxes around impurities | No (classification, no masks) |
| 2. AgCrystal (needle-like crystals) | 3888 | offline particle size distributions (spreadsheet) | No (no per-particle masks) |
| **3. Standard polystyrene microspheres** | **2300** | **polygon outlines per particle in a COCO-format JSON; manufacturer size distribution** | **Yes, used for Aims 2-3** |
| 4. VANSIL wollastonite and L-glutamic acid | 120 | particle size and chord-length distributions | No (no per-particle masks) |

Dataset-3 is the only one with per-particle annotations, so it is the one this project uses; this matches the proposal's
rule of including only data with complete size/shape ground truth. From the paper: beads of 150, 300, 400 and 500 um at several solids
concentrations were imaged with a Mettler-Toledo PVM v819 probe; particles were annotated as polygons (machine-assisted, then
human-checked); out-of-focus particles were **not** annotated; particles cut by the image edge **were** annotated.
Kaggle DOIs listed in the paper: Dataset-1 10.34740/kaggle/dsv/6581298, Dataset-2 10.34740/kaggle/dsv/6743111,
Dataset-3 10.34740/kaggle/dsv/6376944, Dataset-4 10.34740/kaggle/dsv/7414048 (resolve at https://doi.org/).

How to get Dataset-3:
1. Sign in to Kaggle (free account) and open the dataset page (search "OpenCrystalData" or follow its DOI).
2. Check the dataset's license on its Kaggle page. This repository does not redistribute any real data.
3. Download (website button, or the Kaggle CLI using your own token in `~/.kaggle/kaggle.json`, never inside this repo) and unzip into
   `data/raw/polystyrene/` (this folder is git-ignored).
4. Put `PolyS.json` (the annotation file) next to the image folder, e.g. `data/raw/polystyrene/PolyS.json` and
   `data/raw/polystyrene/PolyS/PS150_0.01wt/...`. The JSON's `file_name` values are relative paths such as
   `PolyS/PS500_3.3wt/1586.png`, and the loader matches on that folder path. If your download is laid out
   differently, the first run prints how many images were not found.

What `PolyS.json` contains (checked directly in the file):

| Item | Value |
|---|---|
| Images | 2300, all 1360 x 1024 px, in 23 folders `PolyS/PS<size>_<conc>wt`, 100 images each |
| Annotated images | 1087 (the other 1213 have no polygons and are skipped by default) |
| Polygons | 2152 (median 1, maximum 10 per annotated image); `segmentation` is a list of polygons |
| Classes used | Spherical 2140, Regular 4, Elongated 4, Impurity 4 (all treated as "particle") |
| File names | only 698 distinct base names for 2300 images, so the loader matches by folder path |
| `area` field | equals the bounding-box area, so it is never used; masks come from the polygons |

Bead size in pixels (equivalent diameter from the polygons; median, with 10th to 90th percentile). Use it to set
`--min-area` and `--min-distance`; the pixel size in micrometres is not in the JSON:

| Nominal bead | Polygons | Median px | 10th-90th percentile px |
|---|---|---|---|
| 150 um | 1219 | 179 | 87-189 |
| 300 um | 270 | 332 | 125-384 |
| 400 um | 496 | 382 | 162-514 |
| 500 um | 167 | 420 | 155-621 |

Expected input formats (see also `data/README.md`):
- Folder format: `<folder>/images/<name>.png` + `<folder>/masks/<name>.png` (integer instance mask, 0 = background).
- COCO format: image files under `--data`, plus `--coco-json <file>`; only polygon `segmentation` entries are read.

## Running
1. (Optional) regenerate the sample data: `python scripts/make_sample_data.py`
2. Check the tests: `python tests/test_data_and_eval.py` (should print five "passed" lines)
3. Run the workflow on the bundled sample: `python run_pipeline.py`
4. Run on Dataset-3. Suggested starting command (random 20 annotated images across bead sizes, downscaled to 512 px,
   thresholds scaled to bead size):
   `python run_pipeline.py --data data/raw/polystyrene --coco-json data/raw/polystyrene/PolyS.json --sample-seed 1 --max-images 20 --max-side 512 --min-area 300 --min-distance 20 --out outputs/polystyrene`
   Runtime measured on stand-in images drawn from the real polygons: about 1.4 s per image at `--max-side 512` and about
   21 s per image at full 1360 x 1024, so all 1087 annotated images take roughly 25 min at 512 px. These values were
   not tuned on real photographs, so inspect the output figure and adjust.
5. Look in the output folder (default `outputs/`, git-ignored) for the files listed below.

Arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--data` | `data/sample` | Folder with `images/` + `masks/`, or (with `--coco-json`) the folder holding the images, or the word `synthetic` |
| `--coco-json` | none | COCO polygon annotation file |
| `--max-images` | all | Use only N images |
| `--sample-seed` | none | COCO only: choose the N images at random (reproducible) instead of the first N, which would all come from one folder |
| `--include-unannotated` | off | COCO only: keep images without annotations (they inflate false positives) |
| `--max-side` | none | Downscale so the longer side is at most this many pixels (speed) |
| `--min-area` | 40 | Smallest kept particle area in px; **rescale for your image resolution** |
| `--min-distance` | 7 | Watershed: minimum spacing between particle centres in px; **rescale with particle size** |
| `--out` | `outputs` | Output folder (created if missing) |
| `--n`, `--seed` | 40, 7 | Only for `--data synthetic`: number of images and random seed |

Other parameters live in the source: FFT spike threshold `z_thresh=3.0` (`aim1_preprocessing.find_periodic_peaks`; tuned on synthetic data), CLAHE `clip=2.0, tile=8`,
Wiener assumed PSF sigma 1.5 px, IoU match threshold 0.3 (`aim2_segmentation.evaluate`), CNN patch 32 px, 25 epochs, seeds 0-4 (`aim3_cnn_compare`).
The defaults were chosen on 256-px synthetic images; for real beads use the pixel sizes in the table above and tune `--min-area` and `--min-distance`.

Outputs:

| File | Content |
|---|---|
| `aim1_ranking.csv` | Each candidate pipeline's mean local contrast, edge sharpness, noise estimate and combined score |
| `aim2_per_pipeline.csv` | Size MAE (px), mean IoU, precision, recall, F1 for every pipeline and both segmenters |
| `figure_pipeline_comparison.png` | Raw vs. top-scored image, and watershed F1 per pipeline |
| `aim3_data_efficiency.csv/.png` | Test accuracy vs. training fraction, raw vs processed (only if PyTorch is installed) |

## Example output (bundled sample data, watershed segmentation)
Produced by `python run_pipeline.py`; copies are in `docs/example_output/`.

| Pipeline | F1 | Size MAE (px) | Mean IoU |
|---|---|---|---|
| raw (no processing) | 0.95 | 1.08 | 0.903 |
| illum. correct + CLAHE | 0.97 | 0.97 | 0.899 |
| notch + illum. + median + CLAHE | 0.96 | 0.89 | 0.901 |
| notch + illum. + Gaussian + Wiener | 0.97 | 0.72 | 0.924 |

![Pipeline comparison](docs/example_output/figure_pipeline_comparison.png)

## Known limitations
1. Results are from synthetic data with bright particles on a dark background; real images will be harder and rankings may change.
2. The Aim 1 score (contrast + sharpness - noise) does not reliably predict segmentation quality: in the example it
   ranks a pipeline without the notch filter first, where CLAHE amplifies the stripes. Selecting pipelines by
   downstream F1/size error on a validation split would be better and is not implemented.
3. Dataset-3 leaves out-of-focus particles unannotated, so precision/F1 will be too pessimistic; Aim 3 negative patches may also contain such particles.
4. Size is measured in pixels. Comparing with the manufacturer's size distribution needs a micrometre-per-pixel scale, which is not in this repository.
5. Overlapping annotated polygons overwrite each other in the rebuilt masks; RLE-encoded annotations are skipped (a count is printed). The 1087 annotated images are about half of Dataset-3, and 150 um beads make up over half of the polygons.
6. Aim 3 uses a stand-in task (particle vs background patches) and is untested end to end (see status note).
7. Wiener restoration assumes a Gaussian blur; the real blur is unknown.
8. One random draw per condition in Aim 2; no confidence intervals yet.
9. No license has been chosen; add one before making the repository public if you want others to reuse the code.

## Author and acknowledgments
Hardik Tanti. Thanks to the OpenCrystalData authors (Barhate, Boyle, Salami, Wu, Taherimakhsousi, Rabinowitz, Bommarius,
Cardona, Nagy, Rousseau, Grover) for releasing the dataset. Related work informing the design: Cardona et al. (2018),
Lins et al. (2022), Wu et al. (2023), Daus et al. (2024); full references are in the project proposal.
