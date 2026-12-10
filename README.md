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
- The code was developed and tested on **synthetic images only**, because real OpenCrystalData was not
  accessible from the development environment. Numbers below describe the synthetic sample, **not** real
  crystallization data, and are not evidence for or against the hypothesis.
- **Aim 3 (CNN training) has not been run end to end**: PyTorch could not be installed in the environment where the
  code was written. The patch-building and train/test-split code was tested; the CNN training code is syntax-checked only.
  `run_pipeline.py` skips Aim 3 automatically if PyTorch is missing.

## Repository structure
    .
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── run_pipeline.py            main entry point (Aims 1-3)
    ├── src/
    │   ├── synthetic_data.py      simulated degraded crystal images with exact ground-truth masks
    │   ├── aim1_preprocessing.py
    │   ├── aim2_segmentation.py
    │   └── aim3_cnn_compare.py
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
- **Bundled sample (works out of the box):** `data/sample/`, 12 synthetic 256x256 image/mask pairs. Regenerate with
  `python scripts/make_sample_data.py --n 12 --seed 2026`.
- **Real data (not included):** OpenCrystalData is published by Barhate et al. (2024),
  *Digital Chemical Engineering*, 11, 100150, https://doi.org/10.1016/j.dche.2024.100150.
  Files are hosted on Kaggle: https://www.kaggle.com/opencrystaldata/datasets
  1. Sign in to Kaggle (free account) and open the link above.
  2. Choose the sub-dataset(s) you want and download them (website download, or the Kaggle CLI with your own
     API token; never commit the token, `kaggle.json` is git-ignored).
  3. Unzip into `data/raw/<name>/`.
  4. Arrange or convert the files into the format below. The native OpenCrystalData file layout has not been
     inspected for this repository, so a small conversion script may be needed; `load_real()` in `run_pipeline.py` is where to adapt it.
- **Expected format** (details in `data/README.md`): `<folder>/images/<name>.png` (grayscale image) and
  `<folder>/masks/<name>.png` (integer instance mask, 0 = background), paired by file name.

## Running
1. (Optional) regenerate the sample data: `python scripts/make_sample_data.py`
2. Run the full workflow on the bundled sample: `python run_pipeline.py`
3. Or on your own data: `python run_pipeline.py --data data/raw/<name> --out outputs/<name>`
4. Look in the output folder (default `outputs/`, git-ignored) for the files listed below.

Inputs and parameters:

| Argument | Default | Meaning |
|---|---|---|
| `--data` | `data/sample` | Folder with `images/` and `masks/`, or the word `synthetic` to generate images in memory |
| `--out` | `outputs` | Output folder (created if missing) |
| `--n`, `--seed` | 40, 7 | Only for `--data synthetic`: number of images and random seed |

Key internal parameters (change in the source if needed): FFT spike detection threshold `z_thresh=3.0`
(`aim1_preprocessing.find_periodic_peaks`; tuned on synthetic data, re-check on real images), CLAHE `clip=2.0, tile=8`,
Wiener assumed PSF sigma 1.5 px, watershed `min_distance=7`, match threshold IoU >= 0.3 (`aim2_segmentation`),
CNN patch size 32 px, 25 epochs, seeds 0-4 (`aim3_cnn_compare`).

Outputs:

| File | Content |
|---|---|
| `aim1_ranking.csv` | Each candidate pipeline's mean local contrast, edge sharpness, noise estimate and combined score |
| `aim2_per_pipeline.csv` | Segmentation size MAE (px), mean IoU, precision, recall, F1 for every pipeline and both segmenters |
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
3. Aim 3 uses a stand-in task (particle vs background patches) and is untested end to end (see status note).
4. Wiener restoration assumes a Gaussian blur; the real blur on OpenCrystalData is unknown.
5. Only one random draw per condition in Aim 2; no confidence intervals yet.
6. No license has been chosen; add one before making the repository public if you want others to reuse the code.

## Author and acknowledgments
Hardik Tanti. Thanks to the OpenCrystalData authors (Barhate, Boyle, Salami, Wu, Taherimakhsousi, Rabinowitz, Bommarius,
Cardona, Nagy, Rousseau, Grover) for releasing the dataset. Related work informing the design: Cardona et al. (2018),
Lins et al. (2022), Wu et al. (2023), Daus et al. (2024); full references are in the project proposal.
