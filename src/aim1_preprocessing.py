"""
Aim 1: characterize image degradation and build a classical
enhancement/restoration pipeline.

Steps (matching the proposal):
  1. Diagnose: intensity histogram + 2D FFT spectrum
  2. Enhance:  CLAHE
  3. Denoise:  Gaussian, median, frequency-domain low-pass / notch
  4. Restore:  Wiener deconvolution (assumed Gaussian PSF)
  5. Score each candidate pipeline by local contrast and edge sharpness,
     and keep the best one.
"""
import hashlib
import itertools
import numpy as np
import cv2
from scipy import ndimage
from skimage.restoration import wiener


# ---------------------------------------------------------------- diagnosis
def diagnose(img):
    """Return histogram, FFT log-magnitude, and a simple illumination-unevenness score."""
    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    mag = np.log1p(np.abs(f))
    # illumination unevenness: std of a heavily blurred copy relative to its mean
    low = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigmaX=img.shape[1] / 8)
    unevenness = float(low.std() / (low.mean() + 1e-6))
    return {"hist": hist, "fft_mag": mag, "unevenness": unevenness}


def find_periodic_peaks(fft_mag, n_peaks=2, min_radius=4, z_thresh=3.0):
    """
    Find isolated spectral spikes (periodic interference).
    The radial-median profile is subtracted first, so smooth low-frequency energy
    (lighting gradients) is not mistaken for a periodic pattern. Only spikes more
    than `z_thresh` robust SDs above the residual are returned (none if clean).
    """
    h, w = fft_mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices(fft_mag.shape)
    r = np.hypot(yy - cy, xx - cx).astype(int)
    # one pass over the image instead of one mask per radius (about 4x faster on 1360x1024 images)
    prof = np.asarray(ndimage.median(fft_mag, labels=r, index=np.arange(r.max() + 1)), dtype=np.float64)
    prof = np.nan_to_num(prof)
    resid = fft_mag - prof[r]
    resid[r < min_radius] = 0
    mad = np.median(np.abs(resid - np.median(resid))) + 1e-6
    z = resid / (1.4826 * mad)
    peaks = []
    for _ in range(n_peaks):
        y, x = np.unravel_index(np.argmax(z), z.shape)
        if z[y, x] < z_thresh:
            break
        peaks.append((y, x))
        z[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = 0
        z[max(0, 2 * cy - y - 4):2 * cy - y + 5, max(0, 2 * cx - x - 4):2 * cx - x + 5] = 0  # mirror
    return peaks


# ---------------------------------------------------------------- operators
def illumination_correct(img, sigma_frac=0.15):
    """Flatten uneven lighting by dividing out a heavy low-pass background estimate."""
    f = img.astype(np.float32)
    bg = cv2.GaussianBlur(f, (0, 0), sigmaX=img.shape[1] * sigma_frac)
    out = f / (bg + 1e-6) * bg.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe(img, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


def gaussian(img, sigma=1.2):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def median(img, k=3):
    return cv2.medianBlur(img, k)


def fft_notch(img, peaks, radius=3):
    """Remove periodic interference by zeroing small discs around spectral peaks (and mirrors)."""
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    h, w = img.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    mask = np.ones((h, w), dtype=np.float32)
    for (y, x) in peaks:
        for (py, px) in [(y, x), (2 * cy - y, 2 * cx - x)]:
            mask[(yy - py) ** 2 + (xx - px) ** 2 <= radius ** 2] = 0
    out = np.fft.ifft2(np.fft.ifftshift(f * mask)).real
    return np.clip(out, 0, 255).astype(np.uint8)


def fft_lowpass(img, cutoff_frac=0.35):
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    h, w = img.shape
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(yy - h // 2, xx - w // 2)
    H = np.exp(-(d ** 2) / (2 * (cutoff_frac * min(h, w) / 2) ** 2))  # Gaussian low-pass
    out = np.fft.ifft2(np.fft.ifftshift(f * H)).real
    return np.clip(out, 0, 255).astype(np.uint8)


def wiener_restore(img, psf_sigma=1.5, balance=0.1):
    """Wiener deconvolution assuming a Gaussian blur PSF (an assumption; see proposal contingency)."""
    k = int(6 * psf_sigma) | 1
    ax = np.arange(k) - k // 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * psf_sigma ** 2))
    psf = g / g.sum()
    x = img.astype(np.float32) / 255.0
    out = wiener(x, psf, balance)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- scoring
def local_contrast(img, win=15):
    f = img.astype(np.float32)
    mean = cv2.blur(f, (win, win))
    sq = cv2.blur(f * f, (win, win))
    return float(np.sqrt(np.clip(sq - mean ** 2, 0, None)).mean())


def edge_sharpness(img):
    """Mean gradient magnitude on strong edges (higher = crisper boundaries)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    thr = np.percentile(g, 95)
    return float(g[g >= thr].mean())


def noise_estimate(img):
    """Robust noise sigma estimate (Immerkaer's method)."""
    f = img.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    s = np.abs(cv2.filter2D(f, -1, k)).sum()
    h, w = img.shape
    return float(s * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def score(img):
    """Combined score: reward contrast + sharpness, penalize residual noise."""
    return local_contrast(img) + 0.5 * edge_sharpness(img) - 3.0 * noise_estimate(img)


# ---------------------------------------------------------------- pipelines
_PEAK_CACHE = {}


def _cached_peaks(img):
    """Periodic-peak detection is the slowest diagnostic step and the runner asks for it once per
    pipeline per image, so remember the result per image content."""
    key = (img.shape, hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=16).digest())
    if key not in _PEAK_CACHE:
        if len(_PEAK_CACHE) > 256:
            _PEAK_CACHE.clear()
        _PEAK_CACHE[key] = find_periodic_peaks(diagnose(img)["fft_mag"])
    return _PEAK_CACHE[key]


def candidate_pipelines(img):
    """Build a small, interpretable set of candidate pipelines (name -> function)."""
    peaks = _cached_peaks(img)

    def p_none(x):
        return x

    def p_clahe(x):
        return clahe(x)

    def p_illum_clahe(x):
        return clahe(illumination_correct(x))

    def p_notch_gauss(x):
        return gaussian(illumination_correct(fft_notch(x, peaks)), 1.2)

    def p_notch_median_clahe(x):
        return clahe(median(illumination_correct(fft_notch(x, peaks)), 3))

    def p_notch_gauss_wiener(x):
        return wiener_restore(gaussian(illumination_correct(fft_notch(x, peaks)), 0.8))

    def p_lowpass_clahe(x):
        return clahe(fft_lowpass(illumination_correct(x)))

    return {
        "raw (no processing)": p_none,
        "CLAHE only": p_clahe,
        "illum. correct + CLAHE": p_illum_clahe,
        "notch + illum. + Gaussian": p_notch_gauss,
        "notch + illum. + median + CLAHE": p_notch_median_clahe,
        "notch + illum. + Gaussian + Wiener": p_notch_gauss_wiener,
        "illum. + FFT low-pass + CLAHE": p_lowpass_clahe,
    }


def evaluate_pipelines(images):
    """Average each candidate's score over a set of images; return ranked results."""
    totals = {}
    for img in images:
        for name, fn in candidate_pipelines(img).items():
            out = fn(img)
            totals.setdefault(name, []).append(
                (local_contrast(out), edge_sharpness(out), noise_estimate(out), score(out))
            )
    rows = []
    for name, vals in totals.items():
        v = np.mean(vals, axis=0)
        rows.append({"pipeline": name, "local_contrast": v[0], "edge_sharpness": v[1],
                     "noise_sigma": v[2], "score": v[3]})
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def apply_best(images, ranked):
    """Apply the top-ranked non-raw pipeline to every image."""
    best_name = next(r["pipeline"] for r in ranked if not r["pipeline"].startswith("raw"))
    out = []
    for img in images:
        out.append(candidate_pipelines(img)[best_name](img))
    return best_name, out
