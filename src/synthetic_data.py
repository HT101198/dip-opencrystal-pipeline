"""
Synthetic stand-in for OpenCrystalData (Barhate et al., 2024).

This sandbox cannot reach Kaggle, so this module generates images that mimic
the *degradations* OCD images are known to have (uneven illumination, blur,
noise, overlapping particles) along with an exact ground-truth particle mask,
so the rest of the pipeline (Aim 1-3) can be built, run, and sanity-checked
end to end right now.

Swap-in instructions for the real dataset are in the top-level README.md.
"""
import numpy as np
import cv2


def _polygon_particle(rng, center, radius, n_sides=None):
    """Draw a roughly polygonal (crystal-like) particle mask."""
    if n_sides is None:
        n_sides = rng.integers(5, 9)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n_sides))
    radii = radius * rng.uniform(0.75, 1.05, n_sides)
    pts = np.stack([
        center[0] + radii * np.cos(angles),
        center[1] + radii * np.sin(angles),
    ], axis=1).astype(np.int32)
    return pts


def make_image(size=256, n_particles=12, seed=0, degrade=True):
    """
    Returns (raw_image, clean_image, instance_mask, particle_records)

    raw_image:      uint8 HxW, degraded (what a classical pipeline must clean up)
    clean_image:    uint8 HxW, same scene without noise/blur/vignetting (reference)
    instance_mask:  int32 HxW, 0 = background, 1..N = particle id (ground truth)
    particle_records: list of dicts with true radius (px) per particle id
    """
    rng = np.random.default_rng(seed)
    clean = np.full((size, size), 40, dtype=np.float32)  # dark liquor background
    mask = np.zeros((size, size), dtype=np.int32)
    records = []

    placed = []
    pid = 1
    attempts = 0
    while len(placed) < n_particles and attempts < n_particles * 20:
        attempts += 1
        r = rng.uniform(10, 22)
        cx = rng.uniform(r + 5, size - r - 5)
        cy = rng.uniform(r + 5, size - r - 5)
        # allow some overlap (real crystals touch each other) but not total overlap
        too_close = any(np.hypot(cx - px, cy - py) < 0.55 * (r + pr) for (px, py, pr) in placed)
        if too_close:
            continue
        placed.append((cx, cy, r))
        poly = _polygon_particle(rng, (cx, cy), r)
        brightness = rng.uniform(170, 230)
        layer = np.zeros_like(clean)
        cv2.fillPoly(layer, [poly], brightness)
        clean = np.maximum(clean, layer)
        inst = np.zeros_like(mask)
        cv2.fillPoly(inst, [poly], pid)
        # only claim pixels not already claimed, to keep instance ids clean
        free = (mask == 0)
        mask[free & (inst > 0)] = pid
        records.append({"id": pid, "true_radius_px": r, "center": (cx, cy)})
        pid += 1

    raw = clean.copy()
    if degrade:
        # 1) uneven illumination: a smooth multiplicative vignette + gradient
        yy, xx = np.mgrid[0:size, 0:size]
        gradient = 1.0 - 0.35 * (xx / size)
        cx0, cy0 = rng.uniform(0.3, 0.7) * size, rng.uniform(0.3, 0.7) * size
        dist = np.hypot(xx - cx0, yy - cy0) / (size * 0.75)
        vignette = np.clip(1.0 - 0.3 * dist, 0.5, 1.0)
        raw = raw * gradient * vignette

        # 2) blur (defocus / motion)
        k = rng.choice([3, 5, 7])
        raw = cv2.GaussianBlur(raw, (k, k), 0)

        # 3) sensor noise
        raw = raw + rng.normal(0, 9, raw.shape)

        # 4) occasional periodic interference (e.g. flicker), visible in FFT
        if rng.random() < 0.7:
            freq = rng.uniform(0.04, 0.09)
            stripes = 6 * np.sin(2 * np.pi * freq * xx)
            raw = raw + stripes

    raw = np.clip(raw, 0, 255).astype(np.uint8)
    clean = np.clip(clean, 0, 255).astype(np.uint8)
    return raw, clean, mask, records


def make_dataset(n_images=40, size=256, seed=0):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_images):
        n_particles = int(rng.integers(6, 16))
        raw, clean, mask, records = make_image(
            size=size, n_particles=n_particles, seed=int(rng.integers(0, 1_000_000))
        )
        items.append({"raw": raw, "clean": clean, "mask": mask, "records": records})
    return items


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    raw, clean, mask, records = make_image(seed=42)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(raw, cmap="gray"); ax[0].set_title("Raw (degraded)")
    ax[1].imshow(clean, cmap="gray"); ax[1].set_title("Clean reference")
    ax[2].imshow(mask, cmap="nipy_spectral"); ax[2].set_title(f"Ground truth ({len(records)} particles)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    import os
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    os.makedirs(out, exist_ok=True)
    plt.savefig(os.path.join(out, "sample_synthetic.png"), dpi=130)
    print(f"saved preview to {out}/sample_synthetic.png")
