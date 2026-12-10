"""
Aim 3: train a small CNN on RAW vs PROCESSED images and compare accuracy and
data efficiency (accuracy as a function of training-set size).

Task (stand-in for OCD): classify 32x32 patches as
    1 = patch centred on a particle,  0 = background patch (no particle pixels).
For the real OpenCrystalData, replace `build_patches` with the label that
matches the sub-dataset you choose (e.g. impurity vs. crystal, size bin).

Design for a fair test (matches the proposal):
  * identical architecture, optimizer, epochs and seeds for both inputs
  * train/test split is done by IMAGE (no patches from one image on both sides)
  * data efficiency = test accuracy when training on 5%, 10%, 25%, 50%, 100%
    of the training patches, repeated over several seeds (mean +/- SD)

NOTE: the numpy parts (build_patches, split_by_image) are tested in this
repository's sandbox on masks built from PolyS polygons or toy images. The PyTorch parts require `pip install torch` and were
NOT executed in the sandbox used to write this file; run them on your machine.
"""
import numpy as np

PATCH = 32


# ---------------------------------------------------------------- data (numpy)
def build_patches(images, masks, n_pos_per_img=6, n_neg_per_img=6, seed=0):
    """Return X (N,1,32,32 float32 in [0,1]), y (N,), img_idx (N,) for leakage-free splitting."""
    rng = np.random.default_rng(seed)
    half = PATCH // 2
    X, y, idx = [], [], []
    for k, (img, m) in enumerate(zip(images, masks)):
        h, w = img.shape
        pad = np.pad(img, half, mode="reflect")
        ids = [i for i in np.unique(m) if i != 0]
        rng.shuffle(ids)
        for pid in ids[:n_pos_per_img]:
            ys, xs = np.nonzero(m == pid)
            cy, cx = int(ys.mean()), int(xs.mean())
            X.append(pad[cy:cy + PATCH, cx:cx + PATCH]); y.append(1); idx.append(k)
        got, tries = 0, 0
        while got < n_neg_per_img and tries < 200:
            tries += 1
            cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
            y0, x0 = max(0, cy - half), max(0, cx - half)
            if (m[y0:cy + half, x0:cx + half] > 0).any():
                continue
            X.append(pad[cy:cy + PATCH, cx:cx + PATCH]); y.append(0); idx.append(k); got += 1
    X = np.asarray(X, dtype=np.float32)[:, None] / 255.0
    return X, np.asarray(y, dtype=np.int64), np.asarray(idx)


def split_by_image(idx, test_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(idx)
    rng.shuffle(uniq)
    n_test = max(1, int(len(uniq) * test_frac))
    test_imgs = set(uniq[:n_test].tolist())
    is_test = np.array([i in test_imgs for i in idx])
    return ~is_test, is_test


# ---------------------------------------------------------------- model (torch)
def _torch():
    import torch, torch.nn as nn  # imported lazily so the numpy parts work without torch
    return torch, nn


def make_cnn():
    torch, nn = _torch()
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16x16
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 8x8
        nn.Flatten(), nn.Linear(16 * 8 * 8, 32), nn.ReLU(), nn.Linear(32, 2),
    )


def train_eval(Xtr, ytr, Xte, yte, seed, epochs=25, lr=1e-3, batch=32):
    torch, nn = _torch()
    torch.manual_seed(seed)
    model = make_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xte_t, yte_t = torch.from_numpy(Xte), torch.from_numpy(yte)
    n = len(Xtr_t)
    for _ in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            lossf(model(Xtr_t[b]), ytr_t[b]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(Xte_t).argmax(1)
    return float((pred == yte_t).float().mean())


def data_efficiency(raw_imgs, proc_imgs, masks, fractions=(0.05, 0.1, 0.25, 0.5, 1.0),
                    seeds=(0, 1, 2, 3, 4)):
    """Return {input_name: {fraction: [acc per seed]}} for 'raw' and 'processed'."""
    out = {"raw": {}, "processed": {}}
    for name, imgs in [("raw", raw_imgs), ("processed", proc_imgs)]:
        X, y, idx = build_patches(imgs, masks, seed=123)       # same patch locations for both inputs
        for f in fractions:
            accs = []
            for s in seeds:
                tr, te = split_by_image(idx, seed=s)
                tr_ids = np.nonzero(tr)[0]
                rng = np.random.default_rng(s)
                keep = rng.choice(tr_ids, size=max(4, int(len(tr_ids) * f)), replace=False)
                accs.append(train_eval(X[keep], y[keep], X[te], y[te], seed=s))
            out[name][f] = accs
    return out
