"""Gaussian-fit PCA W2 for the Dentate Gyrus counts.

PCA is fit on the training split only. The reported floor compares two
disjoint halves of the test split in that same feature space.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later/dentate_gyrus")
OUT = Path(
    "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/e_later/dentate_gyrus"
)


def gaussian_w2(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu_x = x.mean(0)
    mu_y = y.mean(0)
    cov_x = np.cov(x, rowvar=False)
    cov_y = np.cov(y, rowvar=False)
    diff = mu_x - mu_y
    evals, evecs = np.linalg.eigh(cov_y)
    root_y = (evecs * np.sqrt(np.maximum(evals, 0.0))) @ evecs.T
    mid = root_y @ cov_x @ root_y
    mid_evals = np.linalg.eigvalsh(mid)
    trace = np.trace(cov_x) + np.trace(cov_y) - 2.0 * np.sqrt(np.maximum(mid_evals, 0.0)).sum()
    return float(np.sqrt(max(float(diff @ diff + trace), 0.0)))


def main():
    train = np.log1p(np.load(DATA / "x_train.npy").astype(np.float32))
    test = np.log1p(np.load(DATA / "x_test.npy").astype(np.float32))
    pca = PCA(n_components=0.90, svd_solver="full", random_state=20261125)
    pca.fit(train)
    projected = pca.transform(test)
    rng = np.random.default_rng(20261125)
    order = rng.permutation(projected.shape[0])
    half = projected.shape[0] // 2
    left = projected[order[:half]]
    right = projected[order[half : 2 * half]]
    payload = {
        "protocol": "gaussian_fit_pca_w2",
        "pca_components": int(pca.n_components_),
        "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "fit_on": "train_log1p",
        "n_train": int(train.shape[0]),
        "n_test": int(test.shape[0]),
        "test_half_vs_half_w2": gaussian_w2(left, right),
        "n_per_half": int(half),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pca_w2_floor.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
