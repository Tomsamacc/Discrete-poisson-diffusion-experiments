"""Toy splits and the image augmentation shared by both adapters."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mpdm_kernel.analytic import sample_mixture
from mpdm_kernel.io import write_json
from mpdm_kernel.spec import LOG_GAMMA_RANGE, RUN, TOY_TEST, TOY_VAL


def _save_split(path, seed, number):
    path = Path(path)
    if path.is_file():
        return
    generator = np.random.default_rng(int(seed))
    clean, component = sample_mixture(generator, int(number))
    bins = np.concatenate([np.zeros(1), np.exp(np.linspace(LOG_GAMMA_RANGE[0], LOG_GAMMA_RANGE[1], 7))])
    choice = np.arange(int(number)) % bins.shape[0]
    gamma = bins[choice]
    count = np.zeros_like(clean)
    positive = gamma > 0
    count[positive] = generator.poisson(gamma[positive, None] * clean[positive])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, clean=clean, count=count.astype(np.int64), gamma=gamma, component=component, seed=np.int64(seed))
    write_json(path.with_suffix(".json"), {
        "rows": int(number),
        "seed": int(seed),
        "gamma_bins": bins.tolist(),
        "rule": "row index modulo 8 selects gamma 0 and seven log-spaced exposures",
    })


def toy_splits():
    root = RUN / "toy" / "splits"
    _save_split(root / "val.npz", 20261204, TOY_VAL)
    _save_split(root / "test.npz", 20261205, TOY_TEST)
    return root


def augment_images(images):
    """Horizontal flip 0.5, translation uniform [-10, 10], rotation uniform [-2, 2] degrees."""
    batch, _, height, width = images.shape
    flip = torch.rand(batch, device=images.device) < 0.5
    images = torch.where(flip.view(batch, 1, 1, 1), images.flip(-1), images)
    angle = (torch.rand(batch, device=images.device) * 4.0 - 2.0) * math.pi / 180.0
    shift = torch.rand(batch, 2, device=images.device) * 20.0 - 10.0
    cosine = angle.cos()
    sine = angle.sin()
    theta = images.new_zeros(batch, 2, 3)
    theta[:, 0, 0] = cosine
    theta[:, 0, 1] = -sine
    theta[:, 1, 0] = sine
    theta[:, 1, 1] = cosine
    theta[:, 0, 2] = shift[:, 0] * 2.0 / float(width)
    theta[:, 1, 2] = shift[:, 1] * 2.0 / float(height)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
