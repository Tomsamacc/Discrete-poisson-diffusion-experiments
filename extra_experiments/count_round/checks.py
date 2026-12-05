"""CPU checks for the count round. They do not train and do not need a GPU."""

import numpy as np
import torch
from scipy import sparse

from bench.train_count_matrix import exposure, gene_scale
from count_round.bregman import full_poisson_bregman, mean_bregman
from count_round.matrices import signal_scale_dense_or_sparse
from count_round.model import ProductionMoments, configure_mean, mapped_moments, raw_gaps
from count_round.sample_ours import apply_increment
from count_stability.metrics import _mmd_from_kernels


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_bregman():
    prediction = torch.zeros(1, requires_grad=True)
    target = torch.ones(1)
    loss = full_poisson_bregman(prediction, target)
    _check(float(loss.abs()) < 1e-6, "equal prediction is not zero")
    zero = full_poisson_bregman(torch.zeros(1), torch.zeros(1))
    _check(abs(float(zero) - 1.0) < 1e-6, "zero label")
    value = full_poisson_bregman(torch.zeros(1), torch.tensor([2.0]))
    expected = 2.0 * np.log(2.0) - 2.0 + 1.0
    _check(abs(float(value) - expected) < 1e-5, "positive formula")
    left = mean_bregman(prediction, target)
    left.backward()
    _check(prediction.grad is not None and abs(float(prediction.grad)) < 1e-5, "gradient at equality")


def check_parameters():
    model = ProductionMoments(2000, 128)
    total = sum(parameter.numel() for parameter in model.parameters())
    mean_params = sum(parameter.numel() for parameter in list(model.trunk.parameters()) + list(model.head1.parameters()))
    _check(total == 1_063_280, f"total {total}")
    _check(mean_params == 547_280, f"mean {mean_params}")


def check_map_and_init():
    torch.manual_seed(0)
    model = ProductionMoments(4, 8)
    prior = np.array([0.2, 0.4, 0.6, 0.8])
    log_c = np.zeros(4)
    configure_mean(model, "softplus_fixed_mse", prior, log_c, log_c, log_c)
    with torch.no_grad():
        mean, _ = model.predict(torch.zeros(1, 4), torch.zeros(1))
    _check(float((mean.numpy().reshape(-1) - prior).max()) < 1e-5, "softplus init")
    configure_mean(model, "log_full_poisson_bregman", prior, log_c, log_c, log_c)
    with torch.no_grad():
        mean, _ = model.predict(torch.zeros(1, 4), torch.zeros(1))
    _check(np.max(np.abs(mean.numpy().reshape(-1) - prior)) < 1e-5, "log init")
    theta2 = torch.full((1, 4), -40.0)
    theta3 = torch.full((1, 4), -40.0)
    mapped = mapped_moments(model, mean, theta2, theta3)
    m1 = mapped["m1"].double()
    _check(bool((mapped["m2"] + 1e-8 >= m1.square()).all()), "m2 gap")
    _check(bool((mapped["m3"] * m1 + 1e-6 >= mapped["m2"].square()).all()), "m3 gap")
    zero = torch.zeros_like(mean)
    mapped_zero = mapped_moments(model, zero, theta2, theta3)
    _check(float(mapped_zero["m2"].abs().sum()) == 0.0, "zero mean higher moment")
    log_gap2, log_gap3, report = raw_gaps(prior, np.square(prior) + 0.1, np.power(prior, 3) + 1.0)
    _check(log_gap2.shape == (4,) and "fraction_gap2_floored" in report, "gaps")


def check_increment():
    z = torch.ones(2, 3)
    updated, bad = apply_increment(z, torch.tensor([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]))
    _check(bool(bad[1]) and not bool(bad[0]), "negative draw is a failed path")
    _check(float(updated[1, 0]) == 1.0, "failed increment is not added")


def check_scale_and_exposure():
    matrix = sparse.csr_matrix(np.array([[0, 2, 5], [0, 4, 0], [1, 3, 7]], dtype=np.int32))
    ours = signal_scale_dense_or_sparse(matrix)
    reference = gene_scale(matrix).astype(np.float64)
    _check(np.allclose(ours, reference), "scale rule")
    grid = exposure(4, 100.0, "cpu")
    _check(float(grid[0]) == 0.0 and float(grid[-1]) == 100.0, "exposure ends")
    _check(abs(float(grid[2]) - 100.0 * (2 / 4) ** 2) < 1e-5, "exposure quadratic")


def check_rng_roundtrip():
    generator = np.random.default_rng(0)
    generator.integers(0, 10)
    state = generator.bit_generator.state
    restored = np.random.default_rng()
    restored.bit_generator.state = state
    _check(int(generator.integers(0, 1000)) == int(restored.integers(0, 1000)), "numpy rng restore")


def check_mmd_definition():
    eye = torch.eye(3)
    value = _mmd_from_kernels(eye, eye, torch.zeros(3, 3))
    _check(abs(value - 0.0) < 1e-8, "disjoint diagonal-free self kernels")


def main():
    check_bregman()
    check_parameters()
    check_map_and_init()
    check_increment()
    check_scale_and_exposure()
    check_rng_roundtrip()
    check_mmd_definition()
    print({"count_round_checks": "passed", "n": 7}, flush=True)


if __name__ == "__main__":
    main()
