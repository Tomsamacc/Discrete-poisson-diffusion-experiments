"""CPU checks for the audit_fix_v1 corrections. This is not a CUDA acceptance run."""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extra_experiments"))

from bench.kernels import log_prob, prepare
from cifar.losses import cifar_maps
from count_round.model import ProductionMoments
from count_round.sample_ours import _moments
from mpdm_kernel.models import unbounded_moments
from mpdm_kernel.step import parameters
from reliability_v1.numerics import poisson_bregman
from test_exp.oracle_kernels import exact_marginal_bounds, kernel_pmf_scalar, mixture_poisson, tv_parts


def main():
    loss = poisson_bregman(torch.tensor(0.0), torch.tensor(1e-320))
    assert torch.isfinite(loss).all() and abs(float(loss) - 1.0) < 1e-6

    try:
        prepare("nb", torch.tensor([0.0]), torch.tensor([1.0]), policy="strict")
    except ValueError:
        pass
    else:
        raise AssertionError("impossible NB moments were accepted")

    try:
        prepare("twopois", torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([1.0]), policy="strict")
    except ValueError:
        pass
    else:
        raise AssertionError("negative-variance Two-Poisson moments were accepted")

    prepared = prepare("nb", torch.tensor([1.0e6]), torch.tensor([1.0e6 ** 2 + 1.0e8]), policy="strict")
    got = float(log_prob(prepared, torch.tensor([1010000.0]), 1.0))
    shape = 1.0e6 ** 2 / 1.0e8
    reference = float(nbinom.logpmf(1010000, shape, shape / (shape + 1.0e6)))
    assert abs(got - reference) < 1e-6, (got, reference)

    moments = unbounded_moments(torch.tensor([-50.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    ratio = float(moments["m1"] * moments["m3"] / moments["m2"].square())
    assert ratio >= 1.0 - 1e-8, ratio

    flagged = parameters("nb", torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([1.0]))
    assert bool(flagged["infeasible"].all()) and not bool(flagged["limit"].any())

    pred = torch.tensor([[0.0, torch.logit(torch.tensor(0.2)), 0.0]])
    mapped, _scales = cifar_maps(pred, torch.tensor([1.0]), torch.tensor([1.0]), "valid_shape", "bounded", 1e-4)
    third = float(mapped[0, 2])
    assert third <= 0.22 + 1e-8, third

    model = ProductionMoments(4)

    def blocked(*_args, **_kwargs):
        raise AssertionError("head3 was called")

    model.head3.forward = blocked
    _moments(model, torch.zeros(2, 4), torch.zeros(2), 1)

    atoms = np.asarray([0.0, 1.0])
    weights = np.asarray([0.5, 0.5])
    bound = exact_marginal_bounds(atoms, weights, 1, 0.01)
    exact, exact_tail = mixture_poisson(weights, 0.01 * atoms, 30)
    approx, approx_tail, _detail = kernel_pmf_scalar("nb", "ideal", 0.5, 0.5, 0.5, 0.01, 30)
    _overlap, tv_lower, _gap = tv_parts(exact, exact_tail, approx, approx_tail)
    assert bound["bound_nb"] >= tv_lower, (bound["bound_nb"], tv_lower)
    print({"audit_fix_checks": "passed", "nb_bound": bound["bound_nb"], "tv_lower": tv_lower})


if __name__ == "__main__":
    main()
