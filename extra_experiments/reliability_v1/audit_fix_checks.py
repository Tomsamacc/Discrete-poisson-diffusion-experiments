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
    tiny = torch.tensor(1e-320, dtype=torch.float64)
    assert float(tiny) > 0.0
    loss = poisson_bregman(torch.tensor(0.0, dtype=torch.float64), tiny)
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

    prepared = prepare(
        "nb",
        torch.tensor([1.0e6], dtype=torch.float64),
        torch.tensor([1.0e6 ** 2 + 1.0e8], dtype=torch.float64),
        policy="strict",
    )
    assert float(prepared["params"]["shape"][0]) >= 1.0e4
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

    from count_round.sample_ours import generate, physical_counts
    import math
    import sys as _sys
    import types

    scale = np.ones(2, dtype=np.float64)
    sampler = ProductionMoments(2)
    for kernel in ("poisson", "nb", "twopois"):
        generated = generate(sampler, scale, 2, 2, kernel, 0, torch.device("cpu"), batch=2)
        assert generated["continuous"].shape == (2, 2)
        assert generated["failed"].shape == (2,)

    counts, failed_counts = physical_counts(torch.tensor([[2.0 ** 63], [1.0], [float("nan")]], dtype=torch.float64))
    assert bool(failed_counts[0]) and int(counts[0, 0]) < 0
    assert not bool(failed_counts[1]) and int(counts[1, 0]) == 1
    assert bool(failed_counts[2])

    zero_mean = parameters(
        "nb",
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([1e-13], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    assert bool(zero_mean["infeasible"].all()) and not bool(zero_mean["limit"].any())

    near = prepare(
        "nb",
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([1.0 + 1e-12], dtype=torch.float64),
        policy="strict",
    )
    logged = float(log_prob(near, torch.tensor([0.0], dtype=torch.float64), 1.0))
    shape_near = float(near["params"]["shape"][0])
    rate_near = float(near["params"]["rate"][0])
    assert abs(logged + shape_near * math.log1p(1.0 / rate_near)) < 1e-8

    mean = torch.tensor([1e-10], dtype=torch.float64)
    variance = mean * (1.0 - mean)
    shape_capped = (mean * mean / variance).clamp(1e-4, 1e6)
    assert abs(float(shape_capped / (shape_capped / mean)) - 1e-10) < 1e-22

    from bench.count2d_run import w2_empirical
    stub = types.ModuleType("ot")
    stub.unif = lambda n: np.ones(int(n)) / float(n)
    stub.emd = lambda *_args, **_kwargs: None
    _sys.modules["ot"] = stub
    same = np.asarray([[0.0], [1.0]])
    assert abs(w2_empirical(same, same)) < 1e-12

    from mpdm_kernel.sample import rollout

    class _OneBad(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def moments(self, count, gamma, adapter):
            self.calls += 1
            output = torch.zeros_like(count)
            if self.calls == 1:
                output = output.clone()
                output[..., 0] = float("nan")
            return {"m1": output, "m2": torch.zeros_like(output), "m3": torch.zeros_like(output)}

    _readouts, failed_paths, _summary = rollout(
        _OneBad(), "poisson", np.asarray([0.0, 1.0]), 1, (2,), "A", torch.Generator(), device="cpu"
    )
    assert bool(failed_paths.reshape(-1)[0])

    boundary = cifar_maps(
        torch.tensor([[-20.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([1.0]),
        torch.tensor([1.0]),
        "valid_shape",
        "bounded",
        1e-4,
    )[0][0]
    assert float(boundary[0] * boundary[2]) + 1e-30 >= float(boundary[1] ** 2)

    print({"audit_fix_checks": "passed", "nb_bound": bound["bound_nb"], "tv_lower": tv_lower})


if __name__ == "__main__":
    main()
