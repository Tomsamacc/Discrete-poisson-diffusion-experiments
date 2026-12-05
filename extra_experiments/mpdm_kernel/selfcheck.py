"""CPU checks required before the long allocations."""

import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.stats import gamma as gamma_density
from scipy.stats import poisson

from mpdm_kernel.analytic import gamma_posterior_moments, loss_scales, mixture_moments, nb_log_pmf, prior_mean
from mpdm_kernel.grids import shifted_log_100_v1
from mpdm_kernel.io import sha256_file, write_json
from mpdm_kernel.models import ImageMoments, ToyMoments, adapt, bounded_moments, parameter_report
from mpdm_kernel.spec import (
    NN_FILE,
    RUN,
    TOY_TOTAL_PARAMETERS,
    TOY_TRUNK_PARAMETERS,
    UNET_FILE,
    WEIGHT_NORMALIZER,
)
from mpdm_kernel.step import increment


def _check(condition, name, rows):
    rows.append({"check": name, "passed": bool(condition)})
    if not condition:
        raise RuntimeError(name)


def run(root=None):
    root = Path(root) if root is not None else RUN / "audit"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    grid = shifted_log_100_v1(32)
    _check(grid[0] == 0.0 and abs(grid[-1] - 100.0) < 1e-10 and np.all(np.diff(grid) > 0), "shifted grid", rows)
    _check(abs(WEIGHT_NORMALIZER - (math.exp(7.0) - math.exp(-7.0)) / 14.0) < 1e-12, "importance constant", rows)

    raw = torch.tensor([[2.0, 0.0], [4.0, 1.0]])
    gamma = torch.tensor([1.0, 0.0])
    image_a, time_a = adapt(raw, gamma, "A")
    image_b, time_b = adapt(raw, gamma, "B")
    _check(torch.allclose(image_a[0], raw[0] / 1.0) and torch.allclose(image_b[0], raw[0] / 2.0), "adapter formulas", rows)
    _check(abs(float(time_a[1]) - math.log(math.exp(-7.0))) < 1e-5, "adapter A gamma 0 uses gmin", rows)
    _check(abs(float(time_b[1]) - 1.0) < 1e-6, "adapter B gamma 0", rows)

    count = 4.0
    exposure = 1.5
    step = 0.7
    successes = 3.0 + count
    rate = 5.0 + exposure
    probability = rate / (rate + step)
    target = math.exp(nb_log_pmf(2.0, successes, probability))

    def integrand(value):
        return float(poisson.pmf(2, step * value) * gamma_density.pdf(value, a=successes, scale=1.0 / rate))

    integral, _error = quad(integrand, 0.0, np.inf, epsabs=1e-12, limit=200)
    _check(abs(integral - target) < 1e-8, "gamma poisson integral matches NB", rows)

    state = np.array([3.0, 1.0])
    physical = 2.0
    second = mixture_moments(state, physical)[2]
    first = mixture_moments(state, physical)[1]
    shifted = mixture_moments(state + np.array([1.0, 0.0]), physical)[1]
    _check(abs(second[0] - first[0] * shifted[0]) < 1e-8, "second-moment identity", rows)
    _check(np.allclose(prior_mean(), 2.5), "prior mean", rows)
    scales = loss_scales()
    _check(np.all(scales[1] > 0) and np.all(scales[3] > scales[2]), "loss scales", rows)

    generator = torch.Generator().manual_seed(5)
    logits = torch.randn(10000, 1, 8, 8)
    mapped = bounded_moments(logits, torch.randn_like(logits), torch.randn_like(logits))
    draw, prepared = increment("twopois", mapped["m1"], mapped["m2"], mapped["m3"], 0.25, generator)
    feasible = ~prepared["infeasible"]
    _check(float(feasible.float().mean()) > 0.999, "bounded map is two-poisson feasible", rows)
    _check(prepared["max_abs_mean_error"] < 1e-5, "two-poisson mean preserved", rows)
    _check(int(draw.min()) >= 0, "increments are nonnegative", rows)
    mean_draw, mean_prepared = increment("poisson", mapped["m1"], mapped["m2"], mapped["m3"], 0.25, torch.Generator().manual_seed(6))
    nb_draw, nb_prepared = increment("nb", mapped["m1"], mapped["m2"], mapped["m3"], 0.25, torch.Generator().manual_seed(7))
    _check(mean_prepared["max_abs_mean_error"] < 1e-8 and nb_prepared["max_abs_mean_error"] < 1e-6, "poisson and NB means", rows)
    del mean_draw, nb_draw

    toy = ToyMoments()
    report = parameter_report(toy)
    _check(report["total"] == TOY_TOTAL_PARAMETERS, "toy parameter count", rows)
    _check(report["total"] - sum(report["head_total"]) == TOY_TRUNK_PARAMETERS, "toy trunk count", rows)
    feature_gamma = torch.zeros(2)
    feature_count = torch.zeros(2, 2)
    initial = toy.moments(feature_count, feature_gamma, "A")
    _check(torch.allclose(initial["m1"], torch.full_like(initial["m1"], 2.5), atol=1e-5), "toy initial mean", rows)

    image = ImageMoments(0.2, use_checkpoint=True)
    image_report = parameter_report(image)
    image_report.pop("parameters")
    write_json(root / "parameter_counts.json", {"toy": {key: value for key, value in report.items() if key != "parameters"}, "image": image_report})
    _check(image_report["head_total"] == [1153, 1153, 1153], "image head widths", rows)
    with torch.no_grad():
        probe = image.moments(torch.zeros(1, 1, 256, 256), torch.zeros(1), "B")
    _check(probe["m1"].shape == (1, 1, 256, 256) and torch.isfinite(probe["m1"]).all(), "image forward", rows)

    moments_a = gamma_posterior_moments(1, 2.0)[1]
    _check(abs(float(moments_a) - (3.0 + 1.0) / (5.0 + 2.0)) < 1e-12, "scalar posterior mean", rows)
    write_json(root / "selfcheck.json", {"passed": all(row["passed"] for row in rows), "rows": rows})
    write_json(root / "code_identity.json", {
        "unet_sha256": sha256_file(UNET_FILE),
        "nn_sha256": sha256_file(NN_FILE),
        "unet_file": str(UNET_FILE),
    })
    write_json(root / "dedup_manifest.json", {
        "scalar_gamma_shape3_rate5": "new_target_or_condition",
        "reason_scalar": "Existing oracle priors are finite-support two_point, three_point, and rare_atom. gamma_ltj is Gamma(shape=1, scale=10).",
        "continuous_five_component": "new_target_or_condition",
        "reason_two_dimensional": "Existing Count-FM targets are integer Gamma-Poisson mixtures, not this continuous five-component target.",
        "brainweb": "missing_data",
        "cifar_checkpoints": "not_reused",
        "reason_cifar": "Different resolution, task, and input contract. CIFAR configs are unchanged.",
    })
    write_json(root / "protocol_differences.json", {
        "label": "MPDM-style Poisson/PDPS with a matched backbone",
        "not": "Native MPDM reproduction",
        "differences": [
            "No official code or weights were found; the backbone is ours.",
            "BrainWeb uses the public 20 subjects, 18/1/1, no synthetic lesions.",
            "The exposure grid is shifted_log_100_v1 with terminal 100, not an unverified official table.",
            "Training adds a 1/32 gamma=0 anchor and importance weight gamma/C.",
            "EAGLE, PET, and blur are outside this submission.",
        ],
    })
    print({"selfcheck": "passed", "image_parameters": image_report["total"]}, flush=True)


if __name__ == "__main__":
    run()
