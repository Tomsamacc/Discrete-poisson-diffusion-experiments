"""Independent checks for the count-only normalizer and log-moment scores."""

import numpy as np
import torch

from count_stability.log_scores import score_from_logs
from count_stability.metrics import evaluate_counts
from count_stability.moment_maps import feasible_log_moment_map
from count_stability.statistics import normalized_power, rms_log_scale


def check(name, ok, **detail):
    return {"name": name, "pass": bool(ok), **detail}


def score_derivative(kind, values, probs, order, scale):
    raw = float(np.sum(probs * np.power(values, order)))
    target = np.power(values, order) / scale
    b_star = np.log(raw / scale)
    b = torch.tensor(b_star, dtype=torch.float64, requires_grad=True)
    loss = b.new_zeros(())
    for probability, entry in zip(probs, target):
        log_t = torch.tensor(np.log(entry) if entry > 0 else -np.inf, dtype=torch.float64)
        loss = loss + float(probability) * score_from_logs(b, log_t, kind)
    loss.backward()
    return float(b.grad), b_star


def run_checks():
    results = []
    counts = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [4.0, 2.0, 0.0], [0.0, 8.0, 0.0]])
    log_c, zeros = rms_log_scale(counts, 2)
    c = np.exp(log_c)
    manual = np.maximum(1.0, np.sqrt(np.mean(np.power(counts, 4), axis=0)))
    results.append(check("rms_matches_definition", np.allclose(c, manual), c=c.tolist(), manual=manual.tolist()))
    targets = normalized_power(counts, 2, log_c)
    results.append(check("rms_training_bound", np.all(targets <= np.sqrt(counts.shape[0]) + 1e-12), max_target=float(targets.max())))
    results.append(check("all_zero_column_scale_is_one", bool(zeros[2]) and abs(c[2] - 1.0) < 1e-12))

    heldout = np.array([[100.0, 0.0, 5.0]])
    heldout_target = normalized_power(heldout, 2, log_c)
    results.append(check(
        "heldout_can_exceed_training_bound",
        float(heldout_target[0, 0]) > np.sqrt(counts.shape[0]),
        heldout_target=float(heldout_target[0, 0]),
    ))

    values = np.array([0.0, 1.0, 3.0, 100.0])
    probs = np.array([0.5, 0.2, 0.2, 0.1])
    for order in (1, 2, 3):
        raw = float(np.sum(probs * np.power(values, order)))
        scale = max(1.0, np.sqrt(float(np.sum(probs * np.power(values, 2 * order)))))
        for kind in ("poisson", "relative"):
            grad, _ = score_derivative(kind, values, probs, order, scale)
            results.append(check(f"{kind}_r{order}_derivative_at_optimum", abs(grad) < 1e-8, grad=grad))
    full_mean = float(np.sum(probs * values))
    positive = values > 0
    positive_mean = float(np.sum(probs[positive] * values[positive]) / probs[positive].sum())
    results.append(check("dropping_zeros_changes_mean", abs(full_mean - positive_mean) > 0.1, full=full_mean, positive=positive_mean))

    u, v = 1000.0, 0.01
    grads = []
    for scale in (1.0, 25.0):
        b = torch.tensor(np.log(v / scale), dtype=torch.float64, requires_grad=True)
        log_t = torch.tensor(np.log(u / scale), dtype=torch.float64)
        score_from_logs(b, log_t, "relative").backward()
        grads.append(float(b.grad))
    results.append(check("relative_gradient_independent_of_scale", abs(grads[0] - grads[1]) < 1e-8, grads=grads))
    results.append(check("relative_gradient_can_be_large", abs(grads[0]) > 1e4, grad=grads[0]))
    poisson_grads = []
    for scale in (1.0, 25.0):
        b = torch.tensor(np.log(v / scale), dtype=torch.float64, requires_grad=True)
        log_t = torch.tensor(np.log(u / scale), dtype=torch.float64)
        score_from_logs(b, log_t, "poisson").backward()
        poisson_grads.append(float(b.grad))
    results.append(check(
        "poisson_gradient_scales_as_one_over_c",
        abs(poisson_grads[0] / poisson_grads[1] - 25.0) < 1e-6,
        grads=poisson_grads,
    ))

    b = torch.tensor([-2.0, -3.0], dtype=torch.float64, requires_grad=True)
    log_t = torch.tensor([float("-inf"), float("-inf")], dtype=torch.float64)
    score_from_logs(b, log_t, "relative").backward()
    results.append(check(
        "zero_target_reduced_gradient_is_one_over_width",
        np.allclose(b.grad.detach().numpy(), 0.5),
        grad=b.grad.detach().tolist(),
    ))

    beta = torch.tensor([0.4, 0.7], dtype=torch.float64, requires_grad=True)
    xt = torch.tensor([0.0, 3.0], dtype=torch.float64)
    active = xt > 0
    (torch.log(xt[active]) + torch.log(beta[active])).sum().backward()
    results.append(check("structural_zero_index_has_zero_gradient", float(beta.grad[0]) == 0.0 and np.isfinite(float(beta.grad[1]))))

    mapped = feasible_log_moment_map(
        torch.tensor(np.log(2.5)),
        torch.tensor(np.log(0.4 / 1.7)),
        torch.tensor(np.log(0.3 / 2.2)),
        np.log(1.7),
        np.log(2.2),
    )
    m1, m2, m3 = 2.5, float(mapped["log_m2"].exp()), float(mapped["log_m3"].exp())
    results.append(check("feasible_map_inequalities", m2 >= m1 ** 2 - 1e-8 and m1 * m3 >= m2 ** 2 - 1e-6, m2=m2, m3=m3))

    reference = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [0.0, 0.0]])
    far = np.array([[1e200, 1e200], [2e200, 0.0], [-1e200, 1e200], [0.0, 3e200]])
    saturated = evaluate_counts(far, reference, subset=4)
    results.append(check(
        "distance_overflow_is_gram_overflow_not_kernel_inf",
        saturated["mmd_status"] == "gram_overflow" and saturated["mmd2_rbf"] is None,
        status=saturated["mmd_status"],
    ))
    large_but_representable = np.array([[1e25, 0.0], [0.0, -1e25], [-1e25, 1e25], [2e25, -2e25]])
    represented = evaluate_counts(large_but_representable, reference, subset=4)
    results.append(check(
        "float64_1e25_kernel_stays_inside_unit_interval",
        represented["mmd_status"] == "reference_only_kernel"
        and represented["kernel_nonfinite_fraction"] == 0.0
        and 0.0 <= represented["kernel_min"] <= represented["kernel_max"] <= 1.0,
        status=represented["mmd_status"],
        kernel_min=represented["kernel_min"],
        kernel_max=represented["kernel_max"],
    ))
    mild = np.array([[1.0e6, 0.0], [0.0, 1.0e6], [-1.0e6, 0.0], [0.0, -1.0e6]])
    other = mild * 3.0
    first = evaluate_counts(mild, reference, subset=4)
    second = evaluate_counts(other, reference, subset=4)
    results.append(check(
        "separated_samples_share_reference_only_mmd",
        first["mmd_status"] == "reference_only_kernel"
        and second["mmd_status"] == "reference_only_kernel"
        and abs(first["mmd2_rbf"] - second["mmd2_rbf"]) < 1e-12
        and abs(first["library_w1"] - second["library_w1"]) > 1.0,
        first_w1=first["library_w1"],
        second_w1=second["library_w1"],
        mmd=first["mmd2_rbf"],
    ))
    return results


def main():
    results = run_checks()
    failed = [item["name"] for item in results if not item["pass"]]
    print({"n": len(results), "failed": failed})
    for item in results:
        if not item["pass"]:
            print(item)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
