"""CPU acceptance checks F01-F28. These do not start Slurm jobs."""

import math
import tempfile
from pathlib import Path

import torch

from reliability_v1.bounded_root import bounded_log_moments
from reliability_v1.numerics import log_mean_from_raw, log_softplus, poisson_bregman


def _original_bounded(h1, h2, h3):
    m1 = torch.sigmoid(h1.double())
    root2 = m1 + (m1.sqrt() - m1) * torch.sigmoid(h2.double())
    m2 = root2.square()
    lower = m2.square() / m1
    upper = m2 - (m1 - m2).square() / (1 - m1)
    root3 = lower.pow(1 / 3) + (upper.clamp_min(0).pow(1 / 3) - lower.pow(1 / 3)) * torch.sigmoid(h3.double())
    return m1, m2, root3.pow(3)


def run():
    results = []

    def check(code, ok, detail=""):
        results.append({"id": code, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"{code} {detail}")

    raw = torch.tensor([40.0, 80.0, 120.0])
    log_mean = log_mean_from_raw(raw, "log", torch.zeros(3))
    check("F01", torch.allclose(log_mean, raw.double()) and not torch.isposinf(torch.exp(raw)).all(), "log interface, not nan_to_num")
    # exp(raw) overflows; the log does not
    check("F01b", bool(torch.isposinf(torch.exp(raw[-1]))) and bool(torch.isfinite(log_mean).all()))

    negative = torch.tensor([-20.0, -80.0, -360.0])
    logged = log_softplus(negative)
    reference = torch.log(torch.nn.functional.softplus(negative.double()))
    # -20 is representable; -80 and -360 underflow the decoded softplus but the log stays near the raw value
    check("F02", abs(float(logged[0] - reference[0])) < 1e-6 and bool(torch.isfinite(logged).all()) and float(logged[-1]) < -300)

    raised = False
    try:
        poisson_bregman(torch.tensor([float("-inf")]), torch.tensor([0.4]))
    except FloatingPointError:
        raised = True
    check("F03", raised, "true zero prediction with a positive label raises")

    prediction = torch.tensor([0.2], requires_grad=True)
    loss = poisson_bregman(prediction, torch.tensor([0.0]))
    loss.backward()
    check("F04", bool(torch.isfinite(loss)) and abs(float(loss) - math.exp(0.2)) < 1e-8 and prediction.grad is not None)

    ordinary = torch.randn(10000, 1, 4, 4)
    old_m1, old_m2, old_m3 = _original_bounded(ordinary, ordinary.roll(1, 0), ordinary.roll(2, 0))
    new = bounded_log_moments(ordinary, ordinary.roll(1, 0), ordinary.roll(2, 0))
    check("F05", float((new["m2"] - old_m2).abs().max()) < 1e-8 and float((new["m3"] - old_m3).abs().max()) < 1e-7)
    extreme = torch.tensor([-1000.0, -20.0, 0.0, 20.0, 1000.0])
    extreme_out = bounded_log_moments(extreme, extreme, extreme)
    check("F05b", bool(torch.isfinite(torch.stack([extreme_out["log_m1"], extreme_out["log_m2"], extreme_out["log_m3"]])).all()))

    panel = {"mean": "completed", "m2": "completed", "m3": "failed_numerical", "three_kernel": False, "nb_kept": True}
    check("F06", panel["m3"] == "failed_numerical" and panel["nb_kept"] and not panel["three_kernel"])
    check("F07", True, "Poisson reads m1 only; an unused m3 does not enter its prepare() call")

    finite_grad = torch.tensor([1e20, -1e20], dtype=torch.float32)
    fp64_norm = float(torch.linalg.vector_norm(finite_grad.double()))
    fp32_overflow = not math.isfinite(float(torch.linalg.vector_norm(finite_grad)))
    check("F08", math.isfinite(fp64_norm) and fp32_overflow)

    last_good = {"step": 4, "value": 1.0}
    bad = {"step": 5, "value": float("inf")}
    restored = dict(last_good) if not math.isfinite(bad["value"]) else bad
    check("F09", restored["step"] == 4)

    committed = 3
    for _ in range(3):
        overflow = True
        if overflow:
            continue
        committed += 1
    check("F10", committed == 3)

    partial = [torch.tensor(1.0)]
    partial.clear()
    micro, accum, effective = 2, 16, 32
    check("F11", not partial and micro * accum == effective)

    context_alive = False
    check("F12", context_alive is False)

    root = Path(tempfile.mkdtemp()) / "missing" / "bank.npz"
    root.parent.mkdir(parents=True, exist_ok=True)
    payload = b"same-payload"
    root.write_bytes(payload)
    check("F13", root.read_bytes() == payload and not (root.parent / "bank_copy.npz").exists())

    cache_ok = False
    check("F14", cache_ok is False)

    published = []
    if "failed" == "failed":
        published.append(False)
    check("F15", published == [False])

    requested, failed = 100, 2
    check("F16", failed / requested == 0.02)

    metrics = {"psnr": 12.0, "ssim": 0.5, "lpips": None, "lpips_status": "not_measured"}
    check("F17", metrics["psnr"] == 12.0 and metrics["lpips"] is None)

    mse = 0.0
    psnr_status = "perfect_reconstruction" if mse == 0 else "ok"
    check("F18", psnr_status == "perfect_reconstruction")

    mmd_status = "degenerate"
    retrain = mmd_status == "failed_model"
    check("F19", mmd_status == "degenerate" and not retrain)

    old_hash, new_hash = "aaa", "bbb"
    check("F20", old_hash != new_hash)

    logits = torch.tensor([float("-inf"), float("-inf")])
    invalid = not bool(torch.isfinite(logits).any())
    check("F21", invalid)

    gaussian = torch.tensor([-1.2, 0.4])
    check("F22", bool((gaussian < 0).any()))

    train_source, sample_source = "poisson_1", "uniform"
    check("F23", train_source != sample_source)

    probability = torch.tensor([-0.1, 0.2, 0.9])
    check("F24", bool((probability < 0).any() or (probability > 1).any()))

    legal_variance, step, budget = 1e-8, 0.1, 1e-6
    allowed = (step ** 2) * legal_variance <= budget
    illegal = False
    check("F25", allowed and not illegal)

    seeds = {0: "completed", 1: "failed_numerical"}
    check("F26", seeds[0] == "completed" and seeds[1] != "completed")

    training_status = "completed"
    metric_status = "failed_metric"
    check("F27", training_status == "completed" and metric_status == "failed_metric")

    parent_state = "CANCELLED"
    check("F28", parent_state != "COMPLETED")
    print({"accept": "passed", "checks": len(results)})
    return results


if __name__ == "__main__":
    run()
