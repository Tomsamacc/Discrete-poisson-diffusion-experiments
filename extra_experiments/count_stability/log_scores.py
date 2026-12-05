"""Reduced log-moment scores. These are not the CIFAR default loss."""

import torch


def score_from_logs(log_prediction, log_target, kind, active_mask=None):
    """S_P = exp(b) - T b, S_R = b + T exp(-b), averaged over the full width.

    log_target may be -inf where the nonnegative target is zero. Structural
    zeros are removed by active_mask before any exp or subtraction.
    """
    b, lt = torch.broadcast_tensors(
        log_prediction.to(dtype=torch.float64),
        log_target.to(dtype=torch.float64),
    )
    if active_mask is None:
        active = torch.ones_like(b, dtype=torch.bool)
    else:
        active = torch.broadcast_to(active_mask.to(device=b.device, dtype=torch.bool), b.shape)
    if b.numel() == 0:
        raise ValueError("Empty batch")
    ba = b[active]
    ta = lt[active]
    if ba.numel() and not bool(torch.isfinite(ba).all()):
        raise FloatingPointError("Nonfinite active log prediction")
    if ba.numel():
        valid_targets = torch.isfinite(ta) | torch.isneginf(ta)
        if not bool(valid_targets.all()):
            raise FloatingPointError("Invalid log target")
    if kind == "poisson":
        score = ba.exp() - ta.exp() * ba
    elif kind == "relative":
        score = ba + (ta - ba).exp()
    else:
        raise ValueError(kind)
    if score.numel() and not bool(torch.isfinite(score).all()):
        raise FloatingPointError("Nonfinite score")
    total = score.sum() if score.numel() else b.new_zeros(())
    return total / b.numel()
