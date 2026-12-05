"""Algebraic rewrite of the MPDM bounded-root map. Same heads, no division by m1."""

import torch


def bounded_log_moments(head1, head2, head3):
    """Finite logits. Returns log m1, log m2, log m3 and the decoded moments."""
    h1 = head1.to(dtype=torch.float64)
    h2 = head2.to(dtype=torch.float64)
    h3 = head3.to(dtype=torch.float64)
    log_m1 = torch.nn.functional.logsigmoid(h1)
    log_one_minus_m1 = torch.nn.functional.logsigmoid(-h1)
    log_u = 0.5 * log_m1
    log_one_plus_u = torch.logaddexp(torch.zeros_like(log_u), log_u)
    log_one_minus_u = log_one_minus_m1 - log_one_plus_u
    log_q = torch.nn.functional.logsigmoid(h2)
    log_one_minus_q = torch.nn.functional.logsigmoid(-h2)
    log_w = torch.logaddexp(log_u, log_one_minus_u + log_q)
    log_c = (
        log_one_minus_m1
        + log_q
        + log_one_minus_q
        + torch.logaddexp(log_w, log_u)
        + torch.logaddexp(torch.zeros_like(log_w), log_w)
        - 2 * log_one_plus_u
    )
    log_m2 = log_m1 + 2 * log_w
    log_lower3 = log_m1 + 4 * log_w
    log_upper3 = log_m1 + torch.logaddexp(4 * log_w, log_c)
    log_m3 = 3 * torch.logaddexp(
        torch.nn.functional.logsigmoid(-h3) + log_lower3 / 3,
        torch.nn.functional.logsigmoid(h3) + log_upper3 / 3,
    )
    return {
        "log_m1": log_m1,
        "log_m2": log_m2,
        "log_m3": log_m3,
        "m1": torch.exp(log_m1),
        "m2": torch.exp(log_m2),
        "m3": torch.exp(log_m3),
    }
