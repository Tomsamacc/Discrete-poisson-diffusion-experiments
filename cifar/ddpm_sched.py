import torch


def snr_grid(steps, lbd, power, t_eps, device):
    i = torch.arange(int(steps) + 1, device=device, dtype=torch.float32)
    snr = float(lbd) * (i / float(steps)).pow(float(power))
    snr[0] = float(lbd) * float(t_eps) ** float(power)
    snr[-1] = float(lbd)
    return snr


def abar(snr):
    return snr / (1.0 + snr)


def transition(snr_now, snr_next):
    ab = abar(snr_now)
    ab_next = abar(snr_next)
    beta = (1.0 - ab / ab_next).clamp(0.0, 0.999)
    alpha = (1.0 - beta).clamp_min(1e-8)
    scale_x = ab_next.clamp_min(1e-12).sqrt() * beta / (1.0 - ab).clamp_min(1e-8)
    scale_z = alpha.sqrt() * (1.0 - ab_next) / (1.0 - ab).clamp_min(1e-8)
    sigma = (beta * (1.0 - ab_next) / (1.0 - ab).clamp_min(1e-8)).clamp_min(0.0).sqrt()
    return scale_x, scale_z, sigma


def corrupt(x, snr):
    snr = snr.reshape(-1, 1, 1, 1).to(dtype=x.dtype)
    a = abar(snr).clamp_min(1e-12).sqrt()
    s = (1.0 - abar(snr)).clamp_min(1e-12).sqrt()
    eps = torch.randn_like(x)
    return a * x + s * eps, eps, a, s
